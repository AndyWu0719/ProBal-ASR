"""Private supplement kernels and full-state bookkeeping; frozen code is read-only.

MMS uses the Stage10B kernel; XLS-R Set1 P-C uses the original Stage04 kernel.
Set5 copies the original S5 execution order and only switches after RNG draws.
No model construction or checkpoint load occurs on import.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import gaptune_pilot as set1
import gaptune_stage07_set5 as set5
import gaptune_stage04_runtime as legacy
import probel_stage10_feedback as feedback
from gaptune_runtime import collate, seed_all, now
from gaptune_stage04_weights import FamoWeights
from gaptune_stage06c_protocol import lr_at
from probel_stage10b_state import check_optimizer
from probal_signature import signature

VERSION = 'probal_taslp_supplement_20261008_v1'
TREE = Path(__file__).resolve().parents[1]
from probal_paths import roots, read_json, output_path, load_asr_yaml
ROOT = roots()['PROBAL_DATA_ROOT']


def read(path):
    return read_json(path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def private_path(path):
    return output_path(path)


def write_json(path, value):
    path = private_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.writing.{os.getpid()}')
    with tmp.open('w') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    tmp.replace(path)


def save_state(path, state):
    path = private_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.writing.{os.getpid()}')
    if tmp.exists():
        raise FileExistsError(f'Preserve and inspect incomplete serialization: {tmp}')
    with tmp.open('xb') as handle:
        torch.save(state, handle); handle.flush(); os.fsync(handle.fileno())
    tmp.replace(path)


def family(cfg):
    value = cfg['supplement_family']
    if not value.startswith(('mms_', 'xlsr_')):
        raise ValueError(value)
    return value


def data_module(cfg):
    return set5 if cfg.get('set', family(cfg).split('_', 1)[1]) != 'set1' else set1


def tokens_path(cfg):
    return Path(cfg.get('tokens_path', ROOT / 'data/manifests/gaptune_set1_v1/tokens.txt'))


def asr_path(cfg):
    return Path(cfg.get('asr_config') or cfg.get('mms_asr_config') or
                TREE / 'configs/ctc_baseline_xlsr_set_1_local.yaml')


def validate_config(cfg):
    from probal_protocol import validate
    return validate(cfg)


def validate_data(cfg):
    for name, path in [('D_fit', cfg['train_manifest']), ('dev', cfg['dev_manifest']),
                       ('tokens', tokens_path(cfg))]:
        assert sha256(path) == cfg['data_sha256'][name], f'Data identity mismatch: {name}'
    if 'group_map' in cfg['data_sha256']:
        assert sha256(tokens_path(cfg).parent / 'group_map.json') == cfg['data_sha256']['group_map']


def allocation(cfg, device):
    if cfg['method'] == 'M2':
        return set1.Allocation('M2', cfg['eta_q'], cfg['alpha'], cfg['rho'])
    return FamoWeights('S5', device=device, gamma=cfg['gamma'], lr=cfg['xi_lr'], eps=cfg['eps'])


def construct_model(cfg, device='cuda:0', keep_pretrained_cache=False):
    if family(cfg).startswith('mms_'):
        from probel_stage10b_mms import load_mms_asr
        return load_mms_asr(dict(cfg, mms_asr_config=str(asr_path(cfg)),
                                 token_list=str(tokens_path(cfg))), device=device)
    import argparse
    import yaml
    from espnet2.tasks.asr import ASRTask
    params = load_asr_yaml(asr_path(cfg), cfg.get('randomness', {}).get('asr'))
    params['token_list'] = tokens_path(cfg).read_text().splitlines()
    model = ASRTask.build_model(argparse.Namespace(**params))
    if not keep_pretrained_cache and hasattr(model.frontend, 'pretrained_params'):
        del model.frontend.pretrained_params
    model.frontend.upstream.upstream.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})
    return model.to(device), params['token_list']


def set5_feedback_update(model, tokens, optimizer, weights, stream, cfg, *, mode=None):
    """Old Set5 S5 body, with an isolated independent-after alternative only.

    Same global-only RNG scope as the old wrapper. Model-owned custom generators
    are rejected by the trainer, rather than silently changing the PC baseline.
    The coupled alternative is retained solely for paired CPU/GPU bridge checks.
    """
    mode = mode or cfg['feedback_mode']
    if mode not in ('coupled', 'independent', 'eval'):
        raise ValueError(mode)
    assert cfg['method'] == 'S5' and weights.method == 'S5'
    model.train(); optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter(); groups = set5.GROUPS
    logical = stream.next_update(6); items = []
    for group, rows in logical:
        assert len(set1.execution_chunks(rows, cfg['execution_audio_seconds'])) == 1
        items.append(dict(group=group, rows=rows, batch=collate(rows, tokens, weights.xi.device, 'research')))
    losses = torch.zeros(6, device=weights.xi.device)
    z = weights.xi.softmax(-1).detach()
    phases = dict(acoustic_forward=0., backward=0., optimizer=0., after_feedback_forward=0., task_feedback=0.)
    for item in items:
        j = groups.index(item['group']); item['state'] = legacy.forward_state(model)
        tick = time.perf_counter(); loss, info = legacy.loss_one(model, item['batch'])
        phases['acoustic_forward'] += _elapsed(tick, weights.xi.device)
        losses[j] = loss.detach(); item['info'] = info
        tick = time.perf_counter()
        (z[j] * torch.log(loss + cfg['eps'])).backward()
        del loss; phases['backward'] += _elapsed(tick, weights.xi.device)
    raw = z / (losses + cfg['eps']); coeff = raw / raw.sum(); normalizer = raw.sum().detach()
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(normalizer)
    eval_ns = cfg.get('feedback_namespace', 'probal_supplement/set5_pi/v1') + '/famo_eval'

    def eval_pass(phase):
        """FAMO-Eval measurement: eval mode, no_grad, isolated global RNG; restores RNG/buffers/train flag."""
        saved = legacy.forward_state(model); out = torch.zeros_like(losses)
        try:
            model.eval()
            for item in items:
                legacy.restore_forward_state(model, item['state'])
                with feedback.isolated_rng(cfg['seed'], stream.steps, item['group'], f'{eval_ns}/{phase}'):
                    with torch.no_grad():
                        value, _ = legacy.loss_one(model, item['batch'])
                out[groups.index(item['group'])] = value.detach(); del value
        finally:
            model.train(); legacy.restore_forward_state(model, saved)
        return out

    before_eval = None
    if mode == 'eval':
        tick = time.perf_counter(); before_eval = eval_pass('before')
        phases['eval_before_forward'] = _elapsed(tick, weights.xi.device)
    tick = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    optimizer.step(); phases['optimizer'] += _elapsed(tick, weights.xi.device)
    official = legacy.forward_state(model)
    sampler_after = copy.deepcopy(stream.state_dict())
    after = torch.zeros_like(losses); tick = time.perf_counter()
    try:
        for item in (items if mode != 'eval' else []):
            legacy.restore_forward_state(model, item['state'])
            if mode == 'coupled':
                with torch.no_grad():
                    value, _ = legacy.loss_one(model, item['batch'])
            else:
                with feedback.isolated_rng(cfg['seed'], stream.steps, item['group'],
                                           cfg.get('feedback_namespace', 'probal_supplement/set5_pi/v1')):
                    with torch.no_grad():
                        value, _ = legacy.loss_one(model, item['batch'])
            after[groups.index(item['group'])] = value.detach(); del value
    finally:
        legacy.restore_forward_state(model, official)
    if mode == 'eval':
        after = eval_pass('after')
    phases['after_feedback_forward'] += _elapsed(tick, weights.xi.device)
    tick = time.perf_counter()
    measured = before_eval if mode == 'eval' else losses
    task = weights.feedback((measured + cfg['eps']).log(), (after + cfg['eps']).log(),
                            1 / (losses + cfg['eps']))
    phases['task_feedback'] += _elapsed(tick, weights.xi.device)
    assert signature(set1.rng_state()) == signature(official['rng'])
    assert signature(stream.state_dict()) == signature(sampler_after)
    assert all(torch.equal(v, dict(model.named_buffers())[k]) for k, v in official['buffers'].items())
    micro = [dict(group_id=i['group'], utterance_ids=i['info']['utterance_ids'],
                  audio_seconds=i['info']['audio_seconds'], padded_audio_seconds=i['info']['padded_audio_seconds'],
                  ctc_sum=float(losses[groups.index(i['group'])] * 4),
                  alignment_min_slack=min(i['info']['alignment_slack'])) for i in items]
    audio = sum(x['audio_seconds'] for x in micro)
    record = dict(seconds=_elapsed(started, weights.xi.device), logical_batches=6, execution_microbatches=6,
                microbatches=micro, batch_trace_sha256=legacy.trace_identity(logical),
                group_order=[g for g, _ in logical], L_before=losses.tolist(), L_after=after.tolist(),
                a=coeff.tolist(), z=z.tolist(), xi=weights.xi.detach().tolist(), feedback=feedback._serial(task),
                gradient_norm=float(norm), clip_triggered=bool(norm > cfg['grad_clip']),
                phase_seconds=phases, audio_seconds=audio, extra_student_audio_seconds=audio,
                examples=sum(len(x['utterance_ids']) for x in micro),
                train_rng_restored=True, model_buffers_restored=True, sampler_restored=True,
                feedback_mode=mode, rng_scope='historical_global_only',
                counts=dict(gradient_student_forwards=6, after_student_forwards=6))
    if mode == 'eval':
        record.update(L_before_eval=before_eval.tolist(), L_after_eval=after.tolist(),
                      extra_student_audio_seconds=2 * audio)
        record['counts']['pre_read_student_forwards'] = 6
    return record


def _elapsed(start, device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def update(model, tokens, optimizer, weights, stream, cfg):
    kind = family(cfg)
    if cfg.get('kernel', 'set5' if kind == 'xlsr_set5' else kind) == 'set5' and cfg['method'] == 'S5':
        return set5_feedback_update(model, tokens, optimizer, weights, stream, cfg)
    if cfg['method'] == 'M2':
        from pilot import train_update
        record = train_update(model, tokens, optimizer, weights, stream, cfg)
        record['a'] = record['q_used']
        record['L_before'] = [sum(v['sum'] for v in record['group_losses'][g]) / 4 for g in set1.GROUPS]
        record['phase_seconds'] = dict(model_update_including_input=record['seconds'])
        record['extra_student_audio_seconds'] = 0.
        return record
    if cfg.get('kernel', kind) == 'xlsr_set1' and cfg['feedback_mode'] == 'coupled':
        return legacy.update(model, tokens, optimizer, weights, stream, cfg)
    return feedback.update(model, tokens, optimizer, weights, stream, cfg)


def assess(model, tokens, rows, out, cfg, weights, stream):
    module = data_module(cfg); custom = feedback.model_generators(model)
    before = feedback.capture_forward_state(model, custom)
    sampler = signature(stream.state_dict()); task = signature(weights.state_dict())
    started = time.perf_counter()
    try:
        stats = module.evaluate(model, tokens, rows, out, cfg['protocol'], cfg.get('H'), cfg.get('R'),
                                None, execution_seconds=cfg['execution_audio_seconds'])
        assert signature(feedback.capture_rng(custom)) == signature(before['rng'])
        assert all(torch.equal(v, dict(model.named_buffers())[k]) for k, v in before['buffers'].items())
        assert signature(stream.state_dict()) == sampler and signature(weights.state_dict()) == task
    finally:
        feedback.restore_forward_state(model, before, custom)
    records = [json.loads(line) for line in (Path(out) / 'utterances.jsonl').read_text().splitlines()]
    assert len(records) == len(rows) == cfg['dev_count']
    assert {r['utt_id'] for r in records} == {r['utt_id'] for r in rows}
    stats['ctc_by_group'] = {}
    for group in module.GROUPS:
        values = [r['ctc_loss'] for r in records if r['group_id'] == group]
        total = stats['groups_ctc'][group]['A']
        stats['ctc_by_group'][group] = dict(mean_nll=float(np.mean(values)) if all(v is not None for v in values) else None,
            mean_logical_ctc_sum_over4=total / 4 if total is not None else None,
            ctc_status=stats['groups_ctc'][group].get('ctc_status', 'FINITE'))
    stats.update(research_protocol=VERSION, evaluation_wall_seconds=time.perf_counter() - started,
                 isolation=dict(rng=True, sampler=True, allocation=True, buffers=True),
                 dev_health_metric_profile='inherited_E0_not_final_E2')
    write_json(Path(out) / 'metrics.json', stats)
    return stats


def config_identity(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_files(cfg):
    names = ['src/probal_initialization.py', 'scripts/initialize.py', 'src/probal_paths.py', 'src/probal_sets.py',
             'src/probal_randomness.py', 'src/probal_protocol.py', 'src/probal_supplement.py', 'src/probal_signature.py',
             'src/gaptune_pilot.py', 'src/gaptune_runtime.py', 'src/gaptune_metrics.py',
             'src/gaptune_stage04_runtime.py', 'src/gaptune_stage04_weights.py',
             'src/gaptune_stage06c_protocol.py', 'src/gaptune_stage07_set5.py',
             'src/gaptune_stage07_set5_metrics.py', 'src/probel_stage10_feedback.py',
             'src/probel_stage10b_mms.py', 'src/probel_stage10b_state.py',
             'scripts/frozen_source/pilot.py']
    result = {str(TREE / name): sha256(TREE / name) for name in names}
    result[str(asr_path(cfg))] = sha256(asr_path(cfg))
    if cfg.get('set'):result[str(TREE/'configs/sets'/ (cfg['set']+'.json'))] = sha256(TREE/'configs/sets'/(cfg['set']+'.json'))
    if cfg.get('protocol_file'):result[str(cfg['protocol_file'])] = sha256(cfg['protocol_file'])
    return result


def checkpoint(model, optimizer, weights, stream, cfg, step, meta, trajectory, initial_identity,
               sources, pending_evaluation=None):
    return dict(version=VERSION, model=model.state_dict(), optimizer=optimizer.state_dict(),
                allocation=weights.state_dict(), sampler=stream.state_dict(), rng=set1.rng_state(),
                feedback_rng=feedback.capture_rng(feedback.model_generators(model)),
                config=cfg, config_sha256=config_identity(cfg), step=step, next_step=step + 1,
                data_sha256=cfg['data_sha256'], meta=copy.deepcopy(meta), trajectory=copy.deepcopy(trajectory),
                initial_identity=initial_identity, source_files=sources, pending_evaluation=pending_evaluation,
                scheduler=dict(kind=cfg['schedule'], applied_lr=lr_at(step) if step else None,
                               next_lr=lr_at(step + 1) if step < 4000 else None))


def restore_training(state, model, optimizer, weights, stream, cfg):
    assert state['version'] == VERSION and state['config'] == cfg
    assert state['config_sha256'] == config_identity(cfg) and state['data_sha256'] == cfg['data_sha256']
    step = state['step']; assert state['next_step'] == step + 1
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer']); weights.load_state_dict(state['allocation'])
    stream.load_state_dict(state['sampler'])
    assert stream.steps == step and weights.updates == step
    assert state['scheduler'] == dict(kind=cfg['schedule'], applied_lr=lr_at(step) if step else None,
                                     next_lr=lr_at(step + 1) if step < 4000 else None)
    if step:
        check_optimizer(optimizer, step)
        assert all(pg['lr'] == lr_at(step) for pg in optimizer.param_groups)
    feedback.restore_all_rng(state['feedback_rng'], feedback.model_generators(model))
    assert signature(set1.rng_state()) == signature(state['rng'])
    return step


def restore_initial(state, model, stream, cfg):
    assert state['step'] == 0 and state['optimizer'] is None and state['allocation'] is None
    assert state['config']['seed'] == cfg['seed'] and state['data_sha256'] == cfg['data_sha256']
    model.load_state_dict(state['model'], strict=True)
    stream.load_state_dict(state['sampler']); assert stream.steps == 0
    set1.restore_rng(state['rng'])
    if not state['rng']['cuda'] and torch.cuda.is_available():
        # Exact inherited MMS policy. New CPU XLS-R construction consumes no GPU
        # randomness before this point; all paired arms use this same snapshot.
        torch.cuda.manual_seed_all(cfg['seed'])
    if state.get('feedback_rng'):
        feedback.restore_all_rng(state['feedback_rng'], feedback.model_generators(model))
        if not state['feedback_rng']['cuda'] and torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg['seed'])


def reconcile_log(out, step):
    """Retain any attempted tail before recovering only the checkpointed prefix."""
    out = private_path(out); path = out / 'updates.jsonl'
    if not path.exists():
        assert step == 0
        return
    lines = path.read_bytes().splitlines(keepends=True)
    retained, tail = [], []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            tail = lines[index:]; break
        assert record['step'] == index + 1, 'Nonsequential accepted log prefix'
        if record['step'] <= step:
            retained.append(line)
        else:
            tail = lines[index:]; break
    assert len(retained) == step, 'Checkpoint is ahead of durable update log'
    if tail:
        archive = out / 'recovery' / f'tail_after_{step:06d}_{time.time_ns()}.jsonl'
        archive.parent.mkdir(parents=True, exist_ok=True)
        with archive.open('xb') as handle:
            handle.write(b''.join(tail)); handle.flush(); os.fsync(handle.fileno())
        write_json(archive.with_suffix('.receipt.json'), dict(checkpoint_step=step,
            retained_prefix_records=len(retained), discarded_attempt_lines=len(tail),
            tail_sha256=sha256(archive), policy='retained_attempt_costs_not_additional_effective_updates'))
        tmp = path.with_name(path.name + '.recovery_writing')
        with tmp.open('xb') as handle:
            handle.write(b''.join(retained)); handle.flush(); os.fsync(handle.fileno())
        tmp.replace(path)
