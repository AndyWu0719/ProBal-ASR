#!/usr/bin/env python
"""H20 fixed-state feedback diagnostics D1 (prereg 2026-10-26 appendix A). Explicit GPU entry; D_fit only.

  diagnose_h20.py --source-config <frozen queue config of the source run> --step N --output DIR [--validate-only]

Same design, draws and assertions as the historical scripts/stage10b_diagnose.py (which stays unchanged),
for a full state kept by scripts/competitive_train.py (<run>/states/step_NNNNNN.pth). Differences:
  * loader: the competitive state (version probal_competitive_20261009_v1) is re-read for its sha256 (keep
    receipt), and checked against the source run's frozen config (scientific keys), data, sampler,
    allocation, optimizer and scheduler;
  * numerics: the source run's protocol (H20 TF32);
  * draw namespaces probal_h20_d1/{reference,evaluation,no_update}/v1;
  * one added estimator, eval_deterministic: eval-mode no_grad losses on theta0 (twice, must be bitwise
    equal) and theta_plus; delta = log L_eval(theta0) - log L_eval(theta_plus);
  * Set2 states (set5 training kernel) use the Set1 kernel update with the Set2 groups (appendix A).
"""
import argparse, copy, gc, hashlib, json, os, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True
sys.path[:0] = [str(R / 'src'), str(R / 'scripts'), str(R / 'scripts/frozen_source'), str(R / 'third_party/espnet'), str(R)]
from probal_paths import activate, read_json, output_path

SETTINGS = dict(reference_draws=16, evaluation_draws=8, no_update_draws=16,
                reference_namespace='probal_h20_d1/reference/v1', evaluation_namespace='probal_h20_d1/evaluation/v1',
                no_update_namespace='probal_h20_d1/no_update/v1')
EVAL_NAMESPACE = 'probal_h20_d1/eval_deterministic/v1'
COMPARABLE = {'original_coupled', 'fresh_paired', 'independent_after', 'eval_deterministic'}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def cpu_copy(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)

def sync():
    import torch
    torch.cuda.synchronize()

def elapsed(start):
    sync()
    return time.perf_counter() - start


def validate_state(ck, cfg, step, core):
    sci = core.scientific_config
    req = {'version', 'model', 'optimizer', 'allocation', 'sampler', 'rng', 'feedback_rng', 'config', 'config_sha256',
           'data_sha256', 'scheduler', 'step', 'next_step', 'meta', 'source_files'}
    assert req <= ck.keys(), sorted(req - ck.keys())
    assert ck['version'] == core.VERSION and ck['step'] == step and ck['next_step'] == step + 1
    assert sci(ck['config']) == sci(cfg) and ck['config_sha256'] == core.config_identity(cfg)
    assert ck['data_sha256'] == cfg['data_sha256'] and cfg['method'] == 'S5'
    a = ck['allocation']
    assert a['updates'] == step and a['configuration']['method'] == 'S5' and tuple(a['xi'].shape) == (6,)
    for ak, ckey in (('gamma', 'gamma'), ('lr', 'xi_lr'), ('eps', 'eps')):
        assert a['configuration'][ak] == cfg[ckey]
    assert sorted({int(v['step']) for v in a['optimizer']['state'].values()}) == [step]
    assert ck['sampler']['steps'] == step
    assert ck['scheduler'] == dict(kind=cfg['schedule'], applied_lr=core.lr_at(step), next_lr=core.lr_at(step + 1))
    return dict(version=ck['version'], step=step, config_sha256=ck['config_sha256'], allocation_updates=a['updates'])


def main():
    p = argparse.ArgumentParser(); p.add_argument('--source-config', required=True); p.add_argument('--step', type=int, required=True)
    p.add_argument('--output', required=True); p.add_argument('--validate-only', action='store_true'); a = p.parse_args()
    activate(); cfg = read_json(a.source_config); cfg.pop('stop_file', None)
    os.environ['PROBAL_SET'] = cfg['set']            # before any import that fixes GROUPS
    import numpy as np, torch
    import probal_competitive as core
    import probel_stage10_feedback as kernel
    from probel_stage10b_diagnostics import (MaskAudit, draw_plan, log_losses, mask_comparison, task_counterfactual,
                                             vector_comparison, parameter_displacement, reference_mc_summary, error_relative_to_mcse)
    from gaptune_pilot import GROUPS, BalancedStream, read_rows
    from gaptune_stage04_runtime import restore_buffers
    from probel_stage10b_state import check_optimizer
    from gaptune_stage06c_protocol import configure_schedule
    configure_schedule(cfg['lr_schedule'])
    run = Path(cfg['output_dir']); src = run / 'states' / f'step_{a.step:06d}.pth'; keep = json.loads(src.with_suffix('.json').read_text())
    assert keep['status'] == 'KEPT' and keep['step'] == a.step and keep['config_sha256'] == core.config_identity(cfg)
    if a.validate_only:
        print(json.dumps(dict(status='VALID_CONFIG', run=cfg['run_id'], set=cfg['set'], step=a.step, groups=GROUPS))); return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Bind exactly one idle CUDA device')
    n = read_json(cfg['protocol_file'])['numerics']
    torch.backends.cudnn.deterministic = n['cudnn_deterministic']; torch.backends.cudnn.benchmark = n['cudnn_benchmark']
    torch.backends.cudnn.allow_tf32 = n['cudnn_tf32']; torch.backends.cuda.matmul.allow_tf32 = n['matmul_tf32']
    out = output_path(a.output); out.mkdir(parents=True, exist_ok=False)
    seed, step = cfg['seed'], a.step; started = time.perf_counter()
    receipt = dict(status='RUNNING', source_run_id=cfg['run_id'], set=cfg['set'], seed=seed, actual_step=step, source_state=str(src))
    try:
        st0 = src.stat(); identity0 = (st0.st_size, st0.st_mtime_ns, st0.st_ino)
        h = hashlib.sha256()
        with open(src, 'rb') as f:
            for b in iter(lambda: f.read(64 << 20), b''):
                h.update(b)
        assert h.hexdigest() == keep['sha256_reread'], 'kept state differs from its receipt'
        costs = {}; ts = time.perf_counter()
        rows = read_rows(cfg['train_manifest'], ['D_fit']); id_group = {r['utt_id']: r['group_id'] for r in rows}
        ck = torch.load(str(src), map_location='cpu', mmap=True)
        state_check = validate_state(ck, cfg, step, core)
        model, tokens = core.construct_model(cfg, device='cuda:0', with_recipe=False); model.train()
        parameter_names = [nme for nme, _ in model.named_parameters()]; parameter_count = sum(p.numel() for p in model.parameters())
        model.load_state_dict(ck['model'], strict=True)
        opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], betas=tuple(cfg['model_adam_betas']), eps=cfg['model_adam_eps'],
                               weight_decay=cfg['weight_decay'])
        opt.load_state_dict(copy.deepcopy(ck['optimizer'])); before_optimizer = check_optimizer(opt, step)
        weights = core.allocation(cfg, 'cuda:0'); allocation = cpu_copy(ck['allocation']); weights.load_state_dict(allocation)
        acfg = ck['allocation']['configuration']
        stream = BalancedStream(rows, seed, cfg['logical_audio_seconds']); stream.load_state_dict(ck['sampler']); assert stream.steps == step
        custom = kernel.model_generators(model); assert not custom
        kernel.restore_all_rng(ck['feedback_rng'], custom)
        for g in opt.param_groups:
            g['lr'] = core.lr_at(step + 1)
        restore_checks = dict(source=str(src), state_check=state_check, keep_receipt=keep, parameter_count=parameter_count,
                              model_optimizer=before_optimizer, model_lr_applied=core.lr_at(step + 1), groups=GROUPS,
                              kernel_note='Set1 kernel update' + ('' if cfg['kernel'] == 'mms' else ' on a set5-kernel training state (appendix A)'),
                              rng_digest=kernel.state_digest(kernel.capture_rng(custom)), sampler_digest=kernel.state_digest(stream.state_dict()))
        del ck; gc.collect(); costs['construction_and_full_restore_seconds'] = elapsed(ts)
        write(out / 'restore_checks.json', restore_checks)
        snapshots, captures, formal = {}, {}, []
        original_loss = kernel.loss_one
        with MaskAudit(model) as audit:
            def capture(event, payload):
                snapshots['theta0' if event == 'before_model_step' else 'theta_plus'] = cpu_copy(model.state_dict())
                captures[event] = {k: payload[k] for k in ['items', 'L_before', 'sampler_state', 'official_state']}

            def observed_loss(model_arg, batch):
                with audit.observe() as trace:
                    value, info = original_loss(model_arg, batch)
                    numeric = float(value.detach()); log_value = float(torch.log(value.detach() + weights.eps))
                groups = {id_group[u] for u in info['utterance_ids']}; assert len(groups) == 1
                formal.append(dict(phase='before' if len(formal) < 6 else 'after', group=groups.pop(), loss=numeric, log_loss=log_value,
                                   trace=trace, utterance_ids=info['utterance_ids']))
                return value, info
            ts = time.perf_counter(); kernel.loss_one = observed_loss
            try:
                local = kernel.update(model, tokens, opt, weights, stream, cfg, capture_hook=capture, feedback_mode='coupled')
            finally:
                kernel.loss_one = original_loss
            costs['one_local_update_seconds'] = elapsed(ts)
            assert len(formal) == 12 and stream.steps == step + 1 and weights.updates == step + 1
            check_optimizer(opt, step + 1)
            items = captures['before_model_step']['items']; official = captures['after_model_step_before_feedback']['official_state']
            sampler = captures['after_model_step_before_feedback']['sampler_state']
            fixed_probe = captures['before_model_step']['L_before'].detach().cpu().numpy()
            before = {r['group']: r for r in formal if r['phase'] == 'before'}; after = {r['group']: r for r in formal if r['phase'] == 'after'}
            checks = []
            for group in GROUPS:
                res = mask_comparison(before[group]['trace'], after[group]['trace'])
                assert res['mask_events_equal'] and res['layer_execution_equal'], group
                checks.append(dict(comparison='formal_coupled_before_after', group=group, **res))
            displacement = parameter_displacement(snapshots['theta0'], snapshots['theta_plus'], parameter_names)
            assert displacement['parameter_elements'] == parameter_count
            displacement.update(gradient_norm_before_clip=local['gradient_norm'], clip_threshold=cfg['grad_clip'],
                                clip_triggered=local['clip_triggered'], applied_model_lr=core.lr_at(step + 1))
            write(out / 'parameter_displacement.json', displacement)
            write(out / 'local_update.json', dict(record=local, formal_forward_observations=formal, parameter_displacement=displacement,
                                                  model_updates=1, accepted_training_updates=0, controller_updates=1))
            write(out / 'batch_manifest.json', dict(split='D_fit', groups=[dict(group=it['group'], utt_ids=it['info']['utterance_ids'],
                                                    audio_seconds=it['info']['audio_seconds']) for it in items]))
            del opt, weights; model.zero_grad(set_to_none=True); gc.collect()
            eps = float(acfg['eps']); observations = {}; plan = draw_plan(SETTINGS); eval_losses = {}
            with (out / 'forward_observations.jsonl').open('w') as log:
                def observe(theta, item, family, draw, variant, namespace, replay=None):
                    group = item['group']; tf = time.perf_counter()
                    try:
                        restore_buffers(model, item['state']['buffers'])
                        with kernel.isolated_rng(seed, step + 1, group, namespace, custom, replay_state=replay) as draw_seed:
                            with torch.no_grad(), audit.observe() as trace:
                                value, info = original_loss(model, item['batch'])
                                assert torch.isfinite(value) and value >= 0
                                row = dict(theta=theta, family=family, draw=draw, variant=variant, seed=seed, actual_step=step, group=group,
                                           namespace=namespace, rng_seed=draw_seed if replay is None else None, loss=float(value),
                                           log_loss=float(torch.log(value + eps)), utterance_count=len(info['utterance_ids']),
                                           audio_seconds=info['audio_seconds'], trace=trace)
                                del value
                    finally:
                        kernel.restore_forward_state(model, official, custom); stream.load_state_dict(sampler)
                    row['seconds'] = elapsed(tf); key = (theta, family, draw, variant, group)
                    assert key not in observations; observations[key] = row
                    log.write(json.dumps(row, allow_nan=False) + '\n'); log.flush()
                    return row
                for theta in ['theta0', 'theta_plus']:
                    model.load_state_dict(snapshots[theta], strict=True); model.train()
                    selected = plan if theta == 'theta0' else [x for x in plan if x[0] != 'no_update']
                    for item in items:
                        group = item['group']
                        if theta == 'theta0':
                            rp = observe(theta, item, 'original_replay', 0, 'base', 'original_formal_replay', item['state']['rng'])
                            np.testing.assert_allclose(rp['loss'], before[group]['loss'], rtol=1e-5, atol=1e-6)
                            res = mask_comparison(before[group]['trace'], rp['trace'])
                            assert res['mask_events_equal'] and res['layer_execution_equal'], group
                            checks.append(dict(comparison='original_grad_vs_no_grad_replay', group=group, **res))
                        for family, draw, variant, namespace in selected:
                            observe(theta, item, family, draw, variant, namespace)
                    # eval-deterministic condition (appendix A): eval mode, no_grad, isolated RNG; caller state restored
                    reps = 2 if theta == 'theta0' else 1
                    for r in range(reps):
                        vals = kernel.eval_losses(model, items, custom, seed, step + 1, f'{theta}/{r}', EVAL_NAMESPACE)
                        eval_losses[(theta, r)] = {g: float(v) for g, v in vals.items()}
                    kernel.restore_forward_state(model, official, custom); stream.load_state_dict(sampler)
                    print(json.dumps(dict(phase=theta, forwards=len(observations), seed=seed)), flush=True)
            assert eval_losses[('theta0', 0)] == eval_losses[('theta0', 1)], 'eval-mode forward is not deterministic'
            assert kernel.state_digest(kernel.capture_rng(custom)) == kernel.state_digest(official['rng'])
            assert kernel.state_digest(stream.state_dict()) == kernel.state_digest(sampler)
            assert len(observations) == 678
            for family, draw, variant, namespace in plan:
                for group in GROUPS:
                    base = observations[('theta0', family, draw, variant, group)]
                    if family != 'no_update':
                        other = observations[('theta_plus', family, draw, variant, group)]
                        res = mask_comparison(base['trace'], other['trace'])
                        assert res['mask_events_equal'] and res['layer_execution_equal'], (family, draw, group)
                        checks.append(dict(comparison='paired_parameter_change', family=family, draw=draw, group=group, **res))
                    elif variant == 'base':
                        rep = observations[('theta0', family, draw, 'repeat', group)]
                        np.testing.assert_allclose(base['loss'], rep['loss'], rtol=1e-5, atol=1e-6)
                        res = mask_comparison(base['trace'], rep['trace']); assert res['mask_events_equal'] and res['layer_execution_equal']
                        checks.append(dict(comparison='no_update_same_rng', draw=draw, group=group, **res))
            write(out / 'mask_checks.json', dict(checks=checks, eval_losses={f'{k[0]}/{k[1]}': v for k, v in eval_losses.items()}))
        logs = lambda family, draw, variant='base', theta='theta0': log_losses(observations, family, draw, variant, theta, GROUPS)
        reference_draws = np.stack([logs('reference', r) - logs('reference', r, theta='theta_plus') for r in range(16)])
        mean = reference_draws.mean(0)
        reference = task_counterfactual(allocation, mean, fixed_probe); reference.update(reference_mc_summary(reference_draws, allocation))
        reference.update(reference_draws=reference_draws.tolist(), mu=mean.tolist(), groups=GROUPS,
                         monte_carlo_SE=(reference_draws.std(0, ddof=1) / np.sqrt(16)).tolist())
        samples = []
        def add(family, draw, delta, extra=None):
            row = dict(estimator=family, draw=draw, seed=seed, actual_step=step, **task_counterfactual(allocation, delta, fixed_probe))
            comp = family in COMPARABLE
            row['comparison_to_MC_reference'] = {k: vector_comparison(row[k], reference[k]) for k in
                                                 ['delta', 'centered_delta', 'h', 'delta_xi', 'a_next_fixed_probe']} if comp else {}
            row['h_error_MCSE'] = error_relative_to_mcse(row['h'], reference['h'], reference['h_monte_carlo_SE']) if comp else None
            row['next_a_total_variation_to_reference'] = .5 * row['comparison_to_MC_reference']['a_next_fixed_probe']['l1'] if comp else None
            if extra:
                row.update(extra)
            samples.append(row)
        original = np.asarray([before[g]['log_loss'] for g in GROUPS])
        add('original_coupled', 0, np.asarray(local['feedback']['delta']))
        for r, dl in enumerate(reference_draws):
            add('reference_draw', r, dl)
        for r in range(8):
            add('fresh_paired', r, logs('fresh', r) - logs('fresh', r, theta='theta_plus'))
            rnd_c = original - logs('independent', r); prog = logs('independent', r) - logs('independent', r, theta='theta_plus')
            dl = original - logs('independent', r, theta='theta_plus')
            np.testing.assert_allclose(dl, rnd_c + prog, rtol=1e-7, atol=1e-9)
            add('independent_after', r, dl, dict(decomposition_random_difference=rnd_c.tolist(), decomposition_paired_progress=prog.tolist()))
        for r in range(16):
            add('no_update_paired', r, logs('no_update', r) - logs('no_update', r, 'repeat'))
            add('no_update_independent', r, logs('no_update', r) - logs('no_update', r, 'prime'))
        le = lambda th: np.asarray([np.log(eval_losses[(th, 0)][g] + eps) for g in GROUPS])
        add('eval_deterministic', 0, le('theta0') - le('theta_plus'))
        assert len(samples) == 66
        write(out / 'reference_summary.json', reference)
        with (out / 'diagnostic_samples.jsonl').open('w') as fh:
            for row in samples:
                fh.write(json.dumps(row, allow_nan=False) + '\n')
        st1 = src.stat()
        summary = dict(version='probal_h20_d1_v1', run=cfg['run_id'], set=cfg['set'], seed=seed, actual_step=step, groups=GROUPS,
                       samples=len(samples), forward_count=len(observations) + len(formal) + 3 * 6, settings=SETTINGS,
                       fixed_probe_loss=fixed_probe.tolist(), parameter_displacement=displacement,
                       source_is_read_only=(st1.st_size, st1.st_mtime_ns, st1.st_ino) == identity0)
        assert summary['source_is_read_only']
        write(out / 'summary.json', summary)
        receipt.update(status='COMPLETE', samples=len(samples), forward_count=summary['forward_count'], costs=costs,
                       peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    except BaseException as e:
        receipt.update(status='FAILED', error=repr(e)); raise
    finally:
        receipt['wall_seconds'] = time.perf_counter() - started
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
