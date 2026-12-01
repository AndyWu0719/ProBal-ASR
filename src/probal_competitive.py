"""Multilingual training updates and checkpoint restoration.

CAGrad is the full six-task gradient method, using the author's mean-gradient
direction and rescale=1. The image benchmark's outer task-count multiplier is
not applied: this ASR protocol's ERM objective is the mean of six CTCsum/4 losses.
"""
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import minimize

import probal_supplement as base
from gaptune_stage07a import FrozenLogits, frozen_logits_update
from probel_stage10_mafa import MafaDgnController
import probel_stage10_mafa_runtime as mafa_runtime

TREE = Path(__file__).resolve().parents[1]
VERSION = 'probal_competitive_20261009_v1'
CAGRAD_REFERENCE = dict(repository='https://github.com/Cranial-XIX/CAGrad',
    commit='d3b9dd34394574733be343db5f34e5e3e83126ed', path='nyuv2/utils.py',
    sha256='caa8832ed145ce4c3f2e7b18fe711158e6ebe6f7ba093a058201262ff36a0293',
    adaptation='six tasks; full shared raw gradients; FP64 Gram/solver; mean objective without image-task sum multiplier; rescale1; exact c0 limit')
RUNTIME_KEYS = {'max_command_seconds', 'stop_file'}
read = base.read
sha256 = base.sha256
private_path = base.private_path
write_json = base.write_json
save_state = base.save_state
seed_all = base.seed_all
now = base.now
signature = base.signature
feedback = base.feedback
set1 = base.set1
legacy = base.legacy
collate = base.collate
validate_data = base.validate_data
data_module = base.data_module
reconcile_log = base.reconcile_log
_elapsed = base._elapsed


def scientific_config(cfg):
    return {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS}


def config_identity(cfg):
    return hashlib.sha256(json.dumps(scientific_config(cfg), sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def lr_at(step):
    if step < 1:
        raise ValueError('Schedule requires a positive update')
    return base.lr_at(step) if step <= 4000 else base.lr_at(4000)


# run-v9 (OP-v1, 2026-11-11): optional configuration field `lr_schedule`. 'standard' (the default, also when the key is
# absent) is exactly lr_at above, so every run-v8 configuration behaves as before. 'constant_after_warmup' keeps the standard
# 200-update linear warm-up (1e-5 -> 1e-4) and then holds 1e-4 for ever (no 3e-5 stage, no anneal).
LR_SCHEDULES = ('standard', 'constant_after_warmup', 'standard_stretched')
WARMUP_UPDATES = 200
CONSTANT_LR = 1e-4


def stretched_lr_at(step, total):
    """run-v12 (prereg 2026-11-16, baseline extension 4b): the standard 4,000-update schedule stretched to `total` updates. Update t is
    mapped to the position u = 1 + (t - 1) * 3999 / (total - 1) of the standard schedule, whose pieces are evaluated at u with the same
    formulas as gaptune_stage06c_protocol.lr_at; for total = 4000 this is lr_at bit for bit, and update `total` gets the last value 3e-6."""
    if not 1 <= step <= total or total < 4000:
        raise ValueError('Stretched schedule requires 1 <= step <= total and total >= 4000')
    u = 1 + (step - 1) * 3999 / (total - 1) if total != 4000 else step
    if u <= 200: return 1e-5 + (u - 1) / 199. * (1e-4 - 1e-5)
    if u <= 2800: return 1e-4
    if u <= 3401: return 3e-5          # lr_at(3401) = 3e-5 exactly; no extrapolation above 3e-5 for u in (3400, 3401)
    if u <= 3700: return 3e-5 + (u - 3401) / 299. * (3e-6 - 3e-5)
    return 3e-6


def lr_schedule_of(cfg):
    name = cfg.get('schedule_variant', 'standard')
    if name not in LR_SCHEDULES:
        raise ValueError(f'Unknown lr_schedule {name!r}')
    return name


def lr_for(cfg, step):
    """Learning rate applied at update `step` (1-based) under cfg['schedule_variant']."""
    if lr_schedule_of(cfg) == 'standard':
        return lr_at(step)
    if lr_schedule_of(cfg) == 'standard_stretched':
        return stretched_lr_at(min(step, cfg['steps']), cfg['steps'])      # beyond the last update the schedule holds (next_lr of a checkpoint)
    if step < 1:
        raise ValueError('Schedule requires a positive update')
    warmup = cfg.get('lr_warmup_updates', WARMUP_UPDATES)
    if warmup == WARMUP_UPDATES:
        return base.lr_at(step) if step <= WARMUP_UPDATES else CONSTANT_LR     # unchanged run-v9 behaviour (bitwise)
    if warmup == 0:
        return CONSTANT_LR      # run-v10 (OP-v1 stage 3, appendix 11): recipe `scheduler: null`, 1e-4 from the first update
    # run-v10 (OP-v1 stage 3): shorter linear warm-up 1e-5 -> 1e-4 over `lr_warmup_updates` optimizer updates (same formula as the 200-update one)
    return 1e-5 + (step - 1) / float(warmup - 1) * (CONSTANT_LR - 1e-5) if step <= warmup else CONSTANT_LR


def accum_enabled(cfg):
    """run-v10 (OP-v1 stage 3): 16-batch accumulation over single-group batches in random order (default: no)."""
    return cfg.get('sampler') == 'accum_single_group_v1'


def make_stream(cfg):
    rows = set1.read_rows(cfg['train_manifest'], ['D_fit'])
    if accum_enabled(cfg):
        import probal_accum
        return probal_accum.AccumStream(rows, cfg['seed'], cfg['logical_audio_seconds'], cfg['accum_batches'])
    return set1.BalancedStream(rows, cfg['seed'], cfg['logical_audio_seconds'])


def op_features_enabled(cfg):
    """run-v9 in-training development loss / weight snapshots requested by the configuration (default: no)."""
    return bool(cfg.get('devloss_interval')) or bool(cfg.get('save_weights_steps'))


def scheduler_state(cfg, step):
    """The `scheduler` entry of a checkpoint. For the standard schedule this is byte-for-byte the run-v8 dictionary."""
    state = dict(kind=cfg['schedule'], applied_lr=lr_for(cfg, step) if step else None,
                 next_lr=lr_for(cfg, step + 1) if step < 12000 else None)
    if lr_schedule_of(cfg) != 'standard':
        state['schedule_variant'] = lr_schedule_of(cfg)
        if cfg.get('lr_warmup_updates', WARMUP_UPDATES) != WARMUP_UPDATES:
            state['lr_warmup_updates'] = cfg['lr_warmup_updates']
    return state


def recipe_enabled(cfg):
    value = cfg.get('recipe', {})
    return value.get('name') not in (None, 'off', 'none') if isinstance(value, dict) else value not in (None, False, 'off', 'none')


def randomness_readback(model):
    from probal_randomness import readback
    return readback(model)


def validate_config(cfg):
    from probal_protocol import validate
    return validate(cfg)


def augment(model, tokens, cfg):
    if not recipe_enabled(cfg):
        return model
    module = importlib.import_module('probal_recipe')
    # New heads have an independent initialization, never consume the formal
    # Python/NumPy/torch/CUDA stream or change initial shared ASR tensors.
    generators = feedback.model_generators(model)
    with feedback.isolated_rng(cfg['seed'], 0, 'recipe_initialization',
                               'probal_competitive/recipe_init/v1', generators):
        model = module.augment_model(model, cfg, tokens)
    return model


def construct_model(cfg, device='cuda:0', *, with_recipe=True):
    # Native text-scoring utilities use a separate pinned ESPnet checkout.
    # Never let a prior tokenizer import silently switch the acoustic frontend.
    import espnet2.asr.frontend.s3prl as frontend_module
    expected_frontend = TREE / 'third_party/espnet/espnet2/asr/frontend/s3prl.py'
    assert Path(frontend_module.__file__).resolve() == expected_frontend.resolve(), 'Wrong acoustic frontend provenance'
    model, tokens = base.construct_model(cfg, device=device)
    from probal_randomness import apply
    apply(model, cfg.get('randomness', {}))
    if cfg.get('randomness_strength') is not None:
        # Experiment C: the live modules must carry exactly the values of strength s (prereg 2026-10-26 §5).
        from probal_randomness import check_strength
        check_strength(model, cfg)
    return (augment(model, tokens, cfg) if with_recipe else model), tokens


class CagradState:
    def __init__(self, cfg):
        self.configuration = dict(c=float(cfg['cagrad_c']), rescale=cfg.get('cagrad_rescale', 1))
        self.updates = 0

    def state_dict(self):
        return dict(version='full_cagrad_v1', configuration=self.configuration, updates=self.updates)

    def load_state_dict(self, state):
        assert state['version'] == 'full_cagrad_v1' and state['configuration'] == self.configuration
        assert isinstance(state['updates'], int) and state['updates'] >= 0
        self.updates = state['updates']


def allocation(cfg, device):
    if accum_enabled(cfg):
        import probal_accum
        return probal_accum.AccumAllocation(cfg['method'], cfg.get('eta_q', 0.) if cfg['method'] == 'M2' else 0., cfg.get('alpha', .1), cfg.get('rho', 0.))
    algorithm = cfg.get('algorithm', 'legacy')
    if algorithm == 'cagrad':
        return CagradState(cfg)
    if algorithm == 'mafa':
        return MafaDgnController(alpha=cfg['mafa']['alpha'], lr=cfg['mafa']['task_lr'])
    if cfg['method'] in ('M0', 'M2'):
        alloc = set1.Allocation(cfg['method'], cfg.get('eta_q', 0.) if cfg['method'] == 'M2' else 0.,
                                cfg.get('alpha', .1), cfg.get('rho', 0.))
        if cfg.get('static_q') is not None:
            # run-v11 (prereg 2026-11-16, arm SW): ERM with fixed non-uniform group weights q; M0 never updates q.
            q = np.asarray(cfg['static_q'], dtype=np.float64)
            assert cfg['method'] == 'M0' and q.shape == (6,) and np.isfinite(q).all() and (q > 0).all() and abs(q.sum() - 1) < 1e-9
            alloc.q = q
        return alloc
    if cfg['method'] == 'FrozenLogits':
        return FrozenLogits(device=device, eps=cfg.get('eps', 1e-8))
    return base.FamoWeights('S5', device=device, gamma=cfg['gamma'], lr=cfg['xi_lr'], eps=cfg['eps'],
                            coefficient_rule=cfg.get('coefficient_rule', 'inverse_loss'))


def expected_controller_updates(cfg, step):
    return 0 if cfg.get('algorithm', 'legacy') == 'legacy' and cfg['method'] in ('M0', 'FrozenLogits') else step


class FullGradientBank(mafa_runtime.GradientBank):
    """Full FP32 storage on GPU or CPU; no coordinate/subspace approximation."""
    def __init__(self, model, location='gpu'):
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.sizes = [p.numel() for p in self.parameters]
        self.total = sum(self.sizes)
        self.device = self.parameters[0].device if location == 'gpu' else torch.device('cpu')
        self.bank = torch.empty((6, self.total), device=self.device, dtype=torch.float32)
        self.seen = [False] * len(self.parameters)

    def install(self, coefficients):
        co = torch.as_tensor(coefficients, device=self.device, dtype=torch.float32)
        assert co.shape == (6,) and torch.isfinite(co).all()
        # Keep output gradients on their parameter device, even for CPU storage.
        flat = torch.empty(self.total, device=self.parameters[0].device, dtype=torch.float32)
        for offset in range(0, self.total, 1048576):
            part = co @ self.bank[:, offset:offset + 1048576]
            flat[offset:offset + len(part)].copy_(part)
        offset = 0
        for parameter, n, seen in zip(self.parameters, self.sizes, self.seen):
            parameter.grad = flat[offset:offset + n].view_as(parameter) if seen else None
            offset += n


def solve_cagrad(gram, c, rescale=1):
    """Author CAGrad objective, six-task simplex, and mean-gradient synthesis.

    Reference: Cranial-XIX/CAGrad, nyuv2/utils.py cagrad; the 3-task outer
    overwrite_grad multiplier belongs to that benchmark's sum-loss convention.
    FP64 Gram/solver and c=0 exact ERM limit are explicit numerical choices.
    """
    matrix = np.asarray(gram, dtype=np.float64)
    if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
        raise ValueError('CAGrad requires a finite full six-task Gram')
    if not np.isfinite(c) or not 0 <= c < 1 or rescale != 1:
        raise ValueError('Unsupported CAGrad configuration')
    scale = max(float(np.abs(matrix).max()), 1e-30)
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=scale * 1e-10):
        raise ValueError('Nonsymmetric Gram')
    matrix = (matrix + matrix.T) / 2
    if np.linalg.eigvalsh(matrix).min() < -scale * 1e-8:
        raise ValueError('Non-PSD Gram')
    uniform = np.full(6, 1 / 6)
    if c == 0 or not np.any(matrix):
        return dict(coefficients=uniform.tolist(), weights=uniform.tolist(),
                    solver_status='EXACT_ERM_LIMIT' if c == 0 else 'ZERO_GRAM', success=True,
                    objective=0., c=float(c), rescale=rescale)
    g0_norm = np.sqrt(max(float(matrix.mean()), 0.) + 1e-8)
    radius = c * g0_norm + 1e-8
    linear = matrix @ uniform

    def objective(w):
        return (float(w @ linear) + radius * np.sqrt(max(float(w @ matrix @ w), 0.) + 1e-8)) / scale

    def jacobian(w):
        return (linear + radius * (matrix @ w) / np.sqrt(max(float(w @ matrix @ w), 0.) + 1e-8)) / scale

    solved = minimize(objective, uniform, jac=jacobian, method='SLSQP', bounds=[(0., 1.)] * 6,
                      constraints=[dict(type='eq', fun=lambda w: w.sum() - 1,
                                        jac=lambda w: np.ones(6))],
                      options=dict(ftol=1e-12, maxiter=1000))
    w = np.asarray(solved.x, dtype=np.float64)
    if not solved.success or not np.isfinite(w).all() or w.min() < -1e-8 or abs(w.sum() - 1) > 1e-7:
        raise FloatingPointError(f'CAGrad solver failed: {solved.message}')
    gradient = jacobian(w)
    gap = float(w @ gradient - gradient.min())
    if gap > 1e-5:
        raise FloatingPointError(f'CAGrad simplex stationarity residual {gap}')
    multiplier = radius / (np.sqrt(max(float(w @ matrix @ w), 0.)) + 1e-8)
    coefficients = (uniform + multiplier * w) / (1 + c * c)
    if not np.isfinite(coefficients).all():
        raise FloatingPointError('Nonfinite CAGrad direction')
    return dict(coefficients=coefficients.tolist(), weights=w.tolist(), success=True,
                solver_status=str(solved.message), iterations=int(solved.nit), objective=objective(w) * scale,
                simplex_stationarity_gap=gap, c=float(c), rescale=rescale,
                gradient_scale='mean_gradient_rescale1_no_task_count_multiplier')


def cagrad_update(model, tokens, optimizer, weights, stream, cfg):
    model.train(); optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    if not hasattr(weights, 'gradient_bank'):
        weights.gradient_bank = FullGradientBank(model, cfg.get('gradient_bank_device', 'gpu'))
    bank = weights.gradient_bank; bank.seen = [False] * len(bank.parameters)
    logical = stream.next_update(6); losses = np.zeros(6); micro = []
    device = next(model.parameters()).device
    assert sorted(g for g, _ in logical) == sorted(set1.GROUPS)
    phases = dict(forward_backward=0., gradient_capture=0., gram_solver=0., direction_optimizer=0.)
    for group, rows in logical:
        assert len(set1.execution_chunks(rows, cfg['execution_audio_seconds'])) == 1
        batch = collate(rows, tokens, device, 'research'); j = set1.GROUPS.index(group)
        optimizer.zero_grad(set_to_none=True); tick = time.perf_counter()
        loss, info = legacy.loss_one(model, batch)
        if not torch.isfinite(loss) or loss < 0:
            raise FloatingPointError('Nonfinite CAGrad CTC loss')
        losses[j] = float(loss.detach()); loss.backward(); del loss
        phases['forward_backward'] += _elapsed(tick, device); tick = time.perf_counter()
        bank.capture(j); optimizer.zero_grad(set_to_none=True)
        phases['gradient_capture'] += _elapsed(tick, device)
        micro.append(dict(group_id=group, utterance_ids=info['utterance_ids'], audio_seconds=info['audio_seconds'],
                          padded_audio_seconds=info['padded_audio_seconds'], ctc_sum=float(losses[j] * 4),
                          alignment_min_slack=min(info['alignment_slack'])))
        del batch
    tick = time.perf_counter(); gram, norms = bank.statistics()
    solved = solve_cagrad(gram, cfg['cagrad_c'], cfg.get('cagrad_rescale', 1))
    phases['gram_solver'] += _elapsed(tick, device); tick = time.perf_counter()
    bank.install(solved['coefficients'])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    optimizer.step(); weights.updates += 1
    phases['direction_optimizer'] += _elapsed(tick, device)
    return dict(seconds=_elapsed(started, device), L_before=losses.tolist(), L_after=None,
                a=solved['coefficients'], a_semantics='full_CAGrad_mean_direction_rescale1_not_simplex',
                cagrad=solved, raw_gram=gram.tolist(), gradient_l1=norms.tolist(),
                gradient_norm=float(norm), clip_triggered=bool(norm > cfg['grad_clip']),
                gradient_bank_bytes=bank.bank.numel() * 4, gradient_bank_device=str(bank.device),
                shared_parameters=bank.total, phase_seconds=phases, microbatches=micro,
                group_order=[g for g, _ in logical], batch_trace_sha256=legacy.trace_identity(logical),
                audio_seconds=sum(x['audio_seconds'] for x in micro), examples=sum(len(x['utterance_ids']) for x in micro),
                extra_student_audio_seconds=0., counts=dict(gradient_student_forwards=6, after_student_forwards=0))


def recipe_update(model, tokens, optimizer, weights, stream, cfg):
    """One six-language composite-loss update; only S5 has an after read."""
    loss_one = importlib.import_module('probal_recipe').loss_one
    model.train(); optimizer.zero_grad(set_to_none=True); started = time.perf_counter()
    device = next(model.parameters()).device; custom = feedback.model_generators(model)
    logical = stream.next_update(6)
    assert sorted(g for g, _ in logical) == sorted(set1.GROUPS)
    items = []
    for group, rows in logical:
        assert len(set1.execution_chunks(rows, cfg['execution_audio_seconds'])) == 1
        items.append(dict(group=group, batch=collate(rows, tokens, device, 'research')))
    losses = torch.zeros(6, device=device); use_famo = cfg['method'] == 'S5'
    z = weights.xi.softmax(-1).detach() if use_famo else losses.new_full((6,), 1 / 6)
    micro = []
    for item in items:
        j = set1.GROUPS.index(item['group']); item['state'] = feedback.capture_forward_state(model, custom)
        loss, info = loss_one(model, item['batch'], cfg)
        if not torch.isfinite(loss) or loss < 0:
            raise FloatingPointError('Nonfinite recipe loss')
        losses[j] = loss.detach()
        (z[j] * torch.log(loss + cfg['eps']) if use_famo else loss / 6).backward()
        micro.append(dict(group_id=item['group'], utterance_ids=info['utterance_ids'],
                          audio_seconds=info['audio_seconds'], padded_audio_seconds=info['padded_audio_seconds'],
                          composite_loss=float(loss.detach()),
                          loss_components={k: v for k, v in info.items() if k.startswith('recipe_')},
                          alignment_min_slack=min(info['alignment_slack'])))
        del loss
    if use_famo:
        normalizer = (z / (losses + cfg['eps'])).sum().detach()
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(normalizer)
        coefficients = weights.coefficients(losses)['a'].tolist()
    else:
        coefficients = z.tolist()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    optimizer.step()
    official = feedback.capture_forward_state(model, custom); sampler = signature(stream.state_dict())
    after, task = None, None
    if use_famo:
        after = torch.zeros_like(losses)
        try:
            for item in items:
                group = item['group']; legacy.restore_buffers(model, item['state']['buffers'])
                with feedback.isolated_rng(cfg['seed'], stream.steps, group, cfg['feedback_namespace'], custom,
                        replay_state=item['state']['rng'] if cfg['feedback_mode'] == 'coupled' else None):
                    with torch.no_grad():
                        loss, _ = loss_one(model, item['batch'], cfg)
                    if not torch.isfinite(loss) or loss < 0:
                        raise FloatingPointError('Nonfinite recipe after loss')
                    after[set1.GROUPS.index(group)] = loss.detach()
        finally:
            feedback.restore_forward_state(model, official, custom)
        before_potential = weights.potential(losses); after_potential = weights.potential(after)
        task = feedback._serial(weights.feedback(before_potential['F'], after_potential['F'], before_potential['v']))
    assert signature(feedback.capture_rng(custom)) == signature(official['rng'])
    assert signature(stream.state_dict()) == sampler
    audio = sum(x['audio_seconds'] for x in micro)
    return dict(seconds=_elapsed(started, device), L_before=losses.tolist(), L_after=None if after is None else after.tolist(),
                a=coefficients, z=z.tolist(), feedback=task, gradient_norm=float(norm),
                clip_triggered=bool(norm > cfg['grad_clip']), microbatches=micro,
                group_order=[g for g, _ in logical], batch_trace_sha256=legacy.trace_identity(logical),
                phase_seconds={}, audio_seconds=audio, extra_student_audio_seconds=audio if use_famo else 0.,
                examples=sum(len(x['utterance_ids']) for x in micro),
                counts=dict(gradient_student_forwards=6, after_student_forwards=6 if use_famo else 0),
                feedback_mode=cfg.get('feedback_mode') if use_famo else None)


def update(model, tokens, optimizer, weights, stream, cfg):
    if accum_enabled(cfg):
        import probal_accum
        return probal_accum.accum_update(model, tokens, optimizer, weights, stream, cfg)
    if recipe_enabled(cfg):
        return recipe_update(model, tokens, optimizer, weights, stream, cfg)
    algorithm = cfg.get('algorithm', 'legacy')
    if algorithm == 'cagrad':
        return cagrad_update(model, tokens, optimizer, weights, stream, cfg)
    if algorithm == 'mafa':
        if not hasattr(weights, 'gradient_bank'):
            weights.gradient_bank = FullGradientBank(model, cfg.get('gradient_bank_device', 'gpu'))
        return mafa_runtime.update(model, tokens, optimizer, weights, stream, cfg)
    if cfg['method'] == 'S5':
        return base.update(model, tokens, optimizer, weights, stream, cfg)
    if cfg['method'] == 'FrozenLogits':
        return frozen_logits_update(model, tokens, optimizer, weights, stream, cfg)
    if cfg.get('kernel') == 'set5' and cfg['method'] in ('M0', 'M2'):
        return base.set5.update(model, tokens, optimizer, weights, stream, cfg, stream.steps + 1)
    from pilot import train_update
    rec = train_update(model, tokens, optimizer, weights, stream, cfg)
    rec.update(a=rec['q_used'], L_before=[sum(v['sum'] for v in rec['group_losses'][g]) / 4 for g in set1.GROUPS],
               L_after=None, group_order=[r['group_id'] for r in rec['microbatches']],
               batch_trace_sha256=hashlib.sha256(json.dumps([(r['group_id'], r['utterance_ids']) for r in rec['microbatches']], ensure_ascii=False).encode()).hexdigest(),
               phase_seconds={'model_update_including_input': rec['seconds']}, extra_student_audio_seconds=0.)
    return rec


def source_files(cfg):
    files = base.source_files(cfg)
    names = ['src/probal_competitive.py', 'scripts/competitive_train.py', 'src/gaptune_stage07a.py',
             'src/probel_stage10_mafa.py', 'src/probel_stage10_mafa_runtime.py']
    if recipe_enabled(cfg):
        names.append('src/probal_recipe.py')
    if op_features_enabled(cfg):
        names.append('src/probal_devloss.py')
    if accum_enabled(cfg):
        names.append('src/probal_accum.py')
    names += ['src/probal_paths.py','src/probal_sets.py','src/probal_protocol.py','src/probal_randomness.py','scripts/train.py']
    files.update({str(TREE / name): sha256(TREE / name) for name in names})
    if cfg.get('set'):
        p = TREE / 'configs/sets' / (cfg['set'] + '.json')
        files[str(p)] = sha256(p)
    if cfg.get('protocol_file'):
        files[cfg['protocol_file']] = sha256(cfg['protocol_file'])
    return files


def checkpoint(model, optimizer, weights, stream, cfg, step, meta, initial_identity, sources):
    return dict(version=VERSION, model=model.state_dict(), optimizer=optimizer.state_dict(),
                allocation=weights.state_dict(), sampler=stream.state_dict(), rng=set1.rng_state(),
                feedback_rng=feedback.capture_rng(feedback.model_generators(model)),
                config=cfg, config_sha256=config_identity(cfg), step=step, next_step=step + 1, accepted_updates=step,
                data_sha256=cfg['data_sha256'], meta=copy.deepcopy(meta), initial_identity=initial_identity,
                source_files=sources, scheduler=scheduler_state(cfg, step))


def restore_training(state, model, optimizer, weights, stream, cfg):
    assert state['version'] == VERSION and scientific_config(state['config']) == scientific_config(cfg)
    assert state['config_sha256'] == config_identity(cfg) and state['data_sha256'] == cfg['data_sha256']
    step = state['step']; assert state['next_step'] == step + 1 == state['accepted_updates'] + 1
    model.load_state_dict(state['model'], strict=True); optimizer.load_state_dict(state['optimizer'])
    weights.load_state_dict(state['allocation']); stream.load_state_dict(state['sampler'])
    assert stream.steps == step and weights.updates == expected_controller_updates(cfg, step)
    assert state['scheduler'] == scheduler_state(cfg, step)
    assert math.isfinite(state['meta']['training_seconds']) and state['meta']['training_seconds'] >= 0
    if step:
        base.check_optimizer(optimizer, step)
        assert all(pg['lr'] == lr_for(cfg, step) for pg in optimizer.param_groups)
    feedback.restore_all_rng(state['feedback_rng'], feedback.model_generators(model))
    assert signature(set1.rng_state()) == signature(state['rng'])
    return step


def completion(cfg, step, training_seconds):
    budget = cfg.get('training_budget_seconds')
    if budget is None:
        return 'COMPLETE' if step == cfg['steps'] else None
    if training_seconds >= budget:
        return 'COMPLETE'
    if step >= cfg.get('max_steps', 12000):
        return 'STEP_CAP_BEFORE_BUDGET'
    return None
