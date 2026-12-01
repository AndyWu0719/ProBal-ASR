"""Stage10 P-I: original S5 model update, independently randomized after feedback.

The historical coupled kernel is unchanged. ``feedback_mode='coupled'`` here is
a diagnostic degeneration, not a replacement for historical P-C evidence.
"""
import copy
import hashlib
import json
import math
import pickle
import random
import time
from contextlib import contextmanager

import numpy as np
import torch

from gaptune_pilot import GROUPS, execution_chunks, rng_state, restore_rng
from gaptune_runtime import collate
from gaptune_stage04_runtime import buffer_state, restore_buffers, loss_one, trace_identity

VERSION = "stage10_independent_feedback_v1"
DEFAULT_NAMESPACE = "probel_stage10/pi_after/v1"
_GENERATOR_TYPES = (torch.Generator, random.Random, np.random.RandomState, np.random.Generator)


def stable_seed(seed, step, group, namespace):
    """Stable 63-bit seed, independent of Python hash and GPU physical index."""
    payload = json.dumps([VERSION, int(seed), int(step), str(group), str(namespace)],
                         ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 63)


def model_generators(model):
    """Find actual module-owned generators, including small attribute containers.

    Sampler RNG is deliberately excluded: it is preserved, never randomized for
    a feedback forward. The caller can supply additional generators explicitly.
    """
    found, seen = {}, set()

    def inspect(name, value, depth=0):
        if isinstance(value, _GENERATOR_TYPES):
            if id(value) not in seen:
                seen.add(id(value))
                found[name] = value
        elif depth < 2 and isinstance(value, dict):
            for key, child in sorted(value.items(), key=lambda pair: str(pair[0])):
                inspect(f"{name}.{key}", child, depth + 1)
        elif depth < 2 and isinstance(value, (list, tuple)):
            for key, child in enumerate(value):
                inspect(f"{name}.{key}", child, depth + 1)

    for module_name, module in model.named_modules():
        for key, value in sorted(vars(module).items()):
            if key not in {"_modules", "_parameters", "_buffers"}:
                inspect(f"{module_name or '<root>'}.{key}", value)
    return found


def _generator_state(generator):
    if isinstance(generator, torch.Generator):
        return generator.get_state().clone()
    if isinstance(generator, random.Random):
        return generator.getstate()
    if isinstance(generator, np.random.RandomState):
        return copy.deepcopy(generator.get_state())
    return copy.deepcopy(generator.bit_generator.state)


def _restore_generator(generator, state):
    if isinstance(generator, (torch.Generator, np.random.RandomState)):
        generator.set_state(state)
    elif isinstance(generator, random.Random):
        generator.setstate(state)
    else:
        generator.bit_generator.state = copy.deepcopy(state)


def capture_rng(custom_generators=None):
    state = rng_state()
    state["custom"] = {name: _generator_state(g)
                       for name, g in (custom_generators or {}).items()}
    return state


def restore_all_rng(state, custom_generators=None):
    restore_rng(state)
    custom_generators = custom_generators or {}
    if state.get("custom", {}).keys() != custom_generators.keys():
        raise ValueError("Custom generator registration changed")
    for name, value in state.get("custom", {}).items():
        _restore_generator(custom_generators[name], value)


def state_digest(value):
    """Content identity for RNG/sampler state; excludes tensor storage identity."""
    digest = hashlib.sha256()

    def add(v):
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            digest.update(str((a.dtype, a.shape)).encode()); digest.update(a.tobytes())
        elif isinstance(v, np.ndarray):
            digest.update(str((v.dtype, v.shape)).encode()); digest.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v):
                digest.update(str(k).encode()); add(v[k])
        elif isinstance(v, (list, tuple)):
            digest.update(str((type(v).__name__, len(v))).encode())
            for x in v:
                add(x)
        else:
            digest.update(pickle.dumps(v, protocol=4))
    add(value)
    return digest.hexdigest()


def seed_all_rng(seed, custom_generators=None):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for name, generator in (custom_generators or {}).items():
        sub_seed = stable_seed(seed, 0, name, "custom_generator")
        if isinstance(generator, torch.Generator):
            generator.manual_seed(sub_seed)
        elif isinstance(generator, random.Random):
            generator.seed(sub_seed)
        elif isinstance(generator, np.random.RandomState):
            generator.seed(sub_seed % (2 ** 32))
        else:
            generator.bit_generator.state = type(generator.bit_generator)(sub_seed).state


@contextmanager
def isolated_rng(seed, step, group, namespace=DEFAULT_NAMESPACE,
                 custom_generators=None, replay_state=None):
    """Independent or exact-replay RNG, restoring caller state on every exit."""
    saved = capture_rng(custom_generators)
    draw_seed = stable_seed(seed, step, group, namespace)
    try:
        if replay_state is None:
            seed_all_rng(draw_seed, custom_generators)
        else:
            restore_all_rng(replay_state, custom_generators)
        yield draw_seed
    finally:
        restore_all_rng(saved, custom_generators)


def capture_forward_state(model, custom_generators=None):
    return {"rng": capture_rng(custom_generators), "buffers": buffer_state(model)}


def restore_forward_state(model, state, custom_generators=None):
    restore_all_rng(state["rng"], custom_generators)
    restore_buffers(model, state["buffers"])


EVAL_NAMESPACE = "probal_h20/famo_eval/v1"


def eval_losses(model, items, custom, seed, step, phase, namespace=EVAL_NAMESPACE):
    """FAMO-Eval progress measurement (docs/02 §2.1): eval mode + no_grad on the same batches.

    Deterministic by construction (dropout, LayerDrop, SpecAugment and HF masking are off in eval
    mode). Any incidental draws (e.g. HF LayerDrop always samples torch.rand) happen inside an
    isolated RNG scope, and the caller's RNG, buffers and train/eval flag are restored on exit,
    so the formal training stream is unchanged. Returns a dict group -> detached scalar loss.
    """
    saved = capture_forward_state(model, custom)
    was_training = model.training
    values = {}
    try:
        model.eval()
        for item in items:
            restore_buffers(model, item["state"]["buffers"])
            with isolated_rng(seed, step, item["group"], f"{namespace}/{phase}", custom):
                with torch.no_grad():
                    value, _ = loss_one(model, item["batch"])
            values[item["group"]] = value.detach()
            del value
    finally:
        model.train(was_training)
        restore_forward_state(model, saved, custom)
    return values


FRESH_NAMESPACE = "probal_h20/mech_fresh_paired/v1"


def fresh_losses(model, items, custom, seed, step, namespace=FRESH_NAMESPACE):
    """Fresh paired measurement (run-v11, prereg 2026-11-16 mechanism experiments, arm FP).

    Train mode + no_grad on the same batches under a NEW realization seeded from (seed, step, group, namespace).
    The kernel calls this once at theta_t (before the model step) and once at theta_{t+1}: the same (seed, step,
    group) reseeds every generator identically, so both losses share one realization that the update did not see.
    Every read starts from the group's formal pre-forward buffers; the caller's RNG and buffers are restored on exit.
    Returns (dict group -> detached scalar loss, dict group -> draw seed).
    """
    if not model.training:
        raise AssertionError("Fresh paired measurement is a train-mode measurement")
    saved = capture_forward_state(model, custom)
    values, seeds = {}, {}
    try:
        for item in items:
            restore_buffers(model, item["state"]["buffers"])
            with isolated_rng(seed, step, item["group"], namespace, custom) as draw_seed:
                seeds[item["group"]] = draw_seed
                with torch.no_grad():
                    value, _ = loss_one(model, item["batch"])
            values[item["group"]] = value.detach()
            del value
    finally:
        restore_forward_state(model, saved, custom)
    return values, seeds


NOISE_VERSION = "mech_noise_v1"


def noise_draw(config, step):
    """Zero-mean Gaussian added to the paired progress (run-v11, prereg 2026-11-16, arm NI).

    config["feedback_noise"] = {version, namespace, window, groups, variance: [[6 values] per window], source}.
    Window w = min((step - 1) // window, number of windows - 1). Each group's draw comes from its own numpy Generator
    seeded from (seed, step, group, namespace): no global, model or sampler RNG is touched.
    Returns (zeta list in GROUPS order, sd list, window index, dict group -> draw seed).
    """
    spec = config["feedback_noise"]
    if spec.get("version") != NOISE_VERSION:
        raise ValueError("Unknown feedback_noise version")
    w = min((int(step) - 1) // int(spec["window"]), len(spec["variance"]) - 1)
    zeta, sd, seeds = [], [], {}
    for group in GROUPS:
        draw_seed = stable_seed(config["seed"], step, group, spec["namespace"])
        sigma = math.sqrt(float(spec["variance"][w][spec["groups"].index(group)]))
        zeta.append(sigma * float(np.random.default_rng(draw_seed).standard_normal()))
        sd.append(sigma); seeds[group] = draw_seed
    return zeta, sd, w, seeds


SHADOW_NAMESPACE = "probal_h20/d3_shadow/v1"


def shadow_measure(model, items, custom, config, step, mode, official, formal_after):
    """D3 shadow measurement (prereg 2026-10-26 addendum D3): record-only, never feeds training.

    At theta_{t+1}, after the formal after-read and before the task feedback, re-read every group's formal
    batch in train mode under no_grad:
      * K independent reads: global (and model-owned) RNG reseeded per (seed, step, group,
        '<SHADOW_NAMESPACE>/ind/<k>'), i.e. FAMO-type draws in a namespace disjoint from FAMO's own;
      * one paired read: the group's formal pre-forward RNG and buffers are replayed (ProBal-type read).
        In a coupled run this repeats the formal after-read; bitwise equality is recorded.
    Every read starts from the group's formal pre-forward buffers. RNG and buffers are restored to the
    official post-step state on exit; the caller re-checks RNG and sampler identity.
    """
    if mode not in ("coupled", "independent"):
        raise ValueError("Shadow measurement is defined for coupled/independent feedback only")
    K = int(config["shadow_k"])
    device = formal_after.device
    ind = torch.zeros((K, 6), device=device, dtype=formal_after.dtype)
    paired = torch.zeros_like(formal_after)
    seeds = {}
    ts = time.perf_counter()
    try:
        for item in items:
            group = item["group"]; j = GROUPS.index(group); draws = []
            for k in range(K):
                restore_buffers(model, item["state"]["buffers"])
                with isolated_rng(config["seed"], step, group, f"{SHADOW_NAMESPACE}/ind/{k}", custom) as draw_seed:
                    draws.append(draw_seed)
                    with torch.no_grad():
                        value, _ = loss_one(model, item["batch"])
                    ind[k, j] = value.detach(); del value
            restore_buffers(model, item["state"]["buffers"])
            with isolated_rng(config["seed"], step, group, f"{SHADOW_NAMESPACE}/paired", custom,
                              replay_state=item["state"]["rng"]):
                with torch.no_grad():
                    value, _ = loss_one(model, item["batch"])
                paired[j] = value.detach(); del value
            seeds[group] = draws
    finally:
        restore_forward_state(model, official, custom)
    if not (torch.isfinite(ind).all() and torch.isfinite(paired).all()):
        raise FloatingPointError("Nonfinite shadow after-loss")
    return {"version": "d3_shadow_v1", "every": int(config["shadow_every"]), "k": K, "namespace": SHADOW_NAMESPACE,
            "L_after_ind": ind.tolist(), "L_after_paired": paired.tolist(),
            "paired_equals_formal": bool(torch.equal(paired, formal_after)) if mode == "coupled" else None,
            "seeds": seeds, "seconds": _elapsed(ts, device), "student_forwards": 6 * (K + 1)}


def generator_audit(model, stream=None):
    generators = model_generators(model)
    return {"global": ["python", "numpy_legacy", "torch_cpu", "torch_cuda_visible_devices"],
            "model_custom": {name: {"type": type(g).__name__,
                                     "device": str(g.device) if isinstance(g, torch.Generator) else "cpu"}
                             for name, g in generators.items()},
            "sampler_rng_type": type(getattr(stream, "rng", None)).__name__,
            "sampler_policy": "state_dict/load_state_dict preserved; never feedback-reseeded",
            "discovery_scope": "named_modules direct attributes and dict/list/tuple containers to depth 2"}


def _elapsed(start, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def _serial(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: _serial(v) for k, v in value.items()}
    return value


def update(model, tokens, optimizer, weights, stream, config, *, capture_hook=None,
           no_model_step=False, feedback_mode=None):
    """One standard S5 update with a changed *after* RNG coupling only.

    Hooks receive (event_name, payload) before the model step and after the model
    step/before feedback. Payload references the live model and materialized
    batches, with detached losses and RNG/buffer snapshots but no encoder graph.
    A hook may copy theta to CPU; it must not mutate model/optimizer parameters.
    Hook RNG/buffer/sampler side effects are isolated. Retention is caller-owned.
    """
    if config["method"] != "S5" or weights.method != "S5":
        raise ValueError("Stage10 P-I is defined only for the frozen pure S5 path")
    mode = feedback_mode or config.get("feedback_mode", "independent")
    if mode not in {"independent", "coupled", "eval", "independent_k", "fresh_paired"}:
        raise ValueError(f"Unknown feedback coupling: {mode}")
    # FAMO-K (prereg 2026-10-26 §4, 2d): K independent train-mode after measurements per group; draw 0 is
    # exactly FAMO's (same namespace), draws k>=1 use '<namespace>/famo_k/<k>'; delta uses the mean of
    # log(L_after_k + eps). K=1 is bitwise FAMO.
    K = int(config.get("feedback_k", 1)) if mode == "independent_k" else 1
    if K < 1:
        raise ValueError("feedback_k must be >= 1")
    device = weights.xi.device
    custom = model_generators(model)
    model.train(); optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    logical = stream.next_update(6)
    step = int(stream.steps)
    if step < 1:
        raise ValueError("stream.steps must count completed next_update calls")
    sampler_after = copy.deepcopy(stream.state_dict())
    items = []
    for group, rows in logical:
        for chunk in execution_chunks(rows, config["execution_audio_seconds"]):
            items.append({"group": group, "rows": chunk,
                          "batch": collate(chunk, tokens, device, "research")})
    if len(items) != 6 or sorted(g for g, _ in logical) != sorted(GROUPS):
        raise ValueError("Original S5 requires one execution chunk per each of six groups")
    z = weights.xi.softmax(-1).detach()
    losses = torch.zeros(6, device=device, dtype=weights.xi.dtype)
    micro, forward_seconds = [], 0.
    # run-v8: gradient-side coefficient rule. "inverse_loss" is the historical rule (default, byte-for-byte the
    # previous statements); "direct" back-propagates sum_l sg(z_l) * L_l, i.e. a = z (sums to 1, no normalizer).
    rule = config.get("coefficient_rule", "inverse_loss")
    if rule not in ("inverse_loss", "direct"):
        raise ValueError(f"Unknown coefficient_rule {rule!r}")
    if rule != getattr(weights, "coefficient_rule", "inverse_loss"):
        raise ValueError("config coefficient_rule differs from the controller's coefficient_rule")
    for item in items:
        item["state"] = capture_forward_state(model, custom)
        ts = time.perf_counter()
        value, info = loss_one(model, item["batch"])
        losses[GROUPS.index(item["group"])] += value.detach()
        item["before"], item["info"] = value.detach(), info
        if rule == "direct":
            (z[GROUPS.index(item["group"])] * value).backward()
        else:
            (z[GROUPS.index(item["group"])] * torch.log(value + weights.eps)).backward()
        del value
        forward_seconds += _elapsed(ts, device)
        micro.append({"group_id": item["group"], "utterance_ids": info["utterance_ids"],
                      "audio_seconds": info["audio_seconds"],
                      "padded_audio_seconds": info["padded_audio_seconds"],
                      "ctc_sum": float(item["before"] * 4),
                      "alignment_min_slack": min(info["alignment_slack"])})
    coeff, before = weights.coefficients(losses), weights.potential(losses)
    if rule == "inverse_loss":
        normalizer = (z / (losses + weights.eps)).sum().detach()
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(normalizer)

    def hook(event, official_state):
        if capture_hook is None:
            return
        payload = {"model": model, "items": items, "logical_batches": logical,
                   "L_before": losses.detach().clone(), "coefficients": coeff,
                   "potential_before": before, "step": step, "config": config,
                   "official_state": official_state, "official_poststep": official_state if event.startswith("after_") else None,
                   "weights_state": weights.state_dict(), "custom_generators": custom,
                   "sampler_state": sampler_after}
        try:
            capture_hook(event, payload)
        finally:
            restore_forward_state(model, official_state, custom)
            stream.load_state_dict(sampler_after)

    formal_before_step = capture_forward_state(model, custom)
    hook("before_model_step", formal_before_step)
    eval_before, eval_before_seconds = None, 0.
    if mode == "eval":
        ts = time.perf_counter()
        values = eval_losses(model, items, custom, config["seed"], step, "before")
        eval_before = torch.zeros_like(losses)
        for group, value in values.items():
            eval_before[GROUPS.index(group)] = value
        eval_before_seconds = _elapsed(ts, device)
        if state_digest(capture_rng(custom)) != state_digest(formal_before_step["rng"]):
            raise AssertionError("FAMO-Eval before-measurement advanced formal training RNG")
    # run-v11 (arm FP): fresh paired before-reading at theta_t, under the realization that the after-reading replays.
    fresh_before, fresh_before_seconds, fresh_seeds = None, 0., None
    if mode == "fresh_paired":
        ts = time.perf_counter()
        values, fresh_seeds = fresh_losses(model, items, custom, config["seed"], step)
        fresh_before = torch.zeros_like(losses)
        for group, value in values.items():
            fresh_before[GROUPS.index(group)] = value
        fresh_before_seconds = _elapsed(ts, device)
        if state_digest(capture_rng(custom)) != state_digest(formal_before_step["rng"]):
            raise AssertionError("Fresh paired before-measurement advanced formal training RNG")
    probe_names = {"ctc.ctc_lo.weight", "frontend.upstream.upstream.model.feature_extractor.conv_layers.0.conv.weight",
                   "frontend.upstream.upstream.model.encoder.layers.0.attention.q_proj.weight"}
    probes = {n: p for n, p in model.named_parameters() if n in probe_names}
    probe_before = {n: p.detach().flatten()[:1024].clone() for n, p in probes.items()}
    ts = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
    if not no_model_step:
        optimizer.step()
    optimizer_seconds = _elapsed(ts, device)
    probe_change = {n: float((p.detach().flatten()[:1024] - probe_before[n]).norm()) for n, p in probes.items()}
    official = capture_forward_state(model, custom)
    hook("after_model_step_before_feedback", official)
    after_losses = torch.zeros_like(losses)
    after_k = torch.zeros((K, 6), device=device, dtype=losses.dtype) if mode == "independent_k" else None
    seeds, after_rng_ids = {}, {}
    ts = time.perf_counter()
    try:
        for item in (items if mode not in ("eval", "independent_k", "fresh_paired") else []):
            group = item["group"]
            restore_buffers(model, item["state"]["buffers"])
            with isolated_rng(config["seed"], step, group,
                              config.get("feedback_namespace", DEFAULT_NAMESPACE), custom,
                              replay_state=item["state"]["rng"] if mode == "coupled" else None) as draw_seed:
                seeds[group] = draw_seed if mode == "independent" else None
                after_rng_ids[group] = state_digest(capture_rng(custom))
                with torch.no_grad():
                    value, _ = loss_one(model, item["batch"])
                if no_model_step and mode == "coupled":
                    torch.testing.assert_close(value, item["before"], rtol=1e-5, atol=1e-6)
                after_losses[GROUPS.index(group)] = value.detach()
                del value
        if mode == "independent_k":
            base_ns = config.get("feedback_namespace", DEFAULT_NAMESPACE)
            for item in items:
                group = item["group"]; draws, ids = [], []
                for k in range(K):
                    restore_buffers(model, item["state"]["buffers"])
                    with isolated_rng(config["seed"], step, group, base_ns if k == 0 else f"{base_ns}/famo_k/{k}",
                                      custom, replay_state=None) as draw_seed:
                        draws.append(draw_seed); ids.append(state_digest(capture_rng(custom)))
                        with torch.no_grad():
                            value, _ = loss_one(model, item["batch"])
                        after_k[k, GROUPS.index(group)] = value.detach()
                        del value
                seeds[group], after_rng_ids[group] = draws, ids
            after_losses = after_k[0].clone()
        if mode == "eval":
            values = eval_losses(model, items, custom, config["seed"], step, "after")
            for group, value in values.items():
                after_losses[GROUPS.index(group)] = value
            if no_model_step and not torch.equal(after_losses, eval_before):
                raise AssertionError("FAMO-Eval without a model step must give identical eval losses (delta=0)")
        if mode == "fresh_paired":
            values, seeds_after = fresh_losses(model, items, custom, config["seed"], step)
            if seeds_after != fresh_seeds:
                raise AssertionError("Fresh paired after-reading must replay the before-reading's realization")
            for group, value in values.items():
                after_losses[GROUPS.index(group)] = value
            seeds = {g: fresh_seeds[g] for g in GROUPS}
            if no_model_step and not torch.equal(after_losses, fresh_before):
                raise AssertionError("Fresh paired reading without a model step must give identical losses (delta=0)")
    finally:
        restore_forward_state(model, official, custom)
        stream.load_state_dict(sampler_after)
    after_seconds = _elapsed(ts, device)
    # D3 shadow (record-only): every `shadow_every` updates; absent key = historical behaviour, no extra reads.
    shadow = None
    if config.get("shadow_every") and not no_model_step and step % int(config["shadow_every"]) == 0:
        shadow = shadow_measure(model, items, custom, config, step, mode, official, after_losses)
    after = weights.potential(after_losses)
    # FAMO-Eval: delta = log(L-eval + eps) - log(L+eval + eps); coefficients a and the gradient side
    # still use the train-mode L_before (docs/02 §2.1). For S5 the xi feedback does not use v.
    measured_before = weights.potential(eval_before) if mode == "eval" else weights.potential(fresh_before) if mode == "fresh_paired" else before
    after_F = after["F"]
    if mode == "independent_k" and K > 1:
        after_F = torch.stack([weights.potential(after_k[k])["F"] for k in range(K)]).mean(0)
    # run-v11 (arm NI): the controller reads the paired progress plus zero-mean noise; the update side is unchanged.
    noise = None
    if config.get("feedback_noise") is not None:
        if mode != "coupled":
            raise ValueError("feedback_noise is defined for coupled (paired) feedback only")
        zeta, sd, window, noise_seeds = noise_draw(config, step)
        after_F = after_F - torch.tensor(zeta, device=after_F.device, dtype=after_F.dtype)   # delta = paired delta + zeta
        noise = {"version": NOISE_VERSION, "window": window, "zeta": zeta, "sd": sd, "seeds": noise_seeds}
    ts = time.perf_counter()
    feedback = {} if no_model_step else weights.feedback(measured_before["F"].detach(), after_F.detach(), before["v"].detach())
    task_seconds = _elapsed(ts, device)
    if state_digest(capture_rng(custom)) != state_digest(official["rng"]):
        raise AssertionError("Feedback advanced formal training RNG")
    if state_digest(stream.state_dict()) != state_digest(sampler_after):
        raise AssertionError("Feedback advanced the formal training sampler")
    _elapsed(start, device)
    audio_seconds = sum(v["audio_seconds"] for v in micro)
    record = {"version": VERSION, "feedback_mode": mode, "step": step,
            "seconds": time.perf_counter() - start, "logical_batches": 6,
            "execution_microbatches": 6, "microbatches": micro,
            "batch_trace_sha256": trace_identity(logical), "group_order": [g for g, _ in logical],
            "L_before": losses.tolist(), "L_after": after_losses.tolist(), "rref": None,
            **{k: _serial(coeff[k]) for k in ["z", "a0", "m", "a"]},
            "potential_before": _serial(before), "potential_after": _serial(after), "feedback": _serial(feedback),
            "gradient_norm": float(norm), "clip_triggered": bool(norm > config["grad_clip"]),
            "probe_update_l2": probe_change, "replay_max_abs": 0., "replay_max_relative": 0.,
            "replay_error_fields_policy": "legacy schema zero placeholders; independent after is not a replay-equality check",
            "train_rng_restored": True, "sampler_restored": True,
            "phase_seconds": {"before_and_S5_backward": forward_seconds, "replay_and_backward": 0.,
                              "after_feedback_forward": after_seconds, "optimizer": optimizer_seconds,
                              "task_feedback": task_seconds, "reference_forward": 0., "reference_transfer": 0.},
            "counts": {"gradient_student_forwards": 6, "pre_read_student_forwards": 0,
                       "after_student_forwards": 6, "reference_forwards": 0},
            "audio_seconds": audio_seconds, "extra_student_audio_seconds": audio_seconds,
            "reference_audio_seconds": 0., "examples": sum(len(v["utterance_ids"]) for v in micro),
            "no_model_step": no_model_step, "controller_updates": weights.updates,
            "feedback_rng_seeds": seeds, "feedback_rng_state_sha256": after_rng_ids,
            "generator_audit": generator_audit(model, stream)}
    if rule != "inverse_loss":
        record["coefficient_rule"] = rule      # recorded only for a non-default rule; historical rows keep their schema
    if mode == "eval":
        record.update(L_before_eval=eval_before.tolist(), L_after_eval=after_losses.tolist(),
                      potential_before_eval=_serial(measured_before),
                      replay_error_fields_policy="FAMO-Eval: after/before measured in eval mode; no replay")
        record["phase_seconds"]["eval_before_forward"] = eval_before_seconds
        record["counts"]["pre_read_student_forwards"] = 6
        record["extra_student_audio_seconds"] = 2 * audio_seconds
    if mode == "independent_k":
        record.update(feedback_k=K, L_after_k=after_k.tolist(), F_after_mean=_serial(after_F),
                      replay_error_fields_policy="FAMO-K: K independent train-mode after draws; delta uses mean log after-loss")
        record["counts"]["after_student_forwards"] = 6 * K
        record["extra_student_audio_seconds"] = K * audio_seconds
    if mode == "fresh_paired":
        record.update(L_before_fresh=fresh_before.tolist(), L_after_fresh=after_losses.tolist(),
                      potential_before_fresh=_serial(measured_before), fresh_namespace=FRESH_NAMESPACE,
                      replay_error_fields_policy="Fresh paired: before/after read in train mode under one new shared realization; no replay of the training pass")
        record["phase_seconds"]["fresh_before_forward"] = fresh_before_seconds
        record["counts"]["pre_read_student_forwards"] = 6
        record["extra_student_audio_seconds"] = 2 * audio_seconds
    if noise is not None:
        record["feedback_noise"] = noise
    if shadow is not None:
        record["shadow"] = shadow
        record["counts"]["shadow_student_forwards"] = shadow["student_forwards"]
        record["phase_seconds"]["shadow_forward"] = shadow["seconds"]
    return record
