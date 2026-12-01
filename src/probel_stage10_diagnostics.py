"""Small Stage10 feedback diagnostics helpers; no model construction or jobs."""
import copy
import hashlib
import inspect
from contextlib import contextmanager

import numpy as np
import torch

from gaptune_stage04_weights import FamoWeights


def draw_plan(config):
    """Each tuple is (family, draw, variant, namespace); phases share seeds."""
    out = []
    for family, count, namespace in [
        ("reference", config["reference_draws"], config["reference_namespace"]),
        ("fresh", config["evaluation_draws"], config["evaluation_namespace"] + "/fresh"),
        ("independent", config["evaluation_draws"], config["evaluation_namespace"] + "/independent"),
    ]:
        out.extend((family, r, "base", f"{namespace}/draw{r}") for r in range(count))
    for r in range(config["no_update_draws"]):
        namespace = config["no_update_namespace"] + f"/draw{r}"
        out.extend([("no_update", r, "base", namespace),
                    ("no_update", r, "repeat", namespace),
                    ("no_update", r, "prime", namespace + "/independent_prime")])
    return out


class MaskAudit:
    """Observe the actual HF mask function and executed wav2vec2 encoder layers.

    It does not draw RNG, change masks or retain hidden tensors. Layer execution
    is only recorded inside a forward observation, excluding checkpoint backward
    recomputation. This observes execution, not the numerical layerdrop draw.
    """
    def __init__(self, model):
        import transformers.models.wav2vec2.modeling_wav2vec2 as module
        self.module, self.model, self.active = module, model, None
        self.original = module._compute_mask_indices
        self.handles = []
        self.encoders = {}
        for name, sub in model.named_modules():
            if type(sub).__name__ in {"Wav2Vec2Encoder", "Wav2Vec2EncoderStableLayerNorm"}:
                self.encoders[name] = {"layers": len(sub.layers),
                                       "layerdrop_probability": float(sub.config.layerdrop),
                                       "module": sub}
        self.source = inspect.getsourcefile(self.original)
        self.source_sha256 = hashlib.sha256(open(self.source, "rb").read()).hexdigest()

    def __enter__(self):
        def traced(*args, **kwargs):
            result = self.original(*args, **kwargs)
            if self.active is not None:
                values = np.asarray(result, dtype=np.bool_)
                self.active["mask_calls"].append({
                    "shape": list(values.shape), "masked_count": int(values.sum()),
                    "elements": int(values.size), "per_row_masked_count": values.sum(axis=1).astype(int).tolist(),
                    "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                    "mask_prob": float(kwargs.get("mask_prob", args[1] if len(args) > 1 else 0.)),
                    "mask_length": int(kwargs.get("mask_length", args[2] if len(args) > 2 else 0)),
                })
            return result
        self.module._compute_mask_indices = traced
        for name, info in self.encoders.items():
            for index, layer in enumerate(info["module"].layers):
                def entered(module, args, name=name, index=index):
                    if self.active is not None:
                        self.active["layer_execution"][name].append(index)
                self.handles.append(layer.register_forward_pre_hook(entered))
        return self

    def __exit__(self, *exc):
        self.module._compute_mask_indices = self.original
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @contextmanager
    def observe(self):
        if self.active is not None:
            raise RuntimeError("Nested mask observation is ambiguous")
        trace = {"mask_calls": [], "layer_execution": {name: [] for name in self.encoders},
                 "model_training": bool(self.model.training), "grad_enabled": bool(torch.is_grad_enabled()),
                 "encoder_training": {name: bool(info["module"].training) for name, info in self.encoders.items()}}
        self.active = trace
        try:
            yield trace
        finally:
            self.active = None
            trace["layer_skipped"] = {name: sorted(set(range(info["layers"])) - set(trace["layer_execution"][name]))
                                      for name, info in self.encoders.items()}
            trace["layerdrop_probability"] = {name: info["layerdrop_probability"] for name, info in self.encoders.items()}


def mask_comparison(before, after):
    a, b = before["mask_calls"], after["mask_calls"]
    matching = len(a) == len(b) and all(x == y for x, y in zip(a, b))
    layer_same = before["layer_execution"] == after["layer_execution"]
    return {"mask_events_before": len(a), "mask_events_after": len(b),
            "actual_mask_observed": bool(a or b), "mask_events_equal": bool(matching),
            "layer_execution_equal": bool(layer_same),
            "any_observed_stochastic_event_differs": bool(not matching or not layer_same)}


def log_losses(observations, family, draw, variant, theta, groups):
    return np.asarray([observations[(theta, family, draw, variant, group)]["log_loss"]
                       for group in groups], dtype=np.float64)


def task_counterfactual(allocation_state, delta, probe_loss):
    """One fresh copy of the original task Adam; model never updated here."""
    cfg = allocation_state["configuration"]
    weights = FamoWeights("S5", device="cpu", dtype=allocation_state["xi"].dtype,
                          gamma=cfg["gamma"], lr=cfg["lr"], eps=cfg["eps"],
                          alpha=cfg["alpha"], kappa=cfg["kappa"])
    state = copy.deepcopy(allocation_state)
    # The frozen source loaded on CPU already has CPU tensors. Permit hook states
    # originating on GPU without carrying task optimizer tensors to that GPU.
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cpu(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cpu(v) for v in value)
        return value
    weights.load_state_dict(cpu(state))
    original = weights.xi.detach().clone()
    d = torch.as_tensor(delta, dtype=original.dtype)
    probe = torch.as_tensor(probe_loss, dtype=original.dtype)
    feedback = weights.feedback(d, torch.zeros_like(d), 1. / (probe + weights.eps))
    coefficients = weights.coefficients(probe)
    assert weights.updates == allocation_state["updates"] + 1
    return {"delta": d.tolist(), "h": feedback["h"].tolist(),
            "delta_xi": (weights.xi.detach() - original).tolist(),
            "xi_after": weights.xi.detach().tolist(), "z_after": coefficients["z"].tolist(),
            "a_next_fixed_probe": coefficients["a"].tolist(), "probe_L": probe.tolist(),
            "task_optimizer_step": weights.updates}


def vector_comparison(value, reference):
    v, ref = np.asarray(value, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    error = v - ref
    norms = float(np.linalg.norm(v) * np.linalg.norm(ref))
    cosine = float(np.clip(np.dot(v, ref) / norms, -1, 1)) if norms > 0 else None
    return {"bias_mean": float(error.mean()), "mse": float(np.mean(error ** 2)),
            "l1": float(np.abs(error).sum()), "l2": float(np.linalg.norm(error)),
            "cosine": cosine, "angle_degrees": float(np.degrees(np.arccos(cosine))) if cosine is not None else None,
            "sign_mismatches": int(np.count_nonzero(np.sign(v) != np.sign(ref))),
            "components": int(v.size)}


def cpu_fixture():
    """Tiny algebra/RNG-plan fixture; no model/audio/GPU construction."""
    cfg = {"reference_draws": 16, "evaluation_draws": 8, "no_update_draws": 16,
           "reference_namespace": "reference", "evaluation_namespace": "evaluation",
           "no_update_namespace": "no_update"}
    plan = draw_plan(cfg)
    assert len(plan) == 80
    assert len({x[3] for x in plan}) == 64  # no-update repeats intentionally pair
    weights = FamoWeights(device="cpu", dtype=torch.float64, gamma=.001, lr=.025)
    weights.feedback(torch.arange(6, dtype=torch.float64) / 100, torch.zeros(6, dtype=torch.float64), torch.ones(6, dtype=torch.float64))
    state = weights.state_dict()
    probe = np.arange(1, 7, dtype=np.float64)
    a = task_counterfactual(state, np.linspace(-.03, .04, 6), probe)
    b = task_counterfactual(state, np.linspace(-.03, .04, 6), probe)
    assert a == b and state["updates"] == 1 and a["task_optimizer_step"] == 2
    assert np.isclose(sum(a["a_next_fixed_probe"]), 1.)
    assert vector_comparison(np.zeros(6), np.zeros(6))["angle_degrees"] is None
    # Execute the installed mask function on tiny arrays and observe one fake
    # encoder layer. This checks hooks, not an ASR model or a research forward.
    from types import SimpleNamespace
    class Wav2Vec2Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.config = SimpleNamespace(layerdrop=.1)
    toy = Wav2Vec2Encoder()
    with MaskAudit(toy) as audit:
        seen = []
        for _ in range(2):
            np.random.seed(10)
            with audit.observe() as trace:
                audit.module._compute_mask_indices((2, 10), .4, 2)
                toy.layers[0](torch.zeros(1))
            seen.append(trace)
        checked = mask_comparison(*seen)
        assert checked["actual_mask_observed"] and checked["mask_events_equal"]
        assert checked["layer_execution_equal"] and seen[0]["layer_skipped"][""] == [1]
    assert audit.module._compute_mask_indices is audit.original
    return {"status": "PASS", "plan_draws_theta0": len(plan), "plan_unique_namespaces": 64,
            "task_Adam_clone_deterministic": True, "zero_vector_angle": None,
            "installed_mask_hook_tiny_fixture": "PASS", "new_ASR_models": 0, "GPU_jobs": 0}
