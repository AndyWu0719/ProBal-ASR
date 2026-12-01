"""Stage10B exact-state and feedback-geometry additions to verified diagnostics.

The Stage10 mask audit, draw plan and copied task-Adam implementation are reused
unchanged from this worktree's pinned source. No model construction occurs here.
"""
from pathlib import Path

import numpy as np
import torch

from probel_stage10_diagnostics import (MaskAudit, draw_plan, log_losses,
    mask_comparison, task_counterfactual as _task_counterfactual,
    vector_comparison as _vector_comparison)
from gaptune_stage06c_protocol import lr_at

VERSION = "stage10b_mms_feedback_transfer_v1"
STEPS = (1200, 2800, 3700)


def exact_panel(design, seed, step, worktree):
    """Reject missing/remapped/repeated panels, rather than substitute an old state."""
    assert design["version"] == VERSION
    expected = {(s, t) for s in (0, 1) for t in STEPS}
    actual = [(p["seed"], p["actual_step"]) for p in design["panels"]]
    assert len(actual) == 6 and set(actual) == expected
    assert all(p["requested_step"] == p["actual_step"] for p in design["panels"])
    assert (seed, step) in expected
    panel, = [p for p in design["panels"] if (p["seed"], p["actual_step"]) == (seed, step)]
    run_id = f"mms_set1_probel_pc_seed{seed}"
    assert panel["run_id"] == run_id
    worktree = Path(worktree).resolve()
    expected_checkpoint = worktree / "outputs/runs" / run_id / "checkpoints" / f"full_step_{step:06d}.pth"
    expected_config = worktree / "configs/runs" / f"{run_id}.json"
    assert Path(panel["checkpoint"]).resolve() == expected_checkpoint
    assert Path(panel["config"]).resolve() == expected_config
    assert Path(panel["receipt"]).resolve() == expected_checkpoint.with_suffix(".receipt.json")
    return dict(panel)


def validate_full_state(state, cfg, panel, receipt, checkpoint_bytes, path_resolver=None):
    """Check the actual CPU-loaded state, not only its filename/save declaration."""
    step = int(panel["actual_step"])
    required = {"version", "model", "optimizer", "allocation", "sampler", "rng",
                "feedback_rng", "config", "data_sha256", "scheduler", "step", "next_step"}
    assert required <= state.keys(), sorted(required - state.keys())
    assert state["version"] == VERSION
    assert state["step"] == step and state["next_step"] == step + 1
    assert state["config"] == cfg and cfg["seed"] == panel["seed"]
    assert cfg["run_id"] == panel["run_id"] and cfg["method"] == "S5"
    assert state["data_sha256"] == cfg["data_sha256"]
    assert receipt["step"] == step and receipt["bytes"] == checkpoint_bytes
    resolve = path_resolver or (lambda p: Path(p).resolve())
    assert resolve(receipt["checkpoint"]) == resolve(panel["checkpoint"])
    if "next_step" in receipt:
        assert receipt["next_step"] == step + 1
    model_states = state["optimizer"]["state"]
    assert model_states and all({"step", "exp_avg", "exp_avg_sq"} <= v.keys() for v in model_states.values())
    model_steps = sorted({int(v["step"]) for v in model_states.values()})
    assert model_steps and min(model_steps)>0 and max(model_steps)<=step
    allocation = state["allocation"]
    assert allocation["updates"] == step and allocation["configuration"]["method"] == "S5"
    assert allocation["xi"].shape == (6,) and bool(torch.isfinite(allocation["xi"]).all())
    for ak, ck in [("gamma", "gamma"), ("lr", "xi_lr"), ("eps", "eps")]:
        assert allocation["configuration"][ak] == cfg[ck]
    task_states = allocation["optimizer"]["state"]
    assert len(task_states) == 1
    task_steps = sorted({int(v["step"]) for v in task_states.values()})
    assert task_steps == [step]
    assert state["sampler"]["steps"] == step
    assert {"rng", "order", "position", "steps", "groups", "pack_identity"} <= state["sampler"].keys()
    assert {"python", "numpy", "torch", "cuda"} <= state["rng"].keys()
    assert {"python", "numpy", "torch", "cuda", "custom"} <= state["feedback_rng"].keys()
    assert state["scheduler"]["applied_lr"] == lr_at(step)
    assert state["scheduler"]["next_lr"] == lr_at(step + 1)
    return {"actual_step": step, "requested_step": panel["requested_step"],
            "next_step": step + 1, "source_version": state["version"],
            "model_Adam_states": len(model_states), "model_Adam_steps": model_steps,
            "task_Adam_steps": task_steps, "sampler_step": state["sampler"]["steps"],
            "full_RNG_saved": True, "configuration_exact": True,
            "fallback_or_remapping": False, "status": "PASS_ACTUAL_CPU_STATE_INSPECTION"}


def feedback_geometry(delta, allocation_state):
    """Common mode is dot(z,delta), matching the frozen task-feedback formula."""
    d = np.asarray(delta, dtype=np.float64)
    xi = allocation_state["xi"].detach().cpu().numpy().astype(np.float64)
    assert d.shape == xi.shape == (6,) and np.isfinite(d).all()
    z = np.exp(xi - xi.max()); z /= z.sum()
    arithmetic_common = float(d.mean())
    weighted_common = float(z @ d)
    common = weighted_common
    centered = d - common
    return {"common_mode": common, "centered_delta": centered.tolist(),
            "softmax_weighted_common_mode": weighted_common,
            "softmax_centered_delta": (d - weighted_common).tolist(),
            "pre_feedback_z": z.tolist(),
            "h_softmax_formula": (z * (d - weighted_common)).tolist(),
            "centered_delta_l2": float(np.linalg.norm(centered)),
            "delta_l2": float(np.linalg.norm(d)),
            "arithmetic_common_mode": arithmetic_common,
            "common_mode_definition": "dot(z,delta) at the frozen pre-feedback xi"}


def task_counterfactual(allocation_state, delta, probe_loss):
    result = _task_counterfactual(allocation_state, delta, probe_loss)
    result.update(feedback_geometry(result["delta"], allocation_state))
    np.testing.assert_allclose(result["h"], result["h_softmax_formula"], rtol=1e-4, atol=1e-6)
    return result


def vector_comparison(value, reference):
    result = _vector_comparison(value, reference)
    result["rmse"] = float(np.sqrt(result["mse"]))
    return result


def reference_mc_summary(reference_draws, allocation_state):
    draws = np.asarray(reference_draws, dtype=np.float64)
    assert draws.shape == (16, 6) and np.isfinite(draws).all()
    h = np.asarray([feedback_geometry(d, allocation_state)["h_softmax_formula"] for d in draws])
    z = np.asarray(feedback_geometry(draws[0], allocation_state)["pre_feedback_z"])
    common = draws @ z
    centered = draws - common[:, None]
    return {"monte_carlo_SE": (draws.std(axis=0, ddof=1) / 4).tolist(),
            "h_reference_draws": h.tolist(), "h_monte_carlo_SE": (h.std(axis=0, ddof=1) / 4).tolist(),
            "centered_delta_monte_carlo_SE": (centered.std(axis=0, ddof=1) / 4).tolist(),
            "common_mode_draws": common.tolist(),
            "common_mode_monte_carlo_SE": float(common.std(ddof=1) / 4),
            "h_MCSE_implementation": "FP64 softmax Jacobian at the frozen pre-feedback xi; linear transform of the same16 reference draws"}


def error_relative_to_mcse(value, reference, mcse):
    error = np.asarray(value, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    se = np.asarray(mcse, dtype=np.float64)
    assert error.shape == se.shape == (6,)
    rms_se = float(np.sqrt(np.mean(se ** 2)))
    return {"error": error.tolist(), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "reference_MCSE": se.tolist(),
            "error_over_reference_MCSE": [float(e / s) if s > 0 else None for e, s in zip(error, se)],
            "rmse_over_reference_rms_MCSE": float(np.sqrt(np.mean(error ** 2)) / rms_se) if rms_se > 0 else None,
            "zero_MCSE_policy": "undefined ratios remain null; no epsilon denominator",
            "scope": "descriptive finite-reference error scale; not an effect significance test"}


def parameter_displacement(before, after, parameter_names, chunk_elements=262144):
    """Exact saved FP32 parameter displacement with bounded FP64 CPU reduction."""
    assert chunk_elements > 0 and len(parameter_names) == len(set(parameter_names))
    squared = norm0 = maximum = 0.; elements = 0
    for name in parameter_names:
        x, y = before[name], after[name]
        assert x.device.type == y.device.type == "cpu"
        assert x.shape == y.shape and x.dtype == y.dtype
        x, y = x.reshape(-1), y.reshape(-1)
        elements += x.numel()
        for start in range(0, x.numel(), chunk_elements):
            a = x[start:start + chunk_elements].double()
            diff = y[start:start + chunk_elements].double() - a
            assert bool(torch.isfinite(diff).all())
            squared += float(torch.dot(diff, diff)); norm0 += float(torch.dot(a, a))
            maximum = max(maximum, float(diff.abs().max()))
    l2 = float(np.sqrt(squared))
    return {"parameter_displacement_l2": l2, "parameter_displacement_squared_l2": squared,
            "parameter_before_l2": float(np.sqrt(norm0)),
            "relative_parameter_displacement_l2": l2 / np.sqrt(norm0) if norm0 > 0 else None,
            "parameter_displacement_max_abs": maximum, "parameter_elements": elements,
            "parameter_tensors": len(parameter_names), "reduction_dtype": "CPU float64",
            "chunk_elements": chunk_elements, "buffers_excluded": True,
            "not_inferred_from_gradient_or_learning_rate": True}


def cpu_fixture():
    """New exact-state/geometry tests only; synthetic tensors are not ASR evidence."""
    import copy
    import json
    from gaptune_stage04_weights import FamoWeights
    from probel_stage10_feedback import stable_seed, state_digest

    worktree = Path(__file__).resolve().parents[1]
    design = json.loads((worktree / "configs/stage10b_diagnostic_design.json").read_text())
    checks = []
    panels = [exact_panel(design, s, t, worktree) for s in (0, 1) for t in STEPS]
    assert len({p["checkpoint"] for p in panels}) == 6
    bad = copy.deepcopy(design); bad["panels"][1]["actual_step"] = 1200
    try:
        exact_panel(bad, 0, 2800, worktree)
    except AssertionError:
        pass
    else:
        raise AssertionError("Fallback panel was accepted")
    checks.append("six_exact_states_and_reject_1200_fallback")
    plan = draw_plan(design["diagnostics"])
    assert len(plan) == 80 and len({x[3] for x in plan}) == 64
    seeds = {stable_seed(p["seed"], p["actual_step"] + 1, "fixture_group", ns)
             for p in panels for ns in {x[3] for x in plan}}
    assert len(seeds) == 6 * 64
    checks.append("R16_K8_null16_disjoint_across_six_states")
    weights = FamoWeights("S5", device="cpu", dtype=torch.float64, gamma=.001, lr=.025)
    with torch.no_grad():
        weights.xi.copy_(torch.linspace(-.2, .3, 6, dtype=torch.float64))
    weights.feedback(torch.arange(6, dtype=torch.float64) / 100,
                     torch.zeros(6, dtype=torch.float64), torch.ones(6, dtype=torch.float64))
    allocation = weights.state_dict(); identity = state_digest(allocation)
    delta = np.linspace(-.03, .07, 6)
    a = task_counterfactual(allocation, delta, np.arange(1, 7))
    b = task_counterfactual(allocation, delta, np.arange(1, 7))
    shifted = task_counterfactual(allocation, delta + .5, np.arange(1, 7))
    assert a == b and state_digest(allocation) == identity
    np.testing.assert_allclose(a["h"], shifted["h"], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(a["a_next_fixed_probe"], shifted["a_next_fixed_probe"], rtol=1e-7, atol=1e-9)
    assert abs(np.asarray(a["pre_feedback_z"]) @ a["centered_delta"]) < 1e-12
    assert abs(sum(a["a_next_fixed_probe"]) - 1) < 1e-12
    checks.append("common_mode_cancels_in_h_copied_Adam_and_fixed_probe_a")
    d = np.sin(np.arange(96).reshape(16, 6)) * .03
    mc = reference_mc_summary(d, allocation)
    z = np.asarray(a["pre_feedback_z"]); jac = np.diag(z) - np.outer(z, z)
    np.testing.assert_allclose(mc["h_reference_draws"], d @ jac, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(mc["h_monte_carlo_SE"], (d @ jac).std(0, ddof=1) / 4, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(mc["monte_carlo_SE"], d.std(0, ddof=1) / 4, rtol=1e-7, atol=1e-9)
    checks.append("paired_delta_and_h_MCSE_use16_draws")
    err = error_relative_to_mcse(np.ones(6), np.zeros(6), np.zeros(6))
    assert err["rmse"] == 1 and err["error_over_reference_MCSE"] == [None] * 6
    assert err["rmse_over_reference_rms_MCSE"] is None
    assert vector_comparison(np.zeros(6), np.zeros(6))["rmse"] == 0
    checks.append("RMSE_and_zero_MCSE_keep_undefined_ratios_null")
    before = {"p": torch.zeros(4), "buffer": torch.tensor(0)}
    after = {"p": torch.tensor([3., 4., 0., 0.]), "buffer": torch.tensor(999)}
    disp = parameter_displacement(before, after, ["p"], chunk_elements=2)
    assert disp["parameter_displacement_l2"] == 5 and disp["parameter_elements"] == 4
    assert disp["relative_parameter_displacement_l2"] is None
    checks.append("actual_parameter_L2_chunked_and_buffers_excluded")
    panel = panels[0]; step = panel["actual_step"]
    cfg = {"seed": 0, "run_id": panel["run_id"], "method": "S5", "gamma": .001,
           "xi_lr": .025, "eps": 1e-8, "data_sha256": {"D_fit": "synthetic_fixture"}}
    state = {"version": VERSION, "step": step, "next_step": step + 1, "model": before,
             "optimizer": {"state": {0: {"step": torch.tensor(step), "exp_avg": torch.zeros(4), "exp_avg_sq": torch.zeros(4)}}},
             "allocation": copy.deepcopy(allocation), "config": cfg, "data_sha256": cfg["data_sha256"],
             "sampler": {"steps": step, "rng": None, "order": None, "position": None, "groups": None, "pack_identity": None},
             "rng": {k: None for k in ("python", "numpy", "torch", "cuda")},
             "feedback_rng": {k: None for k in ("python", "numpy", "torch", "cuda", "custom")},
             "scheduler": {"applied_lr": lr_at(step), "next_lr": lr_at(step + 1)}}
    state["allocation"]["updates"] = step
    for v in state["allocation"]["optimizer"]["state"].values():
        v["step"] = torch.tensor(step)
    receipt = {"checkpoint": panel["checkpoint"], "step": step, "next_step": step + 1, "bytes": 100}
    assert validate_full_state(state, cfg, panel, receipt, 100)["actual_step"] == step
    state["optimizer"]["state"][0]["step"] = torch.tensor(step-1)
    assert validate_full_state(state, cfg, panel, receipt, 100)["model_Adam_steps"] == [step-1]
    for key, badvalue in [("step", 800), ("next_step", 2801), ("feedback_rng", {})]:
        broken = copy.deepcopy(state); broken[key] = badvalue
        try:
            validate_full_state(broken, cfg, panel, receipt, 100)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Malformed full-state field accepted: {key}")
    checks.append("actual_state_step_Adam_sampler_RNG_required")
    return {"status": "PASS", "checks": checks, "tolerance": {"rtol": 1e-7, "atol": 1e-9},
            "synthetic_fixture_only": True, "model_constructions": 0, "ASR_forwards": 0,
            "GPU_jobs": 0, "old_math_test_suite_reexecuted": False}
