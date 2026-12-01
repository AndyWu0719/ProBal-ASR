"""CPU scalar/Gram operations for the explicitly specified Stage10 MAFA port.

No ASR model, gradient bank, data sampling, or optimizer step is owned here.
The MGB QP follows the paper's half-space objective, not its clipped inverse
shortcut or the author's one-averaged-constraint toy implementation.
"""

from __future__ import annotations

import itertools
import copy
from typing import Any

import numpy as np
import torch


MAFA_PORT_VERSION = "stage10_mafa_ctc_qp_port_v1"


def _vector(value: Any, name: str, n: int | None = None,
            *, strictly_positive: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or (n is not None and array.shape != (n,)):
        raise ValueError(f"{name} must be a vector of length {n}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} is nonfinite")
    if strictly_positive and (array <= 0).any():
        raise ValueError(f"{name} must be strictly positive")
    return array.copy()


def dgn_objective(weights: Any, gradient_l1_norms: Any, losses: Any,
                  initial_losses: Any, *, alpha: float) -> dict[str, Any]:
    """Paper Eqs. (2)-(4), with target treated as a fixed gradient label.

    Losses are unweighted group CTC losses. Norms refer to each group's full
    shared-parameter gradient before weighting/clipping. ``alpha`` has no
    hidden default. This function does not impose a positivity or normalization
    update policy: the controller must explicitly declare that policy.
    """
    weights = _vector(weights, "weights", strictly_positive=True)
    n = len(weights)
    norms = _vector(gradient_l1_norms, "gradient_l1_norms", n)
    losses = _vector(losses, "losses", n, strictly_positive=True)
    initial = _vector(initial_losses, "initial_losses", n, strictly_positive=True)
    if n < 2 or (norms < 0).any() or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid DGN dimensions, norms, or alpha")
    ratios = losses / initial
    speed_factors = ratios / ratios.sum()
    magnitudes = weights * norms
    mean_magnitude = magnitudes.mean()
    targets = mean_magnitude * speed_factors ** alpha
    residuals = magnitudes - targets
    objective = float(np.dot(residuals, residuals))
    # Targets are detached, as labels; no derivative through their construction.
    weight_gradient = 2.0 * norms * residuals
    if not np.isfinite(objective) or not np.isfinite(weight_gradient).all():
        raise FloatingPointError("Nonfinite DGN scalar objective or gradient")
    return dict(objective=objective, weight_gradient=weight_gradient,
                loss_ratios=ratios, speed_factors=speed_factors,
                weighted_gradient_l1=magnitudes, target_gradient_l1=targets,
                target_detached=True, loss_ratio_normalization="sum")


class MafaDgnController:
    """Frozen, resumable CPU FP64 DGN allocation state for MAFA-CTC-QP-port v1.

    The first call records the six formal before-update losses as L(0). No
    sampler/RNG or extra model forward is used here. Call exactly once after
    collecting all raw task gradients and before the corresponding model step;
    pass the returned weights to ``solve_mgb_qp`` for that same update.

    Adam and clamp-then-sum normalization are explicit port completions, not
    claims about a recovered author ASR training configuration.
    """

    def __init__(self, *, alpha: float, lr: float, n_tasks: int = 6,
                 minimum_pre_normalization_weight: float = 1e-8):
        if n_tasks != 6:
            raise ValueError("The frozen Stage10 port requires six tasks")
        if not np.isfinite([alpha, lr, minimum_pre_normalization_weight]).all():
            raise ValueError("Nonfinite DGN controller configuration")
        if alpha < 0 or lr <= 0 or minimum_pre_normalization_weight <= 0:
            raise ValueError("Invalid DGN controller configuration")
        self.n_tasks, self.alpha, self.lr = n_tasks, float(alpha), float(lr)
        self.minimum_pre_normalization_weight = float(minimum_pre_normalization_weight)
        self.weights = torch.nn.Parameter(torch.ones(n_tasks, dtype=torch.float64, device="cpu"))
        self.optimizer = torch.optim.Adam([self.weights], lr=self.lr,
                                          betas=(0.9, 0.999), eps=1e-8,
                                          weight_decay=0.0)
        self.initial_losses = None
        self.updates = 0

    def configuration(self) -> dict[str, Any]:
        return dict(n_tasks=self.n_tasks, alpha=self.alpha, lr=self.lr,
                    adam_betas=[0.9, 0.999], adam_epsilon=1e-8, weight_decay=0.0,
                    norm="full_shared_gradient_l1", objective="squared_residual_sum",
                    target_detached=True, loss_ratio_normalization="sum",
                    initial_losses="first_formal_six_group_before_losses",
                    minimum_pre_normalization_weight=self.minimum_pre_normalization_weight,
                    weight_postprocess="clamp_min_then_normalize_sum_n_tasks",
                    target_weight_sum=float(self.n_tasks), dtype="float64", device="cpu")

    def step(self, losses: Any, gradient_l1_norms: Any) -> dict[str, Any]:
        """Update task weights before a model update; no FAMO after-loss feedback."""
        losses = _vector(losses, "losses", self.n_tasks, strictly_positive=True)
        norms = _vector(gradient_l1_norms, "gradient_l1_norms", self.n_tasks)
        if self.initial_losses is None:
            self.initial_losses = losses.copy()
        before = self.weights.detach().numpy().copy()
        result = dgn_objective(before, norms, losses, self.initial_losses, alpha=self.alpha)
        self.optimizer.zero_grad(set_to_none=True)
        self.weights.grad = torch.from_numpy(result["weight_gradient"].copy())
        self.optimizer.step()
        unconstrained = self.weights.detach().numpy().copy()
        if not np.isfinite(unconstrained).all():
            raise FloatingPointError("Nonfinite DGN Adam weights")
        with torch.no_grad():
            # Preserve the Parameter identity and Adam moment history.
            self.weights.clamp_(min=self.minimum_pre_normalization_weight)
            pre_normalization_sum = float(self.weights.sum())
            self.weights.mul_(self.n_tasks / pre_normalization_sum)
        after = _vector(self.weights.detach().numpy(), "updated weights", self.n_tasks,
                        strictly_positive=True)
        self.updates += 1
        return {**result, "weights_before": before, "weights_unconstrained": unconstrained,
                "weights_after": after, "initial_losses": self.initial_losses.copy(),
                "clamped_task_count": int((unconstrained < self.minimum_pre_normalization_weight).sum()),
                "pre_normalization_sum": pre_normalization_sum,
                "normalization_factor": self.n_tasks / pre_normalization_sum,
                "updates": self.updates, "version": MAFA_PORT_VERSION}

    def state_dict(self) -> dict[str, Any]:
        return dict(version=MAFA_PORT_VERSION, configuration=self.configuration(),
                    weights=self.weights.detach().clone(),
                    initial_losses=None if self.initial_losses is None else self.initial_losses.copy(),
                    optimizer=copy.deepcopy(self.optimizer.state_dict()), updates=self.updates)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["version"] != MAFA_PORT_VERSION or state["configuration"] != self.configuration():
            raise ValueError("DGN resume version/configuration mismatch")
        weights = _vector(state["weights"], "saved weights", self.n_tasks, strictly_positive=True)
        if not np.isclose(weights.sum(), self.n_tasks, rtol=0, atol=1e-10):
            raise ValueError("Saved DGN weight sum differs from frozen normalization")
        updates = int(state["updates"])
        if updates < 0 or updates != state["updates"]:
            raise ValueError("Invalid DGN update counter")
        initial = state["initial_losses"]
        if (initial is None) != (updates == 0):
            raise ValueError("DGN initial-loss/update state mismatch")
        if initial is not None:
            initial = _vector(initial, "saved initial_losses", self.n_tasks, strictly_positive=True)
        with torch.no_grad():
            self.weights.copy_(torch.from_numpy(weights))
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        for group in self.optimizer.param_groups:
            if (group["lr"] != self.lr or group["betas"] != (0.9, 0.999) or
                    group["eps"] != 1e-8 or group["weight_decay"] != 0.0):
                raise ValueError("Saved DGN Adam hyperparameters mismatch")
        adam_state = self.optimizer.state.get(self.weights, {})
        if updates > 0:
            if not {"step", "exp_avg", "exp_avg_sq"}.issubset(adam_state):
                raise ValueError("DGN Adam moments/step are missing")
            if int(adam_state["step"].item()) != updates:
                raise ValueError("DGN Adam step differs from controller update count")
            for key in ("exp_avg", "exp_avg_sq"):
                value = adam_state[key]
                if value.shape != self.weights.shape or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid DGN Adam {key}")
        elif adam_state:
            raise ValueError("Unstarted DGN controller unexpectedly contains Adam state")
        self.initial_losses, self.updates = initial, updates


def solve_mgb_qp(gram: Any, anchor: int, dgn_weights: Any, *,
                 rtol: float = 1e-9, atol: float = 1e-11) -> dict[str, Any]:
    """Project w[k]*g[k] onto the other (at most five) task half-spaces.

    ``gram[i,j] = dot(g[i], g[j])`` uses unweighted raw gradients. Returned
    ``coefficients`` combine those same gradients; do not normalize their sum.
    Solve min_d .5||d-w[k]g[k]||^2 s.t. (w[j]g[j])^T d >= 0 for j != k.
    For six tasks the dual has five nonnegative variables. Exhausting its 32
    supports solves the KKT system without ridge regularization, gradient
    averaging, or changing the declared objective. Singular supports use a
    least-squares solve and must still satisfy every KKT condition.
    """
    weights = _vector(dgn_weights, "dgn_weights", strictly_positive=True)
    n = len(weights)
    if not 2 <= n <= 6 or not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < n:
        raise ValueError("MGB requires 2..6 tasks and a valid integer anchor")
    matrix = np.asarray(gram, dtype=np.float64)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("Gram must be a finite square task matrix")
    if not np.isfinite([rtol, atol]).all() or rtol < 0 or atol <= 0:
        raise ValueError("Invalid QP numerical tolerances")
    scale = max(float(np.max(np.abs(matrix))), np.finfo(np.float64).tiny)
    # Tolerances apply after common Gram scaling, making numerical acceptance
    # invariant to a common positive scale of all task gradients.
    tolerance = (atol + rtol) * scale
    if np.max(np.abs(matrix - matrix.T)) > tolerance:
        raise ValueError("Gram matrix is not symmetric within tolerance")
    matrix = (matrix + matrix.T) * 0.5
    eigmin = float(np.linalg.eigvalsh(matrix)[0])
    if eigmin < -tolerance:
        raise ValueError("Gram matrix is not positive semidefinite within tolerance")

    weighted_gram = weights[:, None] * matrix * weights[None, :]
    others = np.asarray([j for j in range(n) if j != anchor], dtype=np.int64)
    q = weighted_gram[np.ix_(others, others)]
    b = weighted_gram[others, anchor]
    # Common positive scaling changes neither the dual minimizer nor direction.
    qscale = max(float(np.max(np.abs(weighted_gram))), np.finfo(np.float64).tiny)
    qs, bs = q / qscale, b / qscale
    normalized_tol = rtol + atol
    candidates = []
    for count in range(n):
        for support in itertools.combinations(range(n - 1), count):
            multipliers = np.zeros(n - 1, dtype=np.float64)
            if support:
                active = np.asarray(support, dtype=np.int64)
                solution, _, _, _ = np.linalg.lstsq(
                    qs[np.ix_(active, active)], -bs[active], rcond=None)
                if (solution < -normalized_tol).any():
                    continue
                multipliers[active] = np.maximum(solution, 0.0)
            slacks = qs @ multipliers + bs
            if slacks.min(initial=0.0) < -normalized_tol:
                continue
            complementarity = multipliers * slacks
            if np.max(np.abs(complementarity), initial=0.0) > normalized_tol * max(1., float(multipliers.max(initial=0.))):
                continue
            dual_objective = 0.5 * multipliers @ qs @ multipliers + bs @ multipliers
            candidates.append((float(dual_objective), multipliers, slacks, support))
    if not candidates:
        raise FloatingPointError("No MGB support satisfies KKT; do not silently clip or use ERM")
    _, multipliers, normalized_slacks, support = min(candidates, key=lambda item: item[0])
    coefficients = np.zeros(n, dtype=np.float64)
    coefficients[anchor] = weights[anchor]
    coefficients[others] = weights[others] * multipliers
    weighted_constraint_dots = normalized_slacks * qscale
    stationarity_change_sq = float(multipliers @ q @ multipliers)
    return dict(coefficients=coefficients, anchor=int(anchor), others=others,
                dual_multipliers=multipliers, active_support=list(support),
                constraint_dots=weighted_constraint_dots,
                complementarity=multipliers * weighted_constraint_dots,
                projection_objective=0.5 * stationarity_change_sq,
                direction_norm_sq=float(coefficients @ matrix @ coefficients),
                gram_min_eigenvalue=eigmin, gram_scale=scale,
                normalized_primal_residual=max(0., -float(normalized_slacks.min(initial=0.))),
                normalized_complementarity_residual=float(np.max(np.abs(multipliers * normalized_slacks), initial=0.)),
                solver="exhaustive_dual_support_kkt", constraint_count=n - 1,
                coefficients_normalized=False)
