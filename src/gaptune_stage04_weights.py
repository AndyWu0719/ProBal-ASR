"""The frozen Stage04 allocation formulae; no model, sampler or GPU management.

S5 is the zero-minimum-loss FAMO transfer. S6/S7 change the log-potential
combination map and its feedback Jacobian; neither runs a DRO exponent update.
The trainer owns exactly one ASR step before calling ``feedback`` once.
"""

import copy

import numpy as np
import torch


N_TASKS = 6
WEIGHTS_VERSION = "stage04_famo_ctc_shape_v1"
# run-v8 (second-controller experiment, docs/records/2026-11-07-预注册-第二控制器.md):
#   "inverse_loss" (default, the historical rule): a is proportional to m * v, v = 1/D (inverse loss factor);
#   "direct": v is replaced by ones, so a = m = z (S5) -- the model gradient is sum_l sg(z_l) * grad L_l.
# The controller state, the feedback map and delta are unchanged by the rule.
COEFFICIENT_RULES = ("inverse_loss", "direct")


def normalize(x):
    return x / x.sum()


def coefficient_map(xi, v, *, shape_mode, alpha=0.1, coefficient_rule="inverse_loss"):
    """Live map in xi, with v held fixed. Never detach a0 on the shaped path."""
    if coefficient_rule not in COEFFICIENT_RULES:
        raise ValueError(f"Unknown coefficient_rule {coefficient_rule!r}")
    v = v.detach()
    if coefficient_rule == "direct":
        v = torch.ones_like(v)
    z = torch.softmax(xi, dim=-1)
    a0 = normalize(z * v)
    if shape_mode == "none":
        m = z
    elif shape_mode == "ctc_shape":
        if alpha <= 0:
            raise ValueError("ctc_shape alpha must be positive; disable with mode='none'")
        m = normalize(z / (a0 + alpha))
    else:
        raise ValueError(f"Unknown shape_mode {shape_mode!r}")
    a = normalize(m * v)
    return {"z": z, "a0": a0, "m": m, "a": a}


class FamoWeights:
    def __init__(self, method="S5", device="cpu", dtype=torch.float32,
                 *, gamma, lr, alpha=0.1, kappa=0.1, eps=1e-8,
                 coefficient_rule="inverse_loss"):
        if method not in {"S5", "S6", "S7"}:
            raise ValueError(f"Unknown method {method!r}")
        if (not np.isfinite([gamma, alpha, kappa, lr, eps]).all() or
                gamma < 0 or alpha <= 0 or not 0 < kappa <= 1 or lr <= 0 or eps <= 0):
            raise ValueError("Invalid fixed Stage04 weighting hyperparameters")
        if dtype not in {torch.float32, torch.float64}:
            raise ValueError("Weighting requires FP32 or FP64")
        if coefficient_rule not in COEFFICIENT_RULES:
            raise ValueError(f"Unknown coefficient_rule {coefficient_rule!r}")
        if coefficient_rule == "direct" and method != "S5":
            raise ValueError("coefficient_rule 'direct' is defined for S5 only")
        self.coefficient_rule = coefficient_rule
        self.method = method
        self.shape_mode = "none" if method == "S5" else "ctc_shape"
        self.gamma, self.alpha, self.kappa = float(gamma), float(alpha), float(kappa)
        self.lr, self.eps = float(lr), float(eps)
        self.xi = torch.nn.Parameter(torch.zeros(N_TASKS, device=device, dtype=dtype))
        # Adam (not AdamW): PyTorch applies the single coupled decay internally.
        self.optimizer = torch.optim.Adam(
            [self.xi], lr=self.lr, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=self.gamma,
        )
        self.updates = 0

    def _vector(self, value, name, *, nonnegative=False):
        result = torch.as_tensor(value, dtype=self.xi.dtype, device=self.xi.device)
        if result.shape != (N_TASKS,) or not bool(torch.isfinite(result).all()):
            raise ValueError(f"{name} must contain six finite values")
        if nonnegative and bool((result < 0).any()):
            raise ValueError(f"{name} must be nonnegative")
        return result

    def potential(self, L, reference=None):
        """F and its specified dF/dL; equality belongs to the gap branch.

        ``reference`` is always detached. The guarded residual is not claimed
        to be an irreducible risk or a globally valid lower bound.
        """
        L = self._vector(L, "L", nonnegative=True)
        if self.method == "S6":
            if reference is None:
                raise ValueError("S6 requires matching frozen same-batch reference loss")
            reference = self._vector(reference, "reference", nonnegative=True).detach()
            gap = L - reference
            use_gap = gap >= self.kappa * L
            slope = torch.where(use_gap, torch.ones_like(L), torch.full_like(L, self.kappa))
            D = torch.where(use_gap, gap, self.kappa * L) + self.eps
        else:
            if reference is not None:
                raise ValueError(f"{self.method} does not consume reference information")
            gap, use_gap, slope = L, torch.ones_like(L, dtype=torch.bool), torch.ones_like(L)
            D = L + self.eps
        F, v = D.log(), slope / D
        if not bool(torch.isfinite(F).all() and torch.isfinite(v).all() and (D > 0).all()):
            raise ValueError("Nonfinite or nonpositive potential")
        return {"D": D, "F": F, "v": v, "use_gap": use_gap, "gap": gap}

    def coefficients(self, L, reference=None):
        with torch.no_grad():
            potential = self.potential(L, reference)
            mapped = coefficient_map(self.xi, potential["v"],
                                     shape_mode=self.shape_mode, alpha=self.alpha,
                                     coefficient_rule=self.coefficient_rule)
            if not all(bool(torch.isfinite(x).all() and (x > 0).all()) for x in mapped.values()):
                raise ValueError("Allocation underflow/nonfinite coefficient; do not silently repair")
            return {k: v.detach().clone() for k, v in {**potential, **mapped}.items()}

    def feedback(self, F_before, F_after, v_before):
        before = self._vector(F_before, "F_before").detach()
        after = self._vector(F_after, "F_after").detach()
        v = self._vector(v_before, "v_before").detach()
        if bool((v <= 0).any()):
            raise ValueError("v_before must be strictly positive")
        delta = before - after
        xi_before = self.xi.detach().clone()
        # Clear any accidental old model-loss xi gradient; only h reaches Adam.
        self.optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            mapped = coefficient_map(self.xi, v, shape_mode=self.shape_mode, alpha=self.alpha,
                                     coefficient_rule=self.coefficient_rule)
            h, = torch.autograd.grad(mapped["m"], self.xi, grad_outputs=delta)
        if not bool(torch.isfinite(h).all()):
            raise ValueError("Nonfinite xi feedback")
        self.xi.grad = h.detach().clone()
        self.optimizer.step()
        self.updates += 1
        if not bool(torch.isfinite(self.xi).all()):
            raise ValueError("Nonfinite updated xi")
        return {"delta": delta.clone(), "h": h.detach().clone(),
                "xi_before": xi_before, "xi_after": self.xi.detach().clone(),
                "z_after": self.xi.detach().softmax(-1), "updates": self.updates}

    def _configuration(self):
        configuration = {"method": self.method, "shape_mode": self.shape_mode,
                         "gamma": self.gamma, "alpha": self.alpha, "kappa": self.kappa,
                         "lr": self.lr, "eps": self.eps, "n_tasks": N_TASKS}
        if self.coefficient_rule != "inverse_loss":
            # Only a non-default rule is recorded, so historical states/receipts keep their exact configuration.
            configuration["coefficient_rule"] = self.coefficient_rule
        return configuration

    def state_dict(self):
        return {"version": WEIGHTS_VERSION, "configuration": self._configuration(),
                "xi": self.xi.detach().clone(),
                "optimizer": copy.deepcopy(self.optimizer.state_dict()),
                "updates": self.updates}

    def load_state_dict(self, state):
        if state["version"] != WEIGHTS_VERSION or state["configuration"] != self._configuration():
            raise ValueError("Weighting resume configuration/version mismatch")
        xi = self._vector(state["xi"], "saved xi")
        with torch.no_grad():
            self.xi.copy_(xi)
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.updates = int(state["updates"])


class RelativeRemaining:
    """S4: conditional EG on once-frozen valid reference targets, CPU FP64."""
    def __init__(self, A0, Aref, s, eta, rho=0.05, threshold=0.01):
        self.A0, self.Aref = self._vector(A0, "A0"), self._vector(Aref, "Aref")
        self.s, self.eta, self.rho, self.threshold = map(float, (s, eta, rho, threshold))
        if not np.isfinite([self.s, self.eta, self.rho, self.threshold]).all():
            raise ValueError("S4 configuration must be finite")
        if self.s <= 0 or self.eta < 0 or not 0 <= self.rho <= 1:
            raise ValueError("Invalid S4 scale/eta/rho")
        self.d0 = (self.A0 - self.Aref) / self.s
        self.valid = self.d0 > self.threshold
        self.m = int(self.valid.sum())
        self.u = np.full(self.m, 1 / self.m) if self.m else np.empty(0, dtype=np.float64)
        self.q = np.full(N_TASKS, 1 / N_TASKS)
        self.updates = 0
        self.last_r = np.zeros(N_TASKS)

    @staticmethod
    def _vector(x, name):
        x = np.asarray(x, dtype=np.float64).copy()
        if x.shape != (N_TASKS,) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"{name} requires six finite nonnegative values")
        return x

    def update(self, A):
        A = self._vector(A, "A")
        self.last_r = np.zeros(N_TASKS)
        if self.m >= 2:
            r = np.clip((A[self.valid] - self.Aref[self.valid]) /
                        (self.A0[self.valid] - self.Aref[self.valid]), 0, 1)
            logits = np.log(self.u) + self.eta * r
            conditional = np.exp(logits - logits.max())
            conditional /= conditional.sum()
            self.u = (1 - self.rho) * conditional + self.rho / self.m
            self.q[self.valid] = (self.m / N_TASKS) * self.u
            self.last_r[self.valid] = r
        self.updates += 1
        return self.q.copy()

    def state_dict(self):
        return {"version": "stage04_relative_remaining_v1", "A0": self.A0.copy(),
                "Aref": self.Aref.copy(), "s": self.s, "eta": self.eta,
                "rho": self.rho, "threshold": self.threshold, "valid": self.valid.copy(),
                "u": self.u.copy(), "q": self.q.copy(), "last_r": self.last_r.copy(),
                "updates": self.updates}

    def load_state_dict(self, state):
        if state["version"] != "stage04_relative_remaining_v1":
            raise ValueError("S4 state version mismatch")
        for key in ("A0", "Aref", "s", "eta", "rho", "threshold", "valid"):
            if not np.array_equal(state[key], getattr(self, key)):
                raise ValueError(f"S4 immutable configuration mismatch: {key}")
        self.u = np.asarray(state["u"], dtype=np.float64).copy()
        self.q = self._vector(state["q"], "saved q")
        self.last_r = self._vector(state["last_r"], "saved r")
        if self.u.shape != (self.m,) or not np.isfinite(self.u).all() or (self.u <= 0).any():
            raise ValueError("Invalid S4 conditional state")
        if not np.allclose(self.q.sum(), 1, rtol=0, atol=1e-12):
            raise ValueError("Invalid S4 q normalization")
        if self.m and not np.allclose(self.u.sum(), 1, rtol=0, atol=1e-12):
            raise ValueError("Invalid S4 conditional normalization")
        if not np.array_equal(self.q[~self.valid], np.full((~self.valid).sum(), 1 / N_TASKS)):
            raise ValueError("Invalid S4 inactive-group mass")
        if self.m >= 2 and not np.allclose(self.q[self.valid], self.m / N_TASKS * self.u,
                                          rtol=0, atol=1e-12):
            raise ValueError("Inconsistent S4 q/conditional state")
        if self.m <= 1 and not np.array_equal(self.q, np.full(N_TASKS, 1 / N_TASKS)):
            raise ValueError("Degenerate S4 must stay uniform")
        self.updates = int(state["updates"])
