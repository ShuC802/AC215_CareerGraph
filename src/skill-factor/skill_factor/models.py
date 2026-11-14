"""Factor models (Point-Estimate MAP and Gaussian Variational EM) and baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .data import OBSERVED_ABSENT, OBSERVED_PRESENT, UNKNOWN_ENTRY

PROB_EPS = 1e-7

# Precompute 15-node Gauss-Hermite quadrature nodes/weights for standard normal N(0, 1):
# E_{u ~ N(0,1)}[g(u)] = sum_q GH_WEIGHTS[q] * g(GH_NODES[q])
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(15)
GH_STD_NODES = np.sqrt(2.0) * _GH_X  # shape (15,)
GH_STD_WEIGHTS = _GH_W / np.sqrt(np.pi)  # sums to 1.0


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p, PROB_EPS, 1.0 - PROB_EPS)


def jj_lambda(xi: np.ndarray) -> np.ndarray:
    """Jaakkola-Jordan curvature function lambda(xi) = tanh(xi/2) / (4*xi)."""
    abs_xi = np.abs(np.asarray(xi, dtype=np.float64))
    out = np.empty_like(abs_xi, dtype=np.float64)
    small = abs_xi < 1e-4
    if np.any(small):
        x2 = abs_xi[small] ** 2
        out[small] = 0.125 - x2 / 96.0 + (x2 * x2) / 960.0
    if np.any(~small):
        xs = abs_xi[~small]
        out[~small] = np.tanh(0.5 * xs) / (4.0 * xs)
    return out


def _ensure_2d_observed(observed: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(observed, dtype=np.int8)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D observed array, got shape {arr.shape}")


def _init_global_params(
    X: np.ndarray,
    obs_mask: np.ndarray,
    n_factors: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Identical deterministic initialization of (W, b) shared by MAP and Variational EM."""
    pos = np.sum((X == OBSERVED_PRESENT) & obs_mask, axis=0).astype(np.float64)
    tot = np.maximum(1.0, np.sum(obs_mask, axis=0).astype(np.float64))
    p0 = np.clip((pos + 0.5) / (tot + 1.0), 1e-3, 1.0 - 1e-3)
    b0 = logit(p0).astype(np.float64)
    rng = np.random.default_rng(seed)
    W0 = rng.normal(loc=0.0, scale=0.1, size=(X.shape[1], n_factors)).astype(np.float64)
    return W0, b0


@dataclass
class FrequencyBaseline:
    """Smoothed marginal skill prevalence baseline."""

    alpha: float = 1.0
    prevalence_: np.ndarray | None = None
    history_: list[dict[str, float]] = field(default_factory=list)

    @property
    def method_name(self) -> str:
        return "frequency"

    def fit(self, X: np.ndarray, obs_mask: np.ndarray | None = None) -> FrequencyBaseline:
        X_arr = np.asarray(X, dtype=np.int8)
        mask = (X_arr != UNKNOWN_ENTRY) if obs_mask is None else np.asarray(obs_mask, dtype=bool)
        pos = np.sum((X_arr == OBSERVED_PRESENT) & mask, axis=0).astype(np.float64)
        tot = np.maximum(1.0, np.sum(mask, axis=0).astype(np.float64))
        self.prevalence_ = _clip_prob((pos + self.alpha) / (tot + 2.0 * self.alpha))
        self.history_ = [{"step": 1, "n_skills": float(X_arr.shape[1])}]
        return self

    def predict_proba(self, observed: np.ndarray) -> np.ndarray:
        if self.prevalence_ is None:
            raise RuntimeError("FrequencyBaseline is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        probs = np.broadcast_to(self.prevalence_[None, :], obs_2d.shape).copy()
        return probs[0] if squeeze else probs

    def to_dict(self) -> dict[str, Any]:
        if self.prevalence_ is None:
            raise RuntimeError("Model not fitted")
        return {
            "method": self.method_name,
            "hyperparameters": {"alpha": float(self.alpha)},
            "parameters": {"prevalence": self.prevalence_.tolist()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrequencyBaseline:
        hp = data["hyperparameters"]
        obj = cls(alpha=float(hp["alpha"]))
        obj.prevalence_ = np.asarray(data["parameters"]["prevalence"], dtype=np.float64)
        return obj


@dataclass
class CooccurrenceBaseline:
    """Smoothed pairwise co-occurrence baseline supporting observed-present and observed-absent."""

    tau: float = 5.0
    neg_weight: float = 0.25
    alpha: float = 1.0
    prevalence_: np.ndarray | None = None
    base_logit_: np.ndarray | None = None
    delta_pos_: np.ndarray | None = None  # shape (D, D): k -> j log-odds lift when x_k = 1
    delta_neg_: np.ndarray | None = None  # shape (D, D): k -> j log-odds lift when x_k = 0
    history_: list[dict[str, float]] = field(default_factory=list)

    @property
    def method_name(self) -> str:
        return "cooccurrence"

    def fit(self, X: np.ndarray, obs_mask: np.ndarray | None = None) -> CooccurrenceBaseline:
        X_arr = np.asarray(X, dtype=np.int8)
        mask = (X_arr != UNKNOWN_ENTRY) if obs_mask is None else np.asarray(obs_mask, dtype=bool)
        pos_mat = ((X_arr == OBSERVED_PRESENT) & mask).astype(np.float64)
        neg_mat = ((X_arr == OBSERVED_ABSENT) & mask).astype(np.float64)
        obs_f = mask.astype(np.float64)

        pos_counts = np.sum(pos_mat, axis=0)
        tot_counts = np.maximum(1.0, np.sum(obs_f, axis=0))
        prev = _clip_prob((pos_counts + self.alpha) / (tot_counts + 2.0 * self.alpha))
        base_logit = logit(prev)

        # Pairwise counts: row k (condition), col j (target)
        # Denominator when k=1 and j is also observed:
        denom_pos = pos_mat.T @ obs_f  # (D, D)
        joint_pos = pos_mat.T @ pos_mat  # (D, D): k=1 and j=1
        cond_pos = _clip_prob((joint_pos + self.tau * prev[None, :]) / (denom_pos + self.tau))

        denom_neg = neg_mat.T @ obs_f  # (D, D)
        joint_neg = neg_mat.T @ pos_mat  # (D, D): k=0 and j=1
        cond_neg = _clip_prob((joint_neg + self.tau * prev[None, :]) / (denom_neg + self.tau))

        delta_pos = logit(cond_pos) - base_logit[None, :]
        delta_neg = logit(cond_neg) - base_logit[None, :]
        np.fill_diagonal(delta_pos, 0.0)
        np.fill_diagonal(delta_neg, 0.0)

        self.prevalence_ = prev
        self.base_logit_ = base_logit
        self.delta_pos_ = delta_pos
        self.delta_neg_ = delta_neg
        self.history_ = [{"step": 1, "tau": float(self.tau), "neg_weight": float(self.neg_weight)}]
        return self

    def predict_proba(self, observed: np.ndarray) -> np.ndarray:
        if self.base_logit_ is None or self.delta_pos_ is None or self.delta_neg_ is None:
            raise RuntimeError("CooccurrenceBaseline is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        pos_ind = (obs_2d == OBSERVED_PRESENT).astype(np.float64)  # (M, D)
        neg_ind = (obs_2d == OBSERVED_ABSENT).astype(np.float64)   # (M, D)

        # Exclude self-conditioning carefully: delta diagonals are already 0.0.
        # For each target j, denominator is count of OTHER observed positives/negatives.
        n_pos_total = np.sum(pos_ind, axis=1, keepdims=True)
        n_pos_other = np.sqrt(np.maximum(1.0, n_pos_total - pos_ind))
        pos_shift = (pos_ind @ self.delta_pos_) / n_pos_other

        if self.neg_weight > 0.0:
            n_neg_total = np.sum(neg_ind, axis=1, keepdims=True)
            n_neg_other = np.sqrt(np.maximum(1.0, n_neg_total - neg_ind))
            neg_shift = self.neg_weight * ((neg_ind @ self.delta_neg_) / n_neg_other)
        else:
            neg_shift = 0.0

        logits = self.base_logit_[None, :] + pos_shift + neg_shift
        probs = _clip_prob(expit(logits))
        return probs[0] if squeeze else probs

    def to_dict(self) -> dict[str, Any]:
        if self.prevalence_ is None or self.base_logit_ is None or self.delta_pos_ is None or self.delta_neg_ is None:
            raise RuntimeError("Model not fitted")
        return {
            "method": self.method_name,
            "hyperparameters": {
                "tau": float(self.tau),
                "neg_weight": float(self.neg_weight),
                "alpha": float(self.alpha),
            },
            "parameters": {
                "prevalence": self.prevalence_.tolist(),
                "base_logit": self.base_logit_.tolist(),
                "delta_pos": self.delta_pos_.tolist(),
                "delta_neg": self.delta_neg_.tolist(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CooccurrenceBaseline:
        hp = data["hyperparameters"]
        p = data["parameters"]
        obj = cls(
            tau=float(hp["tau"]),
            neg_weight=float(hp["neg_weight"]),
            alpha=float(hp["alpha"]),
        )
        obj.prevalence_ = np.asarray(p["prevalence"], dtype=np.float64)
        obj.base_logit_ = np.asarray(p["base_logit"], dtype=np.float64)
        obj.delta_pos_ = np.asarray(p["delta_pos"], dtype=np.float64)
        obj.delta_neg_ = np.asarray(p["delta_neg"], dtype=np.float64)
        return obj


@dataclass
class PointEstimateFactorModel:
    """Joint MAP logistic factor model fitted with L-BFGS-B gradient optimization."""

    n_factors: int = 4
    reg_loading: float = 1.0
    max_iter: int = 250
    tol: float = 1e-6
    seed: int = 7810
    W_: np.ndarray | None = None  # shape (D, K)
    b_: np.ndarray | None = None  # shape (D,)
    Z_train_: np.ndarray | None = None  # shape (N, K)
    history_: list[dict[str, float]] = field(default_factory=list)
    converged_: bool = False

    @property
    def method_name(self) -> str:
        return "point_estimate"

    @staticmethod
    def map_objective_and_grad(
        theta: np.ndarray,
        X_float: np.ndarray,
        obs_mask: np.ndarray,
        n_factors: int,
        reg_loading: float,
    ) -> tuple[float, np.ndarray]:
        n_jobs, n_skills = X_float.shape
        z_end = n_jobs * n_factors
        w_end = z_end + n_skills * n_factors

        Z = theta[:z_end].reshape(n_jobs, n_factors)
        W = theta[z_end:w_end].reshape(n_skills, n_factors)
        b = theta[w_end:]

        eta = Z @ W.T + b[None, :]  # (N, D)
        # log(1 + exp(eta)) - x * eta on observed entries
        nll_terms = np.logaddexp(0.0, eta) - X_float * eta
        nll = np.sum(np.where(obs_mask, nll_terms, 0.0))
        prior_z = 0.5 * np.sum(Z * Z)
        pen_w = 0.5 * reg_loading * np.sum(W * W)
        scale = 1.0 / max(1, n_jobs)
        loss = scale * (nll + prior_z + pen_w)

        probs = expit(eta)
        res = np.where(obs_mask, probs - X_float, 0.0)  # (N, D)
        grad_Z = scale * (res @ W + Z)
        grad_W = scale * (res.T @ Z + reg_loading * W)
        grad_b = scale * np.sum(res, axis=0)

        grad = np.concatenate([grad_Z.ravel(), grad_W.ravel(), grad_b])
        return float(loss), grad

    def fit(self, X: np.ndarray, obs_mask: np.ndarray | None = None) -> PointEstimateFactorModel:
        X_arr = np.asarray(X, dtype=np.int8)
        mask = (X_arr != UNKNOWN_ENTRY) if obs_mask is None else np.asarray(obs_mask, dtype=bool)
        X_float = (X_arr == OBSERVED_PRESENT).astype(np.float64)
        n_jobs, _ = X_arr.shape

        W0, b0 = _init_global_params(X_arr, mask, self.n_factors, self.seed)
        Z0 = np.zeros((n_jobs, self.n_factors), dtype=np.float64)
        theta0 = np.concatenate([Z0.ravel(), W0.ravel(), b0])

        self.history_ = []
        step_counter = [0]

        def obj_fn(theta: np.ndarray) -> tuple[float, np.ndarray]:
            return self.map_objective_and_grad(theta, X_float, mask, self.n_factors, self.reg_loading)

        init_loss, _ = obj_fn(theta0)
        self.history_.append({"step": 0, "map_objective": init_loss})

        def callback(theta_k: np.ndarray) -> None:
            step_counter[0] += 1
            val, _ = obj_fn(theta_k)
            self.history_.append({"step": step_counter[0], "map_objective": val})

        res = minimize(
            obj_fn,
            theta0,
            method="L-BFGS-B",
            jac=True,
            callback=callback,
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": 1e-6},
        )
        z_end = n_jobs * self.n_factors
        w_end = z_end + X_arr.shape[1] * self.n_factors
        self.Z_train_ = res.x[:z_end].reshape(n_jobs, self.n_factors)
        self.W_ = res.x[z_end:w_end].reshape(X_arr.shape[1], self.n_factors)
        self.b_ = res.x[w_end:].copy()
        self.converged_ = bool(res.success)
        return self

    def infer_factors(self, observed: np.ndarray, max_newton_iter: int = 25, tol: float = 1e-8) -> np.ndarray:
        """Freeze (W, b) and infer MAP factors z_i for unseen postings from visible entries only."""
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("PointEstimateFactorModel is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        W = self.W_
        b = self.b_
        K = self.n_factors
        eye_k = np.eye(K, dtype=np.float64)

        Z_out = np.zeros((obs_2d.shape[0], K), dtype=np.float64)
        for row_idx in range(obs_2d.shape[0]):
            row = obs_2d[row_idx]
            vis = row != UNKNOWN_ENTRY
            if not np.any(vis):
                continue
            W_v = W[vis]  # (|O|, K)
            b_v = b[vis]  # (|O|,)
            x_v = (row[vis] == OBSERVED_PRESENT).astype(np.float64)

            z = np.zeros(K, dtype=np.float64)

            def single_loss(z_vec: np.ndarray) -> float:
                eta_v = W_v @ z_vec + b_v
                return float(np.sum(np.logaddexp(0.0, eta_v) - x_v * eta_v) + 0.5 * np.dot(z_vec, z_vec))

            cur_loss = single_loss(z)
            for _ in range(max_newton_iter):
                eta_v = W_v @ z + b_v
                p_v = expit(eta_v)
                grad = z + W_v.T @ (p_v - x_v)
                if np.max(np.abs(grad)) < tol:
                    break
                weights = np.maximum(p_v * (1.0 - p_v), 1e-12)
                hess = eye_k + (W_v.T * weights[None, :]) @ W_v
                step = np.linalg.solve(hess, grad)
                # Backtracking line search guarantees strict descent on the convex objective
                alpha = 1.0
                while alpha > 1e-6:
                    cand = z - alpha * step
                    cand_loss = single_loss(cand)
                    if cand_loss <= cur_loss - 1e-4 * alpha * float(np.dot(grad, step)):
                        z = cand
                        cur_loss = cand_loss
                        break
                    alpha *= 0.5
                else:
                    z = z - alpha * step
                    break
            Z_out[row_idx] = z

        return Z_out[0] if squeeze else Z_out

    def predict_proba(self, observed: np.ndarray) -> np.ndarray:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("PointEstimateFactorModel is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        Z_hat = self.infer_factors(obs_2d)
        logits = Z_hat @ self.W_.T + self.b_[None, :]
        probs = _clip_prob(expit(logits))
        return probs[0] if squeeze else probs

    def to_dict(self) -> dict[str, Any]:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("Model not fitted")
        return {
            "method": self.method_name,
            "hyperparameters": {
                "n_factors": int(self.n_factors),
                "reg_loading": float(self.reg_loading),
                "max_iter": int(self.max_iter),
                "tol": float(self.tol),
                "seed": int(self.seed),
            },
            "parameters": {
                "W": self.W_.tolist(),
                "b": self.b_.tolist(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PointEstimateFactorModel:
        hp = data["hyperparameters"]
        p = data["parameters"]
        obj = cls(
            n_factors=int(hp["n_factors"]),
            reg_loading=float(hp["reg_loading"]),
            max_iter=int(hp.get("max_iter", 250)),
            tol=float(hp.get("tol", 1e-6)),
            seed=int(hp.get("seed", 7810)),
        )
        obj.W_ = np.asarray(p["W"], dtype=np.float64)
        obj.b_ = np.asarray(p["b"], dtype=np.float64)
        obj.converged_ = True
        return obj


@dataclass
class VariationalEMFactorModel:
    """Probabilistic logistic factor model fitted via Gaussian Variational EM (Jaakkola-Jordan bound)."""

    n_factors: int = 4
    reg_loading: float = 1.0
    max_iter: int = 80
    e_steps: int = 5
    m_max_iter: int = 60
    tol: float = 1e-6
    seed: int = 7810
    W_: np.ndarray | None = None  # shape (D, K)
    b_: np.ndarray | None = None  # shape (D,)
    mu_train_: np.ndarray | None = None  # shape (N, K)
    Sigma_train_: np.ndarray | None = None  # shape (N, K, K)
    history_: list[dict[str, float]] = field(default_factory=list)
    converged_: bool = False

    @property
    def method_name(self) -> str:
        return "variational_em"

    @staticmethod
    def _expected_eta_sq(
        mu: np.ndarray,
        Sigma: np.ndarray,
        W: np.ndarray,
        b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return m_{ij} = w_j^T mu_i + b_j, v_{ij} = w_j^T Sigma_i w_j, and E[eta_{ij}^2] = m^2 + v."""
        mean_eta = mu @ W.T + b[None, :]  # (N, D)
        # v_{ij} = sum_{k,l} W_{jk} Sigma_{ikl} W_{jl}
        var_eta = np.einsum("jk,ikl,jl->ij", W, Sigma, W, optimize=True)
        var_eta = np.maximum(0.0, var_eta)
        eta2 = mean_eta * mean_eta + var_eta
        return mean_eta, var_eta, eta2

    @classmethod
    def compute_penalized_elbo(
        cls,
        X_float: np.ndarray,
        obs_mask: np.ndarray,
        mu: np.ndarray,
        Sigma: np.ndarray,
        xi: np.ndarray,
        W: np.ndarray,
        b: np.ndarray,
        reg_loading: float,
    ) -> float:
        """Compute exact Jaakkola-Jordan penalized ELBO divided by N."""
        n_jobs, K = mu.shape
        lam = jj_lambda(xi)
        mean_eta, _, eta2 = cls._expected_eta_sq(mu, Sigma, W, b)

        abs_xi = np.abs(xi)
        # log(sigma(|xi|)) - |xi|/2 = -0.5*|xi| - log(1 + exp(-|xi|))
        log_sig_minus_half = -0.5 * abs_xi - np.logaddexp(0.0, -abs_xi)
        jj_terms = (
            log_sig_minus_half
            + lam * (abs_xi * abs_xi - eta2)
            + (X_float - 0.5) * mean_eta
        )
        ll_bound = np.sum(np.where(obs_mask, jj_terms, 0.0))

        # KL(N(mu_i, Sigma_i) || N(0, I_K)) = 0.5 * (tr(Sigma_i) + ||mu_i||^2 - K - logdet(Sigma_i))
        _, logdets = np.linalg.slogdet(Sigma)
        traces = np.trace(Sigma, axis1=1, axis2=2)
        mu_sq = np.sum(mu * mu, axis=1)
        kl = 0.5 * np.sum(traces + mu_sq - K - logdets)

        pen = 0.5 * reg_loading * np.sum(W * W)
        return float((ll_bound - kl - pen) / max(1, n_jobs))

    @staticmethod
    def m_step_objective_and_grad(
        wb_vec: np.ndarray,
        X_float: np.ndarray,
        obs_mask: np.ndarray,
        mu: np.ndarray,
        Sigma: np.ndarray,
        lam_masked: np.ndarray,
        n_factors: int,
        reg_loading: float,
    ) -> tuple[float, np.ndarray]:
        """Negative M-step objective (and exact gradient) wrt global parameters (W, b)."""
        n_jobs, n_skills = X_float.shape
        w_end = n_skills * n_factors
        W = wb_vec[:w_end].reshape(n_skills, n_factors)
        b = wb_vec[w_end:]

        mean_eta = mu @ W.T + b[None, :]  # (N, D)
        # Weighted sum of covariances per skill j: S_j = sum_i lam_{ij} * Sigma_i -> shape (D, K, K)
        # Compute var term sum_{i,j} lam_{ij} * w_j^T Sigma_i w_j cleanly:
        # First Sigma_weighted[j, k, l] = sum_i lam_masked[i, j] * Sigma[i, k, l]
        Sigma_w = np.einsum("ij,ikl->jkl", lam_masked, Sigma, optimize=True)  # (D, K, K)
        sw_W = np.einsum("jkl,jl->jk", Sigma_w, W, optimize=True)  # (D, K)
        quad_var = float(np.sum(W * sw_W))

        kappa = np.where(obs_mask, X_float - 0.5, 0.0)  # (N, D)
        quad_mean = float(np.sum(lam_masked * mean_eta * mean_eta))
        lin_term = float(np.sum(kappa * mean_eta))
        pen = 0.5 * reg_loading * float(np.sum(W * W))

        scale = 1.0 / max(1, n_jobs)
        loss = scale * (quad_mean + quad_var - lin_term + pen)

        # Gradients:
        # d/d(mean_eta_{ij}) = 2 * lam_{ij} * mean_eta_{ij} - kappa_{ij}
        r = 2.0 * lam_masked * mean_eta - kappa  # (N, D)
        grad_W = scale * (r.T @ mu + 2.0 * sw_W + reg_loading * W)
        grad_b = scale * np.sum(r, axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    @classmethod
    def _e_step_batch(
        cls,
        X_float: np.ndarray,
        obs_mask: np.ndarray,
        W: np.ndarray,
        b: np.ndarray,
        xi_init: np.ndarray,
        n_inner: int = 5,
        tol: float = 1e-7,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized Gaussian Variational E-step across N postings."""
        n_jobs, _ = X_float.shape
        K = W.shape[1]
        eye_k = np.eye(K, dtype=np.float64)[None, :, :]  # (1, K, K)
        xi = xi_init.copy()
        mu = np.zeros((n_jobs, K), dtype=np.float64)
        Sigma = np.repeat(eye_k, n_jobs, axis=0)

        kappa = np.where(obs_mask, X_float - 0.5, 0.0)  # (N, D)
        for _ in range(n_inner):
            lam_m = np.where(obs_mask, jj_lambda(xi), 0.0)  # (N, D)
            # Precision_i = I_K + 2 * sum_j lam_m[i, j] w_j w_j^T
            prec = eye_k + 2.0 * np.einsum("ij,jk,jl->ikl", lam_m, W, W, optimize=True)
            Sigma_new = np.linalg.inv(prec)
            # Linear rhs_i = sum_j (kappa[i, j] - 2 * lam_m[i, j] * b_j) w_j
            coeff = kappa - 2.0 * lam_m * b[None, :]  # (N, D)
            rhs = coeff @ W  # (N, K)
            mu_new = np.einsum("ikl,il->ik", Sigma_new, rhs, optimize=True)

            _, _, eta2 = cls._expected_eta_sq(mu_new, Sigma_new, W, b)
            xi_new = np.sqrt(np.maximum(1e-12, eta2))

            delta = float(np.max(np.abs(mu_new - mu))) if n_jobs > 0 else 0.0
            mu, Sigma, xi = mu_new, Sigma_new, xi_new
            if delta < tol:
                break
        return mu, Sigma, xi

    def fit(self, X: np.ndarray, obs_mask: np.ndarray | None = None) -> VariationalEMFactorModel:
        X_arr = np.asarray(X, dtype=np.int8)
        mask = (X_arr != UNKNOWN_ENTRY) if obs_mask is None else np.asarray(obs_mask, dtype=bool)
        X_float = (X_arr == OBSERVED_PRESENT).astype(np.float64)
        n_jobs, n_skills = X_arr.shape

        W, b = _init_global_params(X_arr, mask, self.n_factors, self.seed)
        mu = np.zeros((n_jobs, self.n_factors), dtype=np.float64)
        Sigma = np.repeat(np.eye(self.n_factors, dtype=np.float64)[None, :, :], n_jobs, axis=0)
        _, _, eta2_0 = self._expected_eta_sq(mu, Sigma, W, b)
        xi = np.sqrt(np.maximum(1e-12, eta2_0))

        self.history_ = []
        prev_elbo = self.compute_penalized_elbo(X_float, mask, mu, Sigma, xi, W, b, self.reg_loading)
        self.history_.append({"step": 0, "penalized_elbo": prev_elbo})
        self.converged_ = False

        for step in range(1, self.max_iter + 1):
            # 1. Variational E-step: update q(z_i) = N(mu_i, Sigma_i) and local xi_{ij}
            mu, Sigma, xi = self._e_step_batch(X_float, mask, W, b, xi, n_inner=self.e_steps)

            # 2. Gradient M-step: optimize global (W, b) via L-BFGS-B given (mu, Sigma, xi)
            lam_masked = np.where(mask, jj_lambda(xi), 0.0)
            wb0 = np.concatenate([W.ravel(), b])
            res = minimize(
                self.m_step_objective_and_grad,
                wb0,
                args=(X_float, mask, mu, Sigma, lam_masked, self.n_factors, self.reg_loading),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.m_max_iter, "ftol": 1e-9, "gtol": 1e-7},
            )
            w_end = n_skills * self.n_factors
            W = res.x[:w_end].reshape(n_skills, self.n_factors)
            b = res.x[w_end:].copy()

            # Tighten xi after M-step so ELBO evaluation reflects updated (W, b)
            _, _, eta2 = self._expected_eta_sq(mu, Sigma, W, b)
            xi = np.sqrt(np.maximum(1e-12, eta2))

            cur_elbo = self.compute_penalized_elbo(X_float, mask, mu, Sigma, xi, W, b, self.reg_loading)
            self.history_.append({"step": step, "penalized_elbo": cur_elbo})

            rel_gain = abs(cur_elbo - prev_elbo) / max(1.0, abs(prev_elbo))
            prev_elbo = cur_elbo
            if rel_gain < self.tol:
                self.converged_ = True
                break

        self.W_ = W
        self.b_ = b
        self.mu_train_ = mu
        self.Sigma_train_ = Sigma
        return self

    def infer_posterior(
        self,
        observed: np.ndarray,
        max_e_steps: int = 25,
        tol: float = 1e-7,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Freeze (W, b) and infer approximate Gaussian posterior N(mu_i, Sigma_i) from visible entries."""
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("VariationalEMFactorModel is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        vis_mask = obs_2d != UNKNOWN_ENTRY
        X_float = (obs_2d == OBSERVED_PRESENT).astype(np.float64)

        n_rows = obs_2d.shape[0]
        mu0 = np.zeros((n_rows, self.n_factors), dtype=np.float64)
        Sigma0 = np.repeat(np.eye(self.n_factors, dtype=np.float64)[None, :, :], n_rows, axis=0)
        _, _, eta2_0 = self._expected_eta_sq(mu0, Sigma0, self.W_, self.b_)
        xi0 = np.sqrt(np.maximum(1e-12, eta2_0))

        mu, Sigma, _ = self._e_step_batch(
            X_float, vis_mask, self.W_, self.b_, xi0, n_inner=max_e_steps, tol=tol
        )
        if squeeze:
            return mu[0], Sigma[0]
        return mu, Sigma

    def predict_proba(self, observed: np.ndarray) -> np.ndarray:
        """Posterior predictive Bernoulli probabilities integrating over q(z_i) = N(mu_i, Sigma_i)."""
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("VariationalEMFactorModel is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        mu, Sigma = self.infer_posterior(obs_2d)
        mean_eta, var_eta, _ = self._expected_eta_sq(mu, Sigma, self.W_, self.b_)
        std_eta = np.sqrt(var_eta)  # (M, D)

        # Exact 1D Gaussian-logistic integral via 15-node Gauss-Hermite quadrature
        quad_logits = mean_eta[:, :, None] + std_eta[:, :, None] * GH_STD_NODES[None, None, :]
        probs = np.sum(expit(quad_logits) * GH_STD_WEIGHTS[None, None, :], axis=2)
        probs = _clip_prob(probs)
        return probs[0] if squeeze else probs

    def to_dict(self) -> dict[str, Any]:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("Model not fitted")
        return {
            "method": self.method_name,
            "hyperparameters": {
                "n_factors": int(self.n_factors),
                "reg_loading": float(self.reg_loading),
                "max_iter": int(self.max_iter),
                "e_steps": int(self.e_steps),
                "m_max_iter": int(self.m_max_iter),
                "tol": float(self.tol),
                "seed": int(self.seed),
            },
            "parameters": {
                "W": self.W_.tolist(),
                "b": self.b_.tolist(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VariationalEMFactorModel:
        hp = data["hyperparameters"]
        p = data["parameters"]
        obj = cls(
            n_factors=int(hp["n_factors"]),
            reg_loading=float(hp["reg_loading"]),
            max_iter=int(hp.get("max_iter", 80)),
            e_steps=int(hp.get("e_steps", 5)),
            m_max_iter=int(hp.get("m_max_iter", 60)),
            tol=float(hp.get("tol", 1e-6)),
            seed=int(hp.get("seed", 7810)),
        )
        obj.W_ = np.asarray(p["W"], dtype=np.float64)
        obj.b_ = np.asarray(p["b"], dtype=np.float64)
        obj.converged_ = True
        return obj


AnySkillModel = (
    FrequencyBaseline
    | CooccurrenceBaseline
    | PointEstimateFactorModel
    | VariationalEMFactorModel
)


def model_from_dict(data: dict[str, Any]) -> AnySkillModel:
    method = data["method"]
    if method == "frequency":
        return FrequencyBaseline.from_dict(data)
    if method == "cooccurrence":
        return CooccurrenceBaseline.from_dict(data)
    if method == "point_estimate":
        return PointEstimateFactorModel.from_dict(data)
    if method == "variational_em":
        return VariationalEMFactorModel.from_dict(data)
    raise ValueError(f"Unknown skill model method: {method!r}")


@dataclass
class SkillPredictorBundle:
    """Portable serving bundle containing frozen factor models, vocabulary, and version metadata."""

    model_version: str
    primary_method: str
    vocabulary: list[str]
    models: dict[str, AnySkillModel]
    provenance: dict[str, Any] = field(default_factory=dict)

    def predict(
        self,
        observed_present: list[str],
        observed_absent: list[str],
        unknown: list[str] | None = None,
        *,
        method: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        chosen = method or self.primary_method
        if chosen not in self.models:
            raise ValueError(f"Unsupported method {chosen!r}; available: {sorted(self.models)}")

        vocab_idx = {skill: idx for idx, skill in enumerate(self.vocabulary)}
        obs_vec = np.full(len(self.vocabulary), UNKNOWN_ENTRY, dtype=np.int8)
        for skill in observed_present:
            obs_vec[vocab_idx[skill]] = OBSERVED_PRESENT
        for skill in observed_absent:
            obs_vec[vocab_idx[skill]] = OBSERVED_ABSENT

        # Unknown skills remain UNKNOWN_ENTRY (-1) during factor inference -- never treated as 0!
        model = self.models[chosen]
        probs = model.predict_proba(obs_vec)

        if unknown is None:
            observed_set = set(observed_present) | set(observed_absent)
            target_skills = [s for s in self.vocabulary if s not in observed_set]
        else:
            target_skills = list(unknown)

        ranked = sorted(
            ({"skill": s, "probability": round(float(probs[vocab_idx[s]]), 6)} for s in target_skills),
            key=lambda item: (-item["probability"], item["skill"]),
        )
        return {
            "model_version": self.model_version,
            "method": chosen,
            "experimental": True,
            "observed_present": list(observed_present),
            "observed_absent": list(observed_absent),
            "unknown_evaluated_count": len(ranked),
            "top_predictions": ranked[: max(0, top_k)],
            "predictions": ranked,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "primary_method": self.primary_method,
            "vocabulary": list(self.vocabulary),
            "models": {name: m.to_dict() for name, m in sorted(self.models.items())},
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SkillPredictorBundle:
        return cls(
            model_version=str(payload["model_version"]),
            primary_method=str(payload["primary_method"]),
            vocabulary=list(payload["vocabulary"]),
            models={k: model_from_dict(v) for k, v in payload["models"].items()},
            provenance=dict(payload.get("provenance", {})),
        )
