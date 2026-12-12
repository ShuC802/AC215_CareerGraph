"""Skill co-occurrence model and the frequency baseline it is compared with."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import expit, logit

from .data import OBSERVED_ABSENT, OBSERVED_PRESENT, UNKNOWN_ENTRY

PROB_EPS = 1e-7


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p, PROB_EPS, 1.0 - PROB_EPS)


def _ensure_2d_observed(observed: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(observed, dtype=np.int8)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D observed array, got shape {arr.shape}")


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
class CooccurrenceModel:
    """Smoothed pairwise co-occurrence model: each known skill shifts the odds of every other skill."""

    tau: float = 5.0
    neg_weight: float = 0.25
    alpha: float = 1.0
    pos_weight: float = 1.0   # below 1: trust the skills a posting lists less (shrinks toward the skill's overall rate)
    prevalence_: np.ndarray | None = None
    base_logit_: np.ndarray | None = None
    delta_pos_: np.ndarray | None = None  # shape (D, D): k -> j log-odds lift when x_k = 1
    delta_neg_: np.ndarray | None = None  # shape (D, D): k -> j log-odds lift when x_k = 0
    history_: list[dict[str, float]] = field(default_factory=list)

    @property
    def method_name(self) -> str:
        return "cooccurrence"

    def fit(self, X: np.ndarray, obs_mask: np.ndarray | None = None) -> CooccurrenceModel:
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
            raise RuntimeError("CooccurrenceModel is not fitted")
        obs_2d, squeeze = _ensure_2d_observed(observed)
        pos_ind = (obs_2d == OBSERVED_PRESENT).astype(np.float64)  # (M, D)
        neg_ind = (obs_2d == OBSERVED_ABSENT).astype(np.float64)   # (M, D)

        # Exclude self-conditioning carefully: delta diagonals are already 0.0.
        # For each target j, denominator is count of OTHER observed positives/negatives.
        n_pos_total = np.sum(pos_ind, axis=1, keepdims=True)
        n_pos_other = np.sqrt(np.maximum(1.0, n_pos_total - pos_ind))
        pos_shift = self.pos_weight * ((pos_ind @ self.delta_pos_) / n_pos_other)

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
                "pos_weight": float(self.pos_weight),
            },
            "parameters": {
                "prevalence": self.prevalence_.tolist(),
                "base_logit": self.base_logit_.tolist(),
                "delta_pos": self.delta_pos_.tolist(),
                "delta_neg": self.delta_neg_.tolist(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CooccurrenceModel:
        hp = data["hyperparameters"]
        p = data["parameters"]
        obj = cls(
            tau=float(hp["tau"]),
            neg_weight=float(hp["neg_weight"]),
            alpha=float(hp["alpha"]),
            pos_weight=float(hp.get("pos_weight", 1.0)),
        )
        obj.prevalence_ = np.asarray(p["prevalence"], dtype=np.float64)
        obj.base_logit_ = np.asarray(p["base_logit"], dtype=np.float64)
        obj.delta_pos_ = np.asarray(p["delta_pos"], dtype=np.float64)
        obj.delta_neg_ = np.asarray(p["delta_neg"], dtype=np.float64)
        return obj


AnySkillModel = FrequencyBaseline | CooccurrenceModel


def model_from_dict(data: dict[str, Any]) -> AnySkillModel:
    method = data["method"]
    if method == "frequency":
        return FrequencyBaseline.from_dict(data)
    if method == "cooccurrence":
        return CooccurrenceModel.from_dict(data)
    raise ValueError(f"Unknown skill model method: {method!r}")


@dataclass
class SkillPredictorBundle:
    """Portable serving bundle: the fitted models, the vocabulary, and version metadata."""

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

        # Unknown skills stay UNKNOWN_ENTRY (-1); they are never treated as absent (0).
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
