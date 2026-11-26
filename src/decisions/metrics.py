"""Evaluation metrics and post-hoc temperature calibration for System One decision models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    scaled = scaled - np.max(scaled)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


@dataclass
class DecisionPrediction:
    id: str
    decision_type: str
    source: str
    family: str
    logits: list[float]  # raw candidate logits (len K)
    probs: list[float]  # normalized probabilities over K candidates
    label_index: int
    group_id: str = ""
    sym_perm: list[int] | None = None


def compute_brier(probs: np.ndarray, label_idx: int) -> float:
    """Multi-class Brier score: sum_k (p_k - y_k)^2 in [0, 2]."""
    y = np.zeros_like(probs, dtype=np.float64)
    y[label_idx] = 1.0
    return float(np.sum((probs - y) ** 2))


def compute_half_brier(probs: np.ndarray, label_idx: int) -> float:
    """Normalized Brier score in [0, 1]: 0.5 * sum_k (p_k - y_k)^2."""
    return 0.5 * compute_brier(probs, label_idx)


def compute_nll(probs: np.ndarray, label_idx: int, eps: float = 1e-12) -> float:
    p = float(np.clip(probs[label_idx], eps, 1.0))
    return float(-np.log(p))


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_predictions(preds: Sequence[DecisionPrediction]) -> dict[str, float]:
    """Compute core System One decision metrics across a set of predictions."""
    if not preds:
        return {
            "n": 0,
            "accuracy": 0.0,
            "chance_corrected_acc": 0.0,
            "brier": 0.0,
            "half_brier": 0.0,
            "nll": 0.0,
            "ece": 0.0,
            "aa_decision_score": 0.0,
            "avg_confidence": 0.0,
        }

    correct_arr = []
    chance_arr = []
    brier_arr = []
    half_brier_arr = []
    nll_arr = []
    conf_arr = []

    for pred in preds:
        p = np.asarray(pred.probs, dtype=np.float64)
        p = p / max(float(np.sum(p)), 1e-12)
        k = len(p)
        top_idx = int(np.argmax(p))
        is_corr = 1.0 if top_idx == pred.label_index else 0.0
        correct_arr.append(is_corr)
        chance_arr.append(1.0 / max(k, 1))
        brier_arr.append(compute_brier(p, pred.label_index))
        half_brier_arr.append(compute_half_brier(p, pred.label_index))
        nll_arr.append(compute_nll(p, pred.label_index))
        conf_arr.append(float(p[top_idx]))

    acc = float(np.mean(correct_arr))
    chance = float(np.mean(chance_arr))
    cc_acc = (acc - chance) / max(1.0 - chance, 1e-9)
    brier = float(np.mean(brier_arr))
    half_brier = float(np.mean(half_brier_arr))
    nll = float(np.mean(nll_arr))
    ece = compute_ece(np.asarray(conf_arr), np.asarray(correct_arr))
    # AA Decision Score style metric in [0, 100]: 50 * (1 + Accuracy - HalfBrier)
    aa_score = 50.0 * (1.0 + acc - half_brier)

    return {
        "n": len(preds),
        "accuracy": round(acc, 5),
        "chance_corrected_acc": round(cc_acc, 5),
        "brier": round(brier, 5),
        "half_brier": round(half_brier, 5),
        "nll": round(nll, 5),
        "ece": round(ece, 5),
        "aa_decision_score": round(aa_score, 3),
        "avg_confidence": round(float(np.mean(conf_arr)), 5),
    }


def evaluate_symmetry_pairs(
    orig_preds: Sequence[DecisionPrediction],
    twin_preds: Sequence[DecisionPrediction],
    perms: Sequence[list[int]],
) -> dict[str, float]:
    """Measure probability consistency across option permutations / label swaps / negations.

    perms[i] maps twin index -> original index: twin_prob[new_idx] aligns with orig_prob[perm[new_idx]].
    """
    if not orig_preds:
        return {"n_pairs": 0, "symmetry_score": 0.0, "mean_tv": 0.0, "flip_rate": 0.0}

    tvs = []
    flips = []
    for op, tp, perm in zip(orig_preds, twin_preds, perms):
        p_orig = np.asarray(op.probs, dtype=np.float64)
        p_twin = np.asarray(tp.probs, dtype=np.float64)
        p_aligned = np.zeros_like(p_orig)
        for new_i, orig_i in enumerate(perm):
            p_aligned[orig_i] = p_twin[new_i]
        tv = 0.5 * float(np.sum(np.abs(p_orig - p_aligned)))
        tvs.append(tv)
        flips.append(1.0 if int(np.argmax(p_orig)) != int(np.argmax(p_aligned)) else 0.0)

    mean_tv = float(np.mean(tvs))
    flip_rate = float(np.mean(flips))
    return {
        "n_pairs": len(orig_preds),
        "symmetry_score": round(100.0 * (1.0 - mean_tv), 3),
        "mean_tv": round(mean_tv, 5),
        "flip_rate": round(flip_rate, 5),
    }


class TemperatureCalibrator:
    """Fits per-decision-type scalar temperatures on a held-out calibration split."""

    def __init__(self, temperatures: dict[str, float] | None = None) -> None:
        self.temperatures: dict[str, float] = dict(temperatures or {"default": 1.0})

    def fit(
        self,
        cal_preds: Sequence[DecisionPrediction],
        objective: str = "nll_brier",
    ) -> "TemperatureCalibrator":
        by_type: dict[str, list[DecisionPrediction]] = {"default": list(cal_preds)}
        for p in cal_preds:
            by_type.setdefault(p.decision_type, []).append(p)

        for key, items in by_type.items():
            if len(items) < 10 and key != "default":
                continue

            def loss_fn(t: float) -> float:
                total = 0.0
                for item in items:
                    probs = softmax_np(np.asarray(item.logits, dtype=np.float64), temperature=t)
                    if objective == "brier":
                        total += compute_half_brier(probs, item.label_index)
                    elif objective == "nll":
                        total += compute_nll(probs, item.label_index)
                    else:
                        total += 0.5 * compute_nll(probs, item.label_index) + 0.5 * compute_brier(
                            probs, item.label_index
                        )
                return total / max(len(items), 1)

            res = minimize_scalar(loss_fn, bounds=(0.1, 10.0), method="bounded")
            self.temperatures[key] = round(float(res.x), 5)

        return self

    def get_temperature(self, decision_type: str) -> float:
        return self.temperatures.get(decision_type, self.temperatures.get("default", 1.0))

    def apply(self, preds: Sequence[DecisionPrediction]) -> list[DecisionPrediction]:
        out = []
        for p in preds:
            t = self.get_temperature(p.decision_type)
            probs = softmax_np(np.asarray(p.logits, dtype=np.float64), temperature=t).tolist()
            out.append(
                DecisionPrediction(
                    id=p.id,
                    decision_type=p.decision_type,
                    source=p.source,
                    family=p.family,
                    logits=list(p.logits),
                    probs=probs,
                    label_index=p.label_index,
                    group_id=p.group_id,
                    sym_perm=p.sym_perm,
                )
            )
        return out
