# code/experiments/CESD/utils_simulation.py

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Project root (…/Mental-Health/)
ROOT = Path(__file__).resolve().parents[3]

# -----------------------------
# 2PL IRT helpers (self-contained)
# -----------------------------


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def p_2pl(theta: float, a: float, b: float) -> float:
    """
    2PL model probability:
        P(Y=1 | θ) = 1 / (1 + exp(-a(θ - b))).
    """
    return sigmoid(a * (theta - b))


def fisher_info_2pl(theta: float, a: float, b: float) -> float:
    """
    Fisher information for 2PL:
        I(θ) = a^2 * P(1-P)
    """
    p = p_2pl(theta, a, b)
    return (a**2) * p * (1.0 - p)


def mle_theta_2pl(
    responses,
    theta0: float = 0.0,
    lr: float = 0.5,
    iters: int = 50,
) -> float:
    """
    responses: list of (a, b, y_raw) where y_raw ∈ {0,1,2,3}.
    This function itself maps y_raw >= 2 -> 1, <2 -> 0.
    Gradient-ascent on log-likelihood.
    """
    th = float(theta0)
    for _ in range(iters):
        grad = 0.0
        for a, b, y_raw in responses:
            y = 1 if y_raw >= 2 else 0
            p = p_2pl(th, a, b)
            grad += (y - p) * a
        # gradient
        grad /= max(1, len(responses))
        th += lr * grad
        # clamp
        th = max(-4.0, min(4.0, th))
    return th


# -----------------------------------------------------------
# Item bank loader (CES-D, extended bank, generated items …)
# -----------------------------------------------------------


def load_item_bank(json_path: str) -> List[Dict[str, Any]]:
    """
    Load an item bank JSON in a unified way.

    Supported formats:
    1) New calibrated bank:
       { "scale_name": ..., "items": [ { ... , "irt": {...} }, ... ] }

    2) Legacy format:
       [ { "a": ..., "b": ..., ... }, ... ]
    """
    full_path = ROOT / json_path
    with open(full_path, "r", encoding="utf-8") as f:
        raw: Any = json.load(f)

    # --- Normalize to List[Dict[str, Any]] ---
    if isinstance(raw, dict) and "items" in raw:
        items_raw = raw["items"]
        if not isinstance(items_raw, list):
            raise TypeError("'items' field must be a list")
        items: List[Dict[str, Any]] = items_raw
    elif isinstance(raw, list):
        items = raw
    else:
        raise TypeError(
            f"Unexpected item bank format in {json_path}: "
            "expected dict with 'items' or a list of items."
        )

    rng = np.random.default_rng(42)

    for it in items:
        irt = it.get("irt")

        if irt is not None:
            model = irt.get("model")

            if model == "GRM":
                # a
                it["a"] = float(irt["a"])
                # b_mean ( b_thresholds )
                b_mean = irt.get("b_mean")
                if b_mean is None:
                    bt = irt.get("b_thresholds", [])
                    b_mean = float(np.mean(bt)) if bt else 0.0
                it["b"] = float(b_mean)

            elif model == "2PL":
                it["a"] = float(irt["a"])
                it["b"] = float(irt["b"])

            else:
                # model → placeholder
                it["a"] = float(rng.normal(1.2, 0.3))
                it["b"] = float(rng.normal(0.0, 1.0))

        # JSON: top-level a,b
        elif "a" in it and "b" in it:
            it["a"] = float(it["a"])
            it["b"] = float(it["b"])

        else:
            # placeholder
            it["a"] = float(rng.normal(1.2, 0.3))
            it["b"] = float(rng.normal(0.0, 1.0))

    return items


# -----------------------------------------------------------
# θ sampler (true latent trait)
# -----------------------------------------------------------


def sample_theta(n: int = 1) -> np.ndarray:
    """
    Sample ground-truth latent trait θ for virtual patients.
    For now we use standard normal N(0,1).
    """
    return np.random.normal(0.0, 1.0, size=n)


# -----------------------------------------------------------
# Likert response simulation
# -----------------------------------------------------------


def prob_to_likert4(p: float) -> int:
    """
    Map 2PL probability to a 4-point Likert category:
      0: lowest severity
      1: mild
      2: moderate
      3: severe
    """
    if p < 0.25:
        return 0
    elif p < 0.50:
        return 1
    elif p < 0.75:
        return 2
    return 3


def simulate_response(theta_true: float, item: Dict) -> int:
    """
    Simulate a Likert response for one item given the true θ.
    Uses 2PL p(“high symptom”) and discretizes into 4 categories.
    """
    a, b = item["a"], item["b"]
    p = p_2pl(theta_true, a, b)
    return prob_to_likert4(p)


# -----------------------------------------------------------
# Scoring & SE / Information
# -----------------------------------------------------------


def apply_reverse_scoring(value: int, reverse: bool) -> int:
    """
    Reverse scoring for positively worded items.
    Assumes 0–3 Likert; reversed value = 3 - original.
    """
    return 3 - value if reverse else value


def compute_total_score(responses: List[int], items: List[Dict]) -> int:
    """
    Compute total CES-D style score with reverse scoring.
    """
    scored = [
        apply_reverse_scoring(r, it.get("reverse", False))
        for r, it in zip(responses, items)
    ]
    return int(sum(scored))


def compute_se(theta_hat: float, items_used: List[Dict]) -> float:
    """
    Standard Error of θ estimate under IRT:
      SE = 1 / sqrt(sum_i I_i(θ_hat))
    where I_i is Fisher information of item i.
    """
    info_sum = sum(fisher_info_2pl(theta_hat, it["a"], it["b"]) for it in items_used)
    if info_sum <= 1e-8:
        return float("inf")
    return 1.0 / np.sqrt(info_sum)


def estimate_theta_from_responses(
    responses: List[int],
    items_used: List[Dict],
    theta0: float = 0.0,
) -> float:
    """
    Wrapper around mle_theta_2pl:
    - responses: 0–3 Likert
    - mle_theta_2pl internally maps y>=2→1, y<2→0.
    """
    triplets = [(it["a"], it["b"], r) for it, r in zip(items_used, responses)]
    theta_hat = mle_theta_2pl(triplets, theta0=theta0)
    return float(theta_hat)
