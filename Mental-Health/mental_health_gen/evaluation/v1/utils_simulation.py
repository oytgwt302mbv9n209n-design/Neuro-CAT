# utils_simulation.py
# mental_health_gen/evaluation/v1/utils_simulation.py

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    This function maps y_raw >= 2 -> 1, <2 -> 0 and performs
    gradient ascent on the log-likelihood.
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


# -----------------------------
# Probit (normal-ogive) helpers
# -----------------------------

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def Phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def phi_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / _SQRT2PI


def p_2pl_probit(theta: float, a: float, b: float) -> float:
    """
    Probit 2PL:
        P(Y=1 | θ) = Φ(a(θ - b))
    """
    return Phi(a * (theta - b))


def fisher_info_2pl_probit(
    theta: float, a: float, b: float, eps: float = 1e-12
) -> float:
    """
    Fisher information for Bernoulli with probit link:
        I(θ) = (dP/dθ)^2 / (P(1-P))
    where P = Φ(z), z=a(θ-b), dP/dθ = a * φ(z)
    """
    z = a * (theta - b)
    P = Phi(z)
    P = min(1.0 - eps, max(eps, P))
    dP_dtheta = a * phi_pdf(z)
    return (dP_dtheta * dP_dtheta) / (P * (1.0 - P))


# -----------------------------------------------------------
# Item bank loader (CES-D, extended bank, generated items …)
# -----------------------------------------------------------


def _load_json_or_jsonl(full_path: Path) -> Any:
    if full_path.suffix == ".jsonl":
        items = []
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
        return items
    else:
        with open(full_path, "r", encoding="utf-8") as f:
            return json.load(f)


def load_item_bank(json_path: str) -> List[Dict[str, Any]]:
    full_path = ROOT / json_path
    raw: Any = _load_json_or_jsonl(full_path)

    if isinstance(raw, dict) and "items" in raw:
        items_raw = raw["items"]
        if not isinstance(items_raw, list):
            raise TypeError("'items' field must be a list")
        items: List[Dict[str, Any]] = items_raw
    elif isinstance(raw, list):
        items = raw
    else:
        raise TypeError(
            f"Unexpected item bank format in {json_path}: expected dict with 'items' or a list."
        )

    rng = np.random.default_rng(42)

    for it in items:
        irt = it.get("irt")

        if irt is not None:
            model = irt.get("model")

            if model == "GRM":
                it["a"] = float(irt["a"])
                b_mean = irt.get("b_mean")
                if b_mean is None:
                    bt = irt.get("b_thresholds", [])
                    b_mean = float(np.mean(bt)) if bt else 0.0
                it["b"] = float(b_mean)

            elif model == "2PL":
                it["a"] = float(irt["a"])
                it["b"] = float(irt["b"])

            else:
                it["a"] = float(rng.normal(1.2, 0.3))
                it["b"] = float(rng.normal(0.0, 1.0))

        elif "a" in it and "b" in it:
            it["a"] = float(it["a"])
            it["b"] = float(it["b"])

        else:
            it["a"] = float(rng.normal(1.2, 0.3))
            it["b"] = float(rng.normal(0.0, 1.0))

    return items


# -----------------------------------------------------------
# θ sampler (true latent trait)
# -----------------------------------------------------------


from typing import Optional


def sample_theta(n: int = 1, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Sample ground-truth latent trait θ for virtual patients.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.normal(0.0, 1.0, size=n)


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


from typing import Optional


def simulate_response(
    theta_true: float, item: Dict, rng: Optional[np.random.Generator] = None
) -> int:
    """
    Stochastic 4-point Likert response simulation.

    Idea:
      - Compute p from 2PL
      - Convert to logit(p) (latent severity)
      - Add logistic noise
      - Threshold into 4 categories
    """
    if rng is None:
        rng = np.random.default_rng()

    a, b = float(item["a"]), float(item["b"])
    p = p_2pl(theta_true, a, b)

    # clamp to avoid logit inf
    eps = 1e-8
    p = min(1.0 - eps, max(eps, p))
    logit = math.log(p / (1.0 - p))

    # logistic noise (mean 0)
    z = logit + float(rng.logistic(0.0, 1.0))

    # 4 categories via thresholds
    if z < -1.0:
        return 0
    elif z < 0.0:
        return 1
    elif z < 1.0:
        return 2
    else:
        return 3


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


# -----------------------------------------------------------
# Binary (True/False) response simulation & θ estimation (2PL)
# -----------------------------------------------------------


# -----------------------------------------------------------
# Binary (True/False) response helpers for V2
# -----------------------------------------------------------


def simulate_response_binary_probit(
    theta_true: float, item: Dict, rng: np.random.Generator | None = None
) -> int:
    """
    Binary response simulation under probit 2PL:
      y ~ Bernoulli(Φ(a*(theta-b))).
    """
    if rng is None:
        rng = np.random.default_rng()
    a, b = float(item["a"]), float(item["b"])
    p = p_2pl_probit(theta_true, a, b)
    return int(rng.random() < p)


def mle_theta_2pl_binary_probit(
    triplets,
    theta0: float = 0.0,
    lr: float = 0.3,
    iters: int = 60,
    eps: float = 1e-12,
) -> float:
    """
    Binary probit 2PL MLE via gradient ascent.
    triplets: list of (a, b, y) where y ∈ {0,1}.

    loglik grad wrt θ:
      d/dθ log L = (y - P) * (dP/dθ) / (P(1-P))
      P = Φ(z), z=a(θ-b), dP/dθ = a φ(z)
    """
    th = float(theta0)
    for _ in range(iters):
        grad = 0.0
        for a, b, y in triplets:
            a = float(a)
            b = float(b)
            y = int(y)
            z = a * (th - b)
            P = Phi(z)
            P = min(1.0 - eps, max(eps, P))
            dP_dtheta = a * phi_pdf(z)
            grad += (y - P) * (dP_dtheta / (P * (1.0 - P)))
        grad /= max(1, len(triplets))
        th += lr * grad
        th = max(-4.0, min(4.0, th))
    return th


def estimate_theta_from_binary_responses_probit(
    responses: List[int],
    items_used: List[Dict],
    theta0: float = 0.0,
    lr: float = 0.3,
    iters: int = 60,
) -> float:
    """
    Estimate theta from binary responses (0/1) under probit.
    Applies reverse scoring: if reverse=True, y := 1 - y.
    """
    triplets = []
    for it, r in zip(items_used, responses):
        y = int(r)
        if bool(it.get("reverse", False)):
            y = 1 - y
        triplets.append((float(it["a"]), float(it["b"]), y))
    return float(
        mle_theta_2pl_binary_probit(triplets, theta0=theta0, lr=lr, iters=iters)
    )


def compute_se_probit(theta_hat: float, items_used: List[Dict]) -> float:
    """
    SE under probit Fisher information:
      SE = 1 / sqrt(sum_i I_i(θ_hat))
    """
    info_sum = 0.0
    for it in items_used:
        info_sum += fisher_info_2pl_probit(theta_hat, float(it["a"]), float(it["b"]))
    if info_sum <= 1e-12:
        return float("inf")
    return 1.0 / np.sqrt(info_sum)


def simulate_response_binary(
    theta_true: float, item: Dict, rng: np.random.Generator | None = None
) -> int:
    """
    Simulate a binary (0/1) response under 2PL:
      y ~ Bernoulli(sigmoid(a*(theta-b))).
    """
    if rng is None:
        rng = np.random.default_rng()
    a, b = float(item["a"]), float(item["b"])
    p = p_2pl(theta_true, a, b)
    return int(rng.random() < p)


def mle_theta_2pl_binary(
    triplets,
    theta0: float = 0.0,
    lr: float = 0.5,
    iters: int = 50,
) -> float:
    """
    Binary 2PL MLE via gradient ascent.
    triplets: list of (a, b, y) where y ∈ {0,1}.
    """
    th = float(theta0)
    for _ in range(iters):
        grad = 0.0
        for a, b, y in triplets:
            a = float(a)
            b = float(b)
            y = int(y)
            p = p_2pl(th, a, b)
            grad += (y - p) * a
        grad /= max(1, len(triplets))
        th += lr * grad
        th = max(-4.0, min(4.0, th))
    return th


def estimate_theta_from_binary_responses(
    responses: List[int],
    items_used: List[Dict],
    theta0: float = 0.0,
    lr: float = 0.5,
    iters: int = 50,
) -> float:
    """
    Estimate theta from binary responses (0/1).
    Applies reverse scoring: if reverse=True, y := 1 - y.
    """
    triplets = []
    for it, r in zip(items_used, responses):
        y = int(r)
        if bool(it.get("reverse", False)):
            y = 1 - y
        triplets.append((float(it["a"]), float(it["b"]), y))
    return float(mle_theta_2pl_binary(triplets, theta0=theta0, lr=lr, iters=iters))


def simulate_response_deterministic(theta_true: float, item: Dict) -> int:
    a, b = item["a"], item["b"]
    p = p_2pl(theta_true, a, b)
    return prob_to_likert4(p)
