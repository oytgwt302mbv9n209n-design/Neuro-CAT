# mental_health_gen/pipelines/v2_realtime_cat/nodes/evaluation_node.py
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from mental_health_gen.calibration.itemprovider import cat_get_candidate_items
from mental_health_gen.evaluation.v1.utils_simulation import (
    compute_se,
    estimate_theta_from_binary_responses,
    fisher_info_2pl,
)

from ..state import CATState

B_MIN, B_MAX = -4.0, 4.0
_EPS = 1e-6


def _clamp_target_to_irt_range(b_center: float, b_width: float) -> tuple[float, float]:
    bc = float(np.clip(b_center, B_MIN + _EPS, B_MAX - _EPS))
    bw = float(b_width)

    max_bw = min(bw, bc - (B_MIN + _EPS), (B_MAX - _EPS) - bc)
    max_bw = max(0.0, float(max_bw))
    if max_bw < 1e-3:
        max_bw = 1e-3
    return bc, max_bw


def _ensure_item_id(item: Dict[str, Any]) -> Dict[str, Any]:
    if item.get("id") is not None:
        item["id"] = str(item["id"])
        return item
    if item.get("item_id") is not None:
        item["id"] = str(item["item_id"])
        return item

    text = str(item.get("text", item.get("question", "")))
    a = item.get("a", item.get("irt", {}).get("a", "na"))
    b = item.get("b", item.get("irt", {}).get("b", "na"))
    item["id"] = f"auto_{abs(hash((text, a, b))) % 10**9}"
    return item


def _normalize_ab(item: Dict[str, Any]) -> Dict[str, Any]:
    if "a" in item and "b" in item and item["a"] is not None and item["b"] is not None:
        item["a"] = float(item["a"])
        item["b"] = float(item["b"])
        return item

    irt = item.get("irt") or {}
    a = irt.get("a")
    b = irt.get("b")

    if a is None or b is None:
        raise ValueError(
            f"Missing IRT params a/b. item_id={item.get('id') or item.get('item_id')} "
            f"keys={list(item.keys())}, irt_keys={list(irt.keys())}"
        )

    item["a"] = float(a)
    item["b"] = float(b)
    return item


def _select_item(
    theta_hat: float,
    candidates: List[Dict[str, Any]],
    strategy: str,
    kwargs: Dict[str, Any],
    rng: np.random.Generator,
    used_ids: Optional[set] = None,
    step: int = 0,
    max_steps: int = 20,
) -> Dict[str, Any]:
    used_ids = used_ids or set()

    normalized: List[Dict[str, Any]] = []
    for it in candidates:
        it2 = _ensure_item_id(dict(it))
        it2 = _normalize_ab(it2)
        if it2["id"] in used_ids:
            continue
        normalized.append(it2)

    # If everything is used, fall back to original to avoid dead end
    if not normalized:
        normalized = [_normalize_ab(_ensure_item_id(dict(it))) for it in candidates]

    st = (strategy or "MFI").upper()

    if st == "MFI":
        return max(
            normalized, key=lambda it: fisher_info_2pl(theta_hat, it["a"], it["b"])
        )

    if st == "RANDOMESQUE":
        top_k = int(kwargs.get("top_k", 3))
        ranked = sorted(
            normalized,
            key=lambda it: fisher_info_2pl(theta_hat, it["a"], it["b"]),
            reverse=True,
        )
        ranked = ranked[: max(1, min(top_k, len(ranked)))]
        return ranked[int(rng.integers(0, len(ranked)))]

    if st == "ASTRAT_MFI":
        n_strata = int(kwargs.get("n_strata", 4))
        stage = min((step * n_strata) // max(1, max_steps), n_strata - 1)

        ranked_by_a = sorted(normalized, key=lambda it: it["a"])
        n = len(ranked_by_a)
        if n == 0:
            return normalized[0]

        block = max(1, int(np.ceil(n / n_strata)))
        start = stage * block
        end = min(n, (stage + 1) * block)
        stage_items = ranked_by_a[start:end]

        if len(stage_items) < 2:
            stage_items = ranked_by_a

        return max(
            stage_items, key=lambda it: fisher_info_2pl(theta_hat, it["a"], it["b"])
        )

    return normalized[0]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_patient_response_binary(
    item: Dict[str, Any],
    theta_true: float | None = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    rng = rng or np.random.default_rng()
    a, b = float(item["a"]), float(item["b"])
    theta = 0.0 if theta_true is None else float(theta_true)
    p = _sigmoid(a * (theta - b))
    return int(rng.random() < p)


def evaluation_node(state: CATState) -> CATState:
    t0 = time.perf_counter()

    theta_hat = float(state.get("theta_hat", 0.0))
    responses = list(state.get("responses", []))

    target = state.get("target", {}) or {}
    dimension = target.get("scale", "depression")

    # V2 is binary-only for now
    response_type = (
        target.get("response_type") or state.get("response_type") or "binary"
    ).lower()
    if response_type != "binary":
        raise ValueError(
            f"V2 currently supports binary only. Got response_type={response_type}"
        )

    # Config
    strategy = (state.get("strategy") or "MFI").upper()
    strategy_kwargs = state.get("strategy_kwargs", {}) or {}
    seed = int(state.get("seed", 0)) + int(state.get("step", 0))
    rng = np.random.default_rng(seed)

    # Used ids (prevent repeats)
    used_ids = set()
    for rec in responses:
        rid = rec.get("item_id")
        if rid is not None:
            used_ids.add(str(rid))

    # 0) Pull candidates from in-memory calibrated bank (README behavior)
    bank_limit = int(target.get("bank_limit", 300))  # how many to fetch from bank
    require_converged = bool(target.get("require_converged", True))

    bank_candidates = cat_get_candidate_items(
        dimension=dimension,
        limit=bank_limit,
        require_converged=require_converged,
    )

    # Fallback: if bank is empty (or not ready), use state buffer
    candidates = bank_candidates or (state.get("calibrated_items", []) or [])
    if not candidates:
        state["done"] = True
        state["reason"] = "no_calibrated_candidates"
        return state

    # 1) select one item
    step_now = int(state.get("step", 0))
    max_steps = int(state.get("max_steps", 20))

    selected = _select_item(
        theta_hat=theta_hat,
        candidates=candidates,
        strategy=strategy,
        kwargs=strategy_kwargs,
        rng=rng,
        used_ids=used_ids,
        step=step_now,
        max_steps=max_steps,
    )
    selected = _ensure_item_id(selected)
    selected = _normalize_ab(selected)
    state["selected_item"] = selected

    # logging fisher info at pre-update theta
    fi = float(fisher_info_2pl(theta_hat, float(selected["a"]), float(selected["b"])))
    fis = list(state.get("fisher_infos", []) or [])
    fis.append(fi)
    state["fisher_infos"] = fis

    # 2) response (simulation mode)
    theta_true = state.get("theta_true")  # optional for sim only
    r = _simulate_patient_response_binary(selected, theta_true=theta_true, rng=rng)
    state["last_response"] = int(r)

    # 3) append record
    responses.append(
        {
            "item_id": selected["id"],
            "response": int(r),
            "response_type": "binary",
            "a": float(selected["a"]),
            "b": float(selected["b"]),
            "reverse": bool(selected.get("reverse", False)),
        }
    )

    # 4) theta update + SE
    admin_items = [{"a": rec["a"], "b": rec["b"]} for rec in responses]

    # apply reverse at response level (so estimator doesn't need reverse flags)
    admin_resps = [
        (
            (1 - int(rec["response"]))
            if bool(rec.get("reverse", False))
            else int(rec["response"])
        )
        for rec in responses
    ]

    theta_hat_new = estimate_theta_from_binary_responses(
        admin_resps, admin_items, theta0=theta_hat
    )
    se_new = compute_se(theta_hat_new, admin_items)

    state["theta_hat"] = float(theta_hat_new)
    state["se"] = float(se_new)
    state["responses"] = responses
    state["step"] = int(state.get("step", 0)) + 1

    # 5) update target for next generation (clamp)
    k = int(target.get("k", 5))
    b_width = float(target.get("b_width", 0.7))
    a_min = float(target.get("a_min", 1.0))

    b_center_clamped, b_width_clamped = _clamp_target_to_irt_range(
        theta_hat_new, b_width
    )

    # Preserve existing target fields (like calibrated_bank_path) while updating the dynamic parts
    new_target = dict(target)
    new_target.update(
        {
            "scale": dimension,
            "response_type": "binary",
            "k": k,
            "b_center": float(b_center_clamped),
            "b_width": float(b_width_clamped),
            "a_min": a_min,
            "requested_b_range": [
                float(b_center_clamped - b_width_clamped),
                float(b_center_clamped + b_width_clamped),
            ],
        }
    )
    state["target"] = new_target

    print(
        f"[timing] evaluation: {time.perf_counter()-t0:.2f}s "
        f"(bank_n={len(bank_candidates)}, used={len(used_ids)})",
        flush=True,
    )
    return state
