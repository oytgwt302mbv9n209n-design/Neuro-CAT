# mental_health_gen/pipelines/v2_realtime_cat/nodes/generation_node.py
from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from ..state import CATState

B_MIN, B_MAX = -4.0, 4.0
_EPS = 1e-6


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(np.clip(float(x), lo, hi))


def _normalize_gen_output(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for it in items or []:
        if not isinstance(it, dict):
            continue

        item_id = it.get("item_id") or it.get("id")
        text = (it.get("text") or it.get("content") or it.get("question") or "").strip()
        if not item_id or not text:
            continue

        it2 = dict(it)
        it2["item_id"] = str(item_id)
        it2["id"] = str(item_id)
        it2["text"] = text
        it2["reverse"] = bool(it2.get("reverse", False))
        out.append(it2)

    seen_id, seen_text = set(), set()
    dedup: List[Dict[str, Any]] = []
    for it in out:
        if it["item_id"] in seen_id:
            continue
        if it["text"] in seen_text:
            continue
        seen_id.add(it["item_id"])
        seen_text.add(it["text"])
        dedup.append(it)

    return dedup


def _build_cat_request(state: CATState) -> Dict[str, Any]:
    target = state.get("target", {}) or {}
    theta_hat = float(state.get("theta_hat", 0.0))

    scale = str(target.get("scale", "depression"))

    b_center = float(theta_hat)
    b_width = float(target.get("b_width", 0.4))
    b_floor = float(target.get("b_floor", -2.0))

    bc = _clamp(b_center, B_MIN + _EPS, B_MAX - _EPS)
    bw = float(max(1e-3, b_width))

    lo = max(B_MIN + _EPS, bc - bw)
    hi = min(B_MAX - _EPS, bc + bw)

    lo = max(lo, b_floor + _EPS)

    if hi - lo < 1e-3:
        mid = _clamp(bc, max(B_MIN + 2e-3, b_floor + 2e-3), B_MAX - 2e-3)
        lo, hi = mid - 1e-3, mid + 1e-3

    a_min = float(target.get("a_min", 1.0))
    a_max = float(target.get("a_max", 5.0))

    print(
        f"[dbg] theta_hat={theta_hat:.4f} b_center={b_center:.4f} "
        f"b_width={b_width:.4f} b_floor={b_floor:.4f} "
        f"range=[{lo:.4f},{hi:.4f}]",
        flush=True,
    )

    return {
        "dimension": scale,
        "requested_a_range": [a_min, a_max],
        "requested_b_range": [float(lo), float(hi)],
        "theta_hat": float(theta_hat),
        "requested_b_range_clamped": [float(lo), float(hi)],
        "b_floor": float(b_floor),
    }


def generation_node(state: CATState) -> CATState:
    t0 = time.perf_counter()

    target = state.get("target", {}) or {}
    cat_request = _build_cat_request(state)

    from mental_health_gen.generation.runtime import generate_from_cat_request

    output_irt = bool(state.get("gen_output_irt", True))
    calibrated_bank_path = target.get("calibrated_bank_path")

    # reproducibility: stable per step
    seed = int(state.get("seed", 0)) + int(state.get("step", 0))

    use_semantic_filter = bool(target.get("use_semantic_filter", True))
    quality_threshold = float(target.get("quality_threshold", 0.45))
    min_kept = int(target.get("min_kept", 2))
    verbose = bool(target.get("gen_verbose", False))

    # (1) 어떤 calibrated 파일/seen 파일을 쓰는지 로그
    print(f"[gen] calibrated_bank_path: {calibrated_bank_path}", flush=True)

    def _call_gen(*, use_filter: bool, min_keep: int) -> List[Dict[str, Any]]:
        kwargs: Dict[str, Any] = dict(
            cat_request=cat_request,
            output_irt=output_irt,
            use_semantic_filter=use_filter,
            quality_threshold=quality_threshold,
            min_kept=min_keep,
            verbose=verbose,
            seed=seed,
        )
        if calibrated_bank_path:
            kwargs["calibrated_bank_path"] = calibrated_bank_path

        return generate_from_cat_request(**kwargs)

    try:
        candidates = _call_gen(use_filter=use_semantic_filter, min_keep=min_kept)
        candidates_norm = _normalize_gen_output(candidates)
    except Exception as e:
        print(f"[gen] primary failed: {type(e).__name__}: {e}", flush=True)
        candidates = _call_gen(use_filter=False, min_keep=1)
        candidates_norm = _normalize_gen_output(candidates)

    state["generated_items"] = candidates_norm

    scale = cat_request["dimension"]
    texts = [c.get("text", "") for c in candidates_norm]
    print(
        f"[node] generation: scale={scale} "
        f"a_range={cat_request['requested_a_range']} "
        f"b_range={cat_request['requested_b_range_clamped']} "
        f"b_floor={cat_request.get('b_floor')}",
        flush=True,
    )
    print(
        f"[gen] kept={len(candidates_norm)} uniq_texts={len(set(texts))}/{len(texts)} "
        f"semantic_filter={use_semantic_filter} thr={quality_threshold}",
        flush=True,
    )
    if candidates_norm:
        print("[gen] sample keys:", list(candidates_norm[0].keys()), flush=True)
        print("[gen] sample irt:", candidates_norm[0].get("irt"), flush=True)

    print(f"[timing] generation_total: {time.perf_counter() - t0:.2f}s", flush=True)
    return state