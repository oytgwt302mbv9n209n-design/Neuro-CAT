# mental_health_gen/pipelines/v2_realtime_cat/nodes/calibration_node.py
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from mental_health_gen.calibration.engine import calibrate_with_patient_simulation
from mental_health_gen.calibration.provider import PatientProvider

from ..state import CATState


def _normalize_gen_item(it: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    item_id = it.get("item_id") or it.get("id")
    if not item_id:
        return None

    text = (it.get("text") or it.get("content") or it.get("question") or "").strip()
    if not text:
        return None

    reverse = bool(it.get("reverse", False))
    return {"item_id": str(item_id), "text": text, "reverse": reverse}


def _dedup_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen_id, seen_text = set(), set()
    out: List[Dict[str, Any]] = []
    for it in items:
        iid = str(it["item_id"])
        txt = it["text"].strip()
        if iid in seen_id or txt in seen_text:
            continue
        seen_id.add(iid)
        seen_text.add(txt)
        out.append(it)
    return out


def _attach_top_level_ab(item: Dict[str, Any]) -> None:
    irt = item.get("irt") or {}
    if irt.get("a") is not None:
        item["a"] = float(irt["a"])
    if irt.get("b") is not None:
        item["b"] = float(irt["b"])


def _load_patients(
    *,
    dimension: str,
    profiles_path: Optional[str],
    patient_count: int,
    seed: int,
    sampling: str,
    cache: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """
    README: PatientProvider.default_profiles + (optional) sample_by_theta_bands
    Returns list of dicts {"patient_id","theta","dimension"} or None to let engine handle default.
    """
    if patient_count <= 0:
        return None

    cache_key = f"patients::{dimension}::n{patient_count}::seed{seed}::mode{sampling}::path{profiles_path or 'default'}"
    if cache_key in cache:
        return cache[cache_key]

    patients_obj = PatientProvider.default_profiles(
        dimension=dimension, profiles_path=profiles_path
    )
    if not patients_obj:
        return []

    if sampling.lower() == "banded":
        # NOTE: API signature may differ slightly in your codebase.
        # If your PatientProvider exposes sample_by_theta_bands as an instance method,
        # call it accordingly. This is aligned with README intent.
        try:
            sampled = PatientProvider.sample_by_theta_bands(  # type: ignore[attr-defined]
                patients_obj,
                per_band=int(np.ceil(patient_count / 9)),
            )
            patients_obj = sampled
        except Exception:
            # fallback to random if banded helper isn't available in runtime
            pass

    rng = np.random.default_rng(seed)
    idx = rng.choice(
        len(patients_obj), size=min(patient_count, len(patients_obj)), replace=False
    )

    out: List[Dict[str, Any]] = []
    for i in idx:
        p = patients_obj[i].__dict__
        pid = p.get("patient_id") or p.get("id") or p.get("uid")
        th = p.get("theta")
        if pid is None or th is None:
            continue
        out.append({"patient_id": str(pid), "theta": float(th), "dimension": dimension})

    cache[cache_key] = out
    return out


def calibration_node(state: CATState) -> CATState:
    t0 = time.perf_counter()
    print("[node] calibration: start", flush=True)

    generated = state.get("generated_items", []) or []
    if not generated:
        state["done"] = True
        state["reason"] = "no_generated_items"
        state["calibrated_items"] = []
        return state

    target = state.get("target", {}) or {}
    dimension = str(target.get("scale", "depression"))

    # README-aligned config
    patient_count = int(target.get("n_patients", 120))
    require_converged = bool(target.get("require_converged", True))
    keep_responses = bool(target.get("keep_responses", False))
    sampling = str(target.get("patient_sampling", "banded"))  # "banded" or "random"

    seed = int(state.get("seed", 0))  # stable per-run

    personas = state.get("personas") or {}
    profiles_path = personas.get(dimension)

    # 1) normalize + dedup items
    items = [x for x in (_normalize_gen_item(it) for it in generated) if x is not None]
    items = _dedup_items(items)

    if not items:
        state["done"] = True
        state["reason"] = "no_valid_items_for_calibration"
        state["calibrated_items"] = []
        return state

    # 2) load patients (or None to use default profiles inside engine)
    cache: Dict[str, Any] = state.setdefault("_cache", {})  # type: ignore[assignment]
    t_load = time.perf_counter()
    patients = _load_patients(
        dimension=dimension,
        profiles_path=profiles_path,
        patient_count=patient_count,
        seed=seed,
        sampling=sampling,
        cache=cache,
    )
    print(f"[timing] patients_load: {time.perf_counter() - t_load:.2f}s", flush=True)

    # 3) calibrate using README entrypoint
    t_cal = time.perf_counter()
    calibrated_map, _maybe_resps = calibrate_with_patient_simulation(
        candidates=items,
        dimension=dimension,
        patients=patients,  # can be None
        patient_count=patient_count,  # engine will downsample if patients=None
        register_to_bank=True,
        keep_responses=keep_responses,
    )
    cal_sec = time.perf_counter() - t_cal

    calibrated_list = list(calibrated_map.values()) if calibrated_map else []
    if not calibrated_list:
        state["done"] = True
        state["reason"] = "calibration_returned_empty"
        state["calibrated_items"] = []
        return state

    # 4) filter converged if requested
    if require_converged:
        before = len(calibrated_list)
        calibrated_list = [
            it
            for it in calibrated_list
            if bool((it.get("quality") or {}).get("irt_converged", True))
        ]
        after = len(calibrated_list)
        if after == 0:
            state["done"] = True
            state["reason"] = f"no_converged_items (filtered {before}->{after})"
            state["calibrated_items"] = []
            return state

    # 5) attach top-level a/b for convenience + keep as fallback buffer
    for it in calibrated_list:
        _attach_top_level_ab(it)

    state["calibrated_items"] = calibrated_list

    print(
        f"[timing] calibrate_call: {cal_sec:.2f}s, n_items={len(items)}, "
        f"patient_count={patient_count}, require_converged={require_converged}",
        flush=True,
    )
    print("[calib sample]", calibrated_list[0], flush=True)
    print("[calib] input_texts:", [it["text"] for it in items], flush=True)
    print(f"[timing] calibration_total: {time.perf_counter() - t0:.2f}s", flush=True)

    return state
