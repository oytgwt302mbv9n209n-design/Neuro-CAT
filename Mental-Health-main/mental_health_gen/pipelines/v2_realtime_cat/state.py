# mental_health_gen/pipelines/v2_realtime_cat/state.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from typing_extensions import NotRequired, Required, TypedDict


class CATState(TypedDict, total=False):
    # --- required (always present in v2 pipeline) ---
    target: Required[Dict[str, Any]]

    # --- running stats ---
    theta_true: NotRequired[float]  # simulation only
    theta_hat: NotRequired[float]
    se: NotRequired[float]
    step: NotRequired[int]
    done: NotRequired[bool]
    reason: NotRequired[str]
    fisher_infos: NotRequired[List[float]]
    _cache: Dict[str, Any]

    # --- config ---
    seed: NotRequired[int]
    strategy: NotRequired[str]
    strategy_kwargs: NotRequired[Dict[str, Any]]
    se_threshold: NotRequired[float]
    max_steps: NotRequired[int]
    gen_output_irt: NotRequired[bool]

    # --- io buffers ---
    generated_items: NotRequired[List[Dict[str, Any]]]
    calibrated_items: NotRequired[List[Dict[str, Any]]]

    selected_item: NotRequired[Dict[str, Any]]
    last_response: NotRequired[int]
    responses: NotRequired[List[Dict[str, Any]]]

    # --- caching / misc ---
    patients: NotRequired[List[Dict[str, Any]]]  # cache patient profiles here
    logs: NotRequired[List[str]]
    personas: NotRequired[Dict[str, Any]]
    model_path: NotRequired[Optional[str]]

    
