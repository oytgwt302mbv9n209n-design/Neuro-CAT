# mental_health_gen/pipelines/v2_realtime_cat/nodes/stopping_node.py
from __future__ import annotations

from math import isfinite

from ..state import CATState


def stopping_node(state: CATState) -> CATState:
    step = int(state.get("step", 0))
    se = float(state.get("se", 999.0))
    theta_hat = float(state.get("theta_hat", 0.0))

    se_threshold = float(state.get("se_threshold", 0.35))
    max_steps = int(state.get("max_steps", 20))

    responses = state.get("responses", []) or []

    # Safety 1) invalid numbers
    if not isfinite(se) or not isfinite(theta_hat):
        state["done"] = True
        state["reason"] = "invalid_theta_or_se"
        return state

    # Safety 2) step progressed but no responses (should not happen)
    if step > 0 and len(responses) == 0:
        state["done"] = True
        state["reason"] = "step_without_responses"
        return state

    # Main rule) precision reached
    if se <= se_threshold:
        state["done"] = True
        state["reason"] = "se_threshold_reached"
        return state

    # Max length
    if step >= max_steps:
        state["done"] = True
        state["reason"] = "max_steps_reached"
        return state

    # Continue
    state["done"] = False
    state["reason"] = "continue"
    return state
