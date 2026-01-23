# calibration_node.py
from __future__ import annotations

from typing import Any, Dict, List

from ..state import CATState


def calibration_node(state: CATState) -> CATState:
    """
    Minimal calibration node for making the graph runnable.

    If generation output includes irt.a/b (output_irt=True),
    we pass them through as 'calibrated_items'.

    Later: replace with your real persona-sim + 2PL fitting call.
    """
    generated: List[Dict[str, Any]] = state.get("generated_items", []) or []
    if not generated:
        state["done"] = True
        state["reason"] = "no_generated_items"
        state["calibrated_items"] = []
        return state

    calibrated: List[Dict[str, Any]] = []
    for it in generated:
        # normalize ids
        item_id = it.get("item_id") or it.get("id")
        text = it.get("text") or it.get("content")

        # prefer explicit irt dict
        irt = it.get("irt") or {}
        a = irt.get("a", None)
        b = irt.get("b", None)

        # If generation does not expose a/b, we can't do CAT selection yet.
        if a is None or b is None:
            continue

        calibrated.append(
            {
                "item_id": item_id,
                "id": item_id,  # so evaluation_node can find something
                "text": text,
                "dimension": it.get(
                    "dimension", state.get("target", {}).get("scale", "depression")
                ),
                "reverse": bool(it.get("reverse", False)),
                "irt": {"model": "2PL", "a": float(a), "b": float(b)},
            }
        )

    if not calibrated:
        state["done"] = True
        state["reason"] = "no_items_with_ab"
        state["calibrated_items"] = []
        return state

    state["calibrated_items"] = calibrated
    return state
