# cat_core.py
# mental_health_gen/evaluation/v1/cat_core.py

from typing import Dict, List, Optional

import numpy as np

from mental_health_gen.evaluation.v1.utils_simulation import (
    compute_se_probit as compute_se,
)
from mental_health_gen.evaluation.v1.utils_simulation import (
    estimate_theta_from_binary_responses_probit as estimate_theta_from_binary_responses,
)
from mental_health_gen.evaluation.v1.utils_simulation import (
    fisher_info_2pl_probit as fisher_info_2pl,
)
from mental_health_gen.evaluation.v1.utils_simulation import (
    simulate_response_binary_probit as simulate_response_binary,
)

# from mental_health_gen.evaluation.v1.utils_simulation import (
#     compute_se_probit as compute_se,
#     estimate_theta_from_binary_responses_probit as estimate_theta_from_binary_responses,
#     fisher_info_2pl_probit as fisher_info_2pl,
#     simulate_response_binary_probit as simulate_response_binary,
# )


# -----------------------------
# Item selection strategies
# -----------------------------


def select_item_mfi(theta_hat: float, remaining_items: List[Dict]) -> int:
    """
    Maximum Fisher Information (MFI):
    pick the index of the item with highest Fisher information at θ_hat.
    """
    best_idx = 0
    best_info = -1.0
    for idx, it in enumerate(remaining_items):
        info = fisher_info_2pl(theta_hat, it["a"], it["b"])
        if info > best_info:
            best_info = info
            best_idx = idx
    return best_idx


def select_item_randomesque(
    theta_hat: float,
    remaining_items: List[Dict],
    top_k: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    Randomesque selection:
    - Compute Fisher info for all remaining items at θ_hat.
    - Take top_k items by info.
    - Randomly pick 1 among them.
    """
    if not remaining_items:
        return 0

    if rng is None:
        rng = np.random.default_rng()

    infos = [
        (idx, fisher_info_2pl(theta_hat, it["a"], it["b"]))
        for idx, it in enumerate(remaining_items)
    ]
    # sort by info descending
    infos.sort(key=lambda x: x[1], reverse=True)

    k = min(top_k, len(infos))
    candidate_indices = [idx for idx, _ in infos[:k]]
    # choose random index among candidates
    choice_pos = rng.integers(0, k)
    return candidate_indices[choice_pos]


def _assign_strata_by_a(items: List[Dict], n_strata: int) -> None:
    """
    In-place: assign 'stratum' field to each item based on its a-value.
    Items with smaller a go to lower strata; larger a go to higher strata.
    """
    if n_strata <= 1 or not items:
        for it in items:
            it["stratum"] = 0
        return

    # sort indices by a-value
    sorted_indices = sorted(range(len(items)), key=lambda i: items[i]["a"])
    n = len(items)
    # approximate equal-sized blocks
    block_size = max(1, n // n_strata)

    for stratum_id in range(n_strata):
        start = stratum_id * block_size
        end = (stratum_id + 1) * block_size
        for idx in sorted_indices[start:end]:
            items[idx]["stratum"] = stratum_id

    # any leftover items go to last stratum
    for idx in sorted_indices[n_strata * block_size :]:
        items[idx]["stratum"] = n_strata - 1


def _best_mfi_index(theta_hat: float, items: List[Dict]) -> tuple[int, float]:
    """Return (best_idx, best_info) under global MFI."""
    if not items:
        return 0, -1.0
    best_idx = 0
    best_info = -1.0
    for idx, it in enumerate(items):
        info = fisher_info_2pl(theta_hat, it["a"], it["b"])
        if info > best_info:
            best_info = info
            best_idx = idx
    return best_idx, best_info


def _compute_astrat_stage(
    step: int,
    *,
    n_strata: int,
    max_items: int,
    stage_len: int,
    denom_cap: int,
) -> int:
    """
    Stopping-aware stage schedule.
    - If stage_len > 0: stage = step // stage_len
    - Else: denom = min(max_items, denom_cap) and stage = (step*n_strata)//denom
    """
    if n_strata <= 1:
        return 0
    if stage_len and stage_len > 0:
        return min(step // stage_len, n_strata - 1)
    denom = min(int(max_items), max(1, int(denom_cap)))
    return min((int(step) * int(n_strata)) // max(1, denom), n_strata - 1)


def select_item_astrat_mfi(
    theta_hat: float,
    remaining_items: List[Dict],
    step: int,
    max_items: int,
    n_strata: int = 4,
    stage_len: int = 10,  # <- 10 ( stratum 10)
    denom_cap: int = 100,  # <- stage_len=0
    warmup: int = 5,  # <- first 5 items global MFI
    min_info_ratio: float = 0.2,  # <- stratum이 global fallback
    min_info_abs: float = 1e-8,  # <- info fallback
) -> int:
    """
    A-stratified MFI (stopping-aware):
    - Warmup: first 'warmup' items use global MFI to stabilize theta_hat.
    - Stage schedule: use stage_len (preferred) or denom_cap-capped schedule.
    - Info-gated fallback: if best info in current stratum is too small, fallback to global MFI.

    This avoids the "stuck in stratum 0 for k=500" issue under SE-based early stopping.
    """
    if not remaining_items:
        return 0

    if max_items <= 0:
        return select_item_mfi(theta_hat, remaining_items)

    # 0) Warm-up: global MFI for early stabilization
    if warmup and step < warmup:
        return select_item_mfi(theta_hat, remaining_items)

    # 1) Choose stage (stratum) in a stopping-aware way
    stage = _compute_astrat_stage(
        step,
        n_strata=int(n_strata),
        max_items=int(max_items),
        stage_len=int(stage_len),
        denom_cap=int(denom_cap),
    )

    # 2) Candidates in this stratum
    candidates = [
        (idx, it)
        for idx, it in enumerate(remaining_items)
        if it.get("stratum", 0) == stage
    ]

    if not candidates:
        return select_item_mfi(theta_hat, remaining_items)

    # 3) Best within-stratum (MFI)
    best_idx_local = candidates[0][0]
    best_info = -1.0
    for local_idx, it in candidates:
        info = fisher_info_2pl(theta_hat, it["a"], it["b"])
        if info > best_info:
            best_info = info
            best_idx_local = local_idx

    # 4) Info-gated fallback to global MFI
    global_idx, global_best = _best_mfi_index(theta_hat, remaining_items)
    if global_best > 0:
        if best_info < float(min_info_abs) or best_info < float(min_info_ratio) * float(
            global_best
        ):
            return global_idx

    return best_idx_local


def select_next_item(
    theta_hat: float,
    remaining_items: List[Dict],
    step: int,
    strategy: str = "MFI",
    rng: Optional[np.random.Generator] = None,
    strategy_kwargs: Optional[Dict] = None,
    max_items: int = 20,
) -> int:
    """
    Unified dispatcher for item selection.

    strategy:
      - "MFI"
      - "RANDOMESQUE"
      - "ASTRAT_MFI"

    strategy_kwargs:
      - for RANDOMESQUE: { "top_k": int }
      - for ASTRAT_MFI: { "n_strata": int }
    """
    if strategy_kwargs is None:
        strategy_kwargs = {}

    if strategy.upper() == "MFI":
        return select_item_mfi(theta_hat, remaining_items)

    if strategy.upper() == "RANDOMESQUE":
        top_k = int(strategy_kwargs.get("top_k", 3))
        return select_item_randomesque(theta_hat, remaining_items, top_k=top_k, rng=rng)

    if strategy.upper() == "ASTRAT_MFI":
        n_strata = int(strategy_kwargs.get("n_strata", 4))
        stage_len = int(strategy_kwargs.get("stage_len", 10))
        denom_cap = int(strategy_kwargs.get("denom_cap", 100))
        warmup = int(strategy_kwargs.get("warmup", 5))
        min_info_ratio = float(strategy_kwargs.get("min_info_ratio", 0.2))
        min_info_abs = float(strategy_kwargs.get("min_info_abs", 1e-8))

        return select_item_astrat_mfi(
            theta_hat,
            remaining_items,
            step=step,
            max_items=max_items,
            n_strata=n_strata,
            stage_len=stage_len,
            denom_cap=denom_cap,
            warmup=warmup,
            min_info_ratio=min_info_ratio,
            min_info_abs=min_info_abs,
        )

    # default fallback
    return select_item_mfi(theta_hat, remaining_items)


# -----------------------------
# Generic CAT runner
# -----------------------------


def run_cat(
    theta_true: float,
    items: List[Dict],
    se_threshold: float = 0.45,
    max_items: int = 20,
    strategy: str = "MFI",
    strategy_kwargs: Optional[Dict] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Generic CAT engine:

    - items: item bank with at least 'a' and 'b'.
    - theta_true: ground-truth trait for this virtual subject.
    - strategy: item selection rule ("MFI", "RANDOMESQUE", "ASTRAT_MFI", ...).

    Returns a dict with:
      - theta_true
      - theta_hat
      - n_items
      - final_se
      - theta_path
      - se_path
      - avg_info
    """
    if rng is None:
        rng = np.random.default_rng()

    if strategy_kwargs is None:
        strategy_kwargs = {}

    import copy

    remaining = [copy.deepcopy(it) for it in items]

    # For a-stratified, assign strata once at the beginning
    if strategy.upper() == "ASTRAT_MFI":
        n_strata = int(strategy_kwargs.get("n_strata", 4))
        _assign_strata_by_a(remaining, n_strata=n_strata)

    used_items: List[Dict] = []
    responses: List[int] = []
    theta_hat = 0.0

    theta_path: List[float] = []
    se_path: List[float] = []

    step = 0
    while step < max_items and remaining:
        # 1) Item selection
        idx = select_next_item(
            theta_hat=theta_hat,
            remaining_items=remaining,
            step=step,
            strategy=strategy,
            rng=rng,
            strategy_kwargs=strategy_kwargs,
            max_items=max_items,
        )
        item = remaining.pop(idx)
        used_items.append(item)

        # 2) Response simulation
        r = simulate_response_binary(theta_true, item, rng=rng)
        responses.append(r)

        # 3) θ update
        theta_hat = estimate_theta_from_binary_responses(
            responses, used_items, theta0=theta_hat
        )

        # 4) SE and stopping
        se = compute_se(theta_hat, used_items)
        theta_path.append(theta_hat)
        se_path.append(se)

        step += 1
        if se <= se_threshold:
            break

    # 5) Average Fisher information at final θ_hat
    info_sum = 0.0
    for it in used_items:
        info_sum += fisher_info_2pl(theta_hat, it["a"], it["b"])
    avg_info = info_sum / max(1, len(used_items))

    return {
        "theta_true": theta_true,
        "theta_hat": float(theta_hat),
        "n_items": len(used_items),
        "final_se": se_path[-1] if se_path else float("inf"),
        "theta_path": theta_path,
        "se_path": se_path,
        "avg_info": float(avg_info),
    }
