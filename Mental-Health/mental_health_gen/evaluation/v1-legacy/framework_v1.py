# code/experiments/CESD/framework_v1.py

from typing import Dict, List

from utils_simulation import (
    compute_se,
    estimate_theta_from_responses,
    fisher_info_2pl,
    simulate_response,
)


def select_most_informative_item(
    theta_hat: float,
    remaining_items: List[Dict],
) -> int:
    """
    Same rule as Baseline 2:
    pick the item with highest Fisher information at current θ_hat.
    """
    best_idx = 0
    best_info = -1.0
    for idx, it in enumerate(remaining_items):
        info = fisher_info_2pl(theta_hat, it["a"], it["b"])
        if info > best_info:
            best_info = info
            best_idx = idx
    return best_idx


def run_framework_v1(
    theta_true: float,
    items: List[Dict],
    se_threshold: float = 0.45,
    max_items: int = 20,
) -> Dict:
    """
    Framework v1:
    - CAT on extended / generated depression item bank (e.g., 80 items).
    - Same CAT logic as Baseline 2, but with larger item bank (and
      potentially more informative items).
    """
    remaining = list(items)
    used_items: List[Dict] = []
    responses: List[int] = []
    theta_hat = 0.0

    theta_path = []
    se_path = []

    step = 0
    while step < max_items and remaining:
        idx = select_most_informative_item(theta_hat, remaining)
        item = remaining.pop(idx)
        used_items.append(item)

        r = simulate_response(theta_true, item)
        responses.append(r)

        theta_hat = estimate_theta_from_responses(
            responses, used_items, theta0=theta_hat
        )

        se = compute_se(theta_hat, used_items)
        theta_path.append(theta_hat)
        se_path.append(se)

        step += 1
        if se <= se_threshold:
            break

    info_sum = 0.0
    for it in used_items:
        info_sum += fisher_info_2pl(theta_hat, it["a"], it["b"])
    avg_info = info_sum / max(1, len(used_items))

    return {
        "theta_true": theta_true,
        "theta_hat": theta_hat,
        "n_items": len(used_items),
        "final_se": se_path[-1] if se_path else float("inf"),
        "theta_path": theta_path,
        "se_path": se_path,
        "avg_info": avg_info,
    }
