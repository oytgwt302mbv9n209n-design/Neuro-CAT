# code/experiments/CESD/baseline1_original.py

from typing import Dict, List

from utils_simulation import (
    compute_se,
    compute_total_score,
    estimate_theta_from_responses,
    simulate_response,
)


def run_baseline1(theta_true: float, items: List[Dict]) -> Dict:
    """
    Baseline 1: Original full survey (no adaptivity).
    - Administer ALL items.
    - Simulate Likert responses from θ_true.
    - Estimate θ_hat using all responses.
    - Compute SE at θ_hat using all items.
    """
    responses = [simulate_response(theta_true, it) for it in items]
    theta_hat = estimate_theta_from_responses(responses, items, theta0=0.0)
    se = compute_se(theta_hat, items)
    total_score = compute_total_score(responses, items)

    return {
        "theta_true": theta_true,
        "theta_hat": theta_hat,
        "n_items": len(items),
        "final_se": se,
        "responses": responses,
        "total_score": total_score,
    }
