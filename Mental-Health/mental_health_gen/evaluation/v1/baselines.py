# baselines.py
# mental_health_gen/evaluation/v1/baselines.py

from typing import Dict, List, Optional

import numpy as np

from mental_health_gen.evaluation.v1.utils_simulation import (
    compute_se,
    estimate_theta_from_binary_responses,
    simulate_response_binary,
)


def run_baseline1(
    theta_true: float, items: List[Dict], rng: Optional[np.random.Generator] = None
) -> Dict:
    if rng is None:
        rng = np.random.default_rng()

    responses = [simulate_response_binary(theta_true, it, rng=rng) for it in items]
    theta_hat = estimate_theta_from_binary_responses(responses, items, theta0=0.0)
    se = compute_se(theta_hat, items)

    return {
        "theta_true": theta_true,
        "theta_hat": theta_hat,
        "n_items": len(items),
        "final_se": se,
        "responses": responses,
    }
