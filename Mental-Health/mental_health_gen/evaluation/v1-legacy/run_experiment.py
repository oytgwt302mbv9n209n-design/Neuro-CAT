# code/experiments/CESD/run_experiment.py

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from baseline1_original import run_baseline1
from baseline2_adaptive import run_baseline2
from framework_v1 import run_framework_v1
from utils_simulation import load_item_bank, sample_theta

# Project root and plots directory
ROOT = Path(__file__).resolve().parents[3]
PLOTS_DIR = ROOT / "code" / "experiments" / "CESD" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_all(
    n_subjects: int = 500,
    # base_bank_path: str = "data/samples/CESD_with_a_b.json",
    # extended_bank_path: str = "data/items/Depression-Generated-GRM.json",
    base_bank_path: str = "mental_health_gen/data/MAS/Baseline2_before_cali.json",
    extended_bank_path: str = "mental_health_gen/data/MAS/Generated_depression2_before_cali.json",
    se_threshold: float = 0.45,
    max_items: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run Baseline 1 / Baseline 2 / Framework v1 on the same set of
    virtual patients and summarize:

    - Average number of items used
    - RMSE vs true θ
    - Correlation vs true θ
    - Average Fisher Information at final θ_hat (for adaptive methods)
    - ΔRMSE relative to Baseline 1

    Also generates 5 diagnostic plots and saves metrics to CSV.
    """

    # 1. Load item banks
    cesd_items = load_item_bank(base_bank_path)
    fw_items = load_item_bank(extended_bank_path)

    # 2. Sample true θ values for all virtual patients
    theta_true_list = sample_theta(n_subjects)

    # Per-subject summary records
    records: List[Dict] = []

    # For heatmaps: store trajectories for all subjects
    theta_paths_b2: List[List[float]] = []
    theta_paths_fw: List[List[float]] = []
    se_paths_b2: List[List[float]] = []
    se_paths_fw: List[List[float]] = []

    # Also keep first example paths for line plots
    example_paths: Dict = {}

    for idx, theta_true in enumerate(theta_true_list):
        # Baseline 1: full CES-D, fixed length
        r1 = run_baseline1(theta_true, cesd_items)

        # Baseline 2: adaptive CAT on CES-D item bank
        r2 = run_baseline2(
            theta_true,
            cesd_items,
            se_threshold=se_threshold,
            max_items=max_items,
        )

        # Framework v1: adaptive CAT on extended item bank
        r3 = run_framework_v1(
            theta_true,
            fw_items,
            se_threshold=se_threshold,
            max_items=max_items,
        )

        # Save trajectories for heatmaps
        theta_paths_b2.append(r2.get("theta_path", []))
        theta_paths_fw.append(r3.get("theta_path", []))
        se_paths_b2.append(r2.get("se_path", []))
        se_paths_fw.append(r3.get("se_path", []))

        # Save first subject’s paths for simple line plots
        if idx == 0:
            example_paths = {
                "theta_true": theta_true,
                "b2_theta_path": r2.get("theta_path", []),
                "b2_se_path": r2.get("se_path", []),
                "fw_theta_path": r3.get("theta_path", []),
                "fw_se_path": r3.get("se_path", []),
            }

        records.append(
            {
                "theta_true": theta_true,
                "theta_hat_b1": r1["theta_hat"],
                "theta_hat_b2": r2["theta_hat"],
                "theta_hat_fw": r3["theta_hat"],
                "n_items_b1": r1["n_items"],
                "n_items_b2": r2["n_items"],
                "n_items_fw": r3["n_items"],
                "final_se_b1": r1.get("final_se", math.nan),
                "final_se_b2": r2["final_se"],
                "final_se_fw": r3["final_se"],
                "avg_info_b2": r2["avg_info"],
                "avg_info_fw": r3["avg_info"],
            }
        )

    df_results = pd.DataFrame(records)

    # 3. Aggregate metrics
    summary = compute_summary_metrics(df_results)

    print(
        "\n====== SUMMARY RESULTS (Baseline 1 vs Baseline 2 vs Framework v1) ======\n"
    )
    print(summary)

    # 4. Save metrics CSV
    summary_path = PLOTS_DIR / "summary_metrics.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSummary saved to: {summary_path}\n")

    # 5. Generate plots
    make_plots(
        df_results=df_results,
        example_paths=example_paths,
        theta_paths_b2=theta_paths_b2,
        theta_paths_fw=theta_paths_fw,
        se_paths_b2=se_paths_b2,
        se_paths_fw=se_paths_fw,
        se_threshold=se_threshold,
    )

    return df_results, summary


def compute_summary_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute:
    - Avg #items
    - RMSE for each method
    - ΔRMSE vs Baseline 1
    - Correlation vs θ_true
    - Avg Fisher Info for adaptive methods
    """

    metrics: List[Dict] = []

    # Average items
    metrics.append(
        {"Metric": "Avg Items (Baseline 1)", "Value": df["n_items_b1"].mean()}
    )
    metrics.append(
        {"Metric": "Avg Items (Baseline 2)", "Value": df["n_items_b2"].mean()}
    )
    metrics.append(
        {"Metric": "Avg Items (Framework v1)", "Value": df["n_items_fw"].mean()}
    )

    # RMSE
    rmse_b1 = float(np.sqrt(((df["theta_hat_b1"] - df["theta_true"]) ** 2).mean()))
    rmse_b2 = float(np.sqrt(((df["theta_hat_b2"] - df["theta_true"]) ** 2).mean()))
    rmse_fw = float(np.sqrt(((df["theta_hat_fw"] - df["theta_true"]) ** 2).mean()))

    metrics.append({"Metric": "RMSE (Baseline 1)", "Value": rmse_b1})
    metrics.append({"Metric": "RMSE (Baseline 2)", "Value": rmse_b2})
    metrics.append({"Metric": "RMSE (Framework v1)", "Value": rmse_fw})

    # ΔRMSE vs Baseline 1
    metrics.append({"Metric": "ΔRMSE (B1 - B2)", "Value": rmse_b1 - rmse_b2})
    metrics.append({"Metric": "ΔRMSE (B1 - Framework v1)", "Value": rmse_b1 - rmse_fw})

    # Correlation
    corr_b1 = float(df["theta_hat_b1"].corr(df["theta_true"]))
    corr_b2 = float(df["theta_hat_b2"].corr(df["theta_true"]))
    corr_fw = float(df["theta_hat_fw"].corr(df["theta_true"]))

    metrics.append({"Metric": "Corr (Baseline 1)", "Value": corr_b1})
    metrics.append({"Metric": "Corr (Baseline 2)", "Value": corr_b2})
    metrics.append({"Metric": "Corr (Framework v1)", "Value": corr_fw})

    # Avg Fisher Info (adaptive methods only)
    metrics.append(
        {
            "Metric": "Avg Fisher Info (Baseline 2)",
            "Value": float(df["avg_info_b2"].mean()),
        }
    )
    metrics.append(
        {
            "Metric": "Avg Fisher Info (Framework v1)",
            "Value": float(df["avg_info_fw"].mean()),
        }
    )

    return pd.DataFrame(metrics)


# -----------------------------------------------------------
# Plot helpers (matplotlib only)
# -----------------------------------------------------------


def make_plots(
    df_results: pd.DataFrame,
    example_paths: Dict,
    theta_paths_b2: List[List[float]],
    theta_paths_fw: List[List[float]],
    se_paths_b2: List[List[float]],
    se_paths_fw: List[List[float]],
    se_threshold: float,
) -> None:
    """
    Generate 5 diagnostic plots:

    1) True vs Estimated θ (scatter)
    2) Histogram of #items used
    3) θ trajectory (example subject)
    4) SE trajectory (example subject)
    5) Final SE boxplot
    6) θ trajectory heatmap (Baseline 2 + Framework v1)
    7) SE trajectory heatmap (Baseline 2 + Framework v1)
    """

    # 1. θ_true vs θ_hat
    plt.figure()
    plt.scatter(
        df_results["theta_true"],
        df_results["theta_hat_b1"],
        alpha=0.4,
        label="Baseline 1",
    )
    plt.scatter(
        df_results["theta_true"],
        df_results["theta_hat_b2"],
        alpha=0.4,
        label="Baseline 2",
    )
    plt.scatter(
        df_results["theta_true"],
        df_results["theta_hat_fw"],
        alpha=0.4,
        label="Framework v1",
    )

    min_t = float(df_results["theta_true"].min())
    max_t = float(df_results["theta_true"].max())
    plt.plot([min_t, max_t], [min_t, max_t], linestyle="--", linewidth=1.0)

    plt.xlabel("True θ")
    plt.ylabel("Estimated θ")
    plt.title("True vs Estimated θ")
    plt.legend()
    path = PLOTS_DIR / "theta_true_vs_hat.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 2. Histogram of #items
    plt.figure()
    plt.hist(df_results["n_items_b1"], bins=10, alpha=0.5, label="Baseline 1")
    plt.hist(df_results["n_items_b2"], bins=10, alpha=0.5, label="Baseline 2")
    plt.hist(df_results["n_items_fw"], bins=10, alpha=0.5, label="Framework v1")
    plt.xlabel("# Items")
    plt.ylabel("Frequency")
    plt.title("Distribution of Number of Items Used")
    plt.legend()
    path = PLOTS_DIR / "hist_n_items.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # Example subject paths
    b2_theta_path = example_paths.get("b2_theta_path", [])
    fw_theta_path = example_paths.get("fw_theta_path", [])
    b2_se_path = example_paths.get("b2_se_path", [])
    fw_se_path = example_paths.get("fw_se_path", [])

    # 3. θ trajectory for one example subject
    plt.figure()
    if b2_theta_path:
        plt.plot(
            range(1, len(b2_theta_path) + 1),
            b2_theta_path,
            marker="o",
            label="Baseline 2",
        )
    if fw_theta_path:
        plt.plot(
            range(1, len(fw_theta_path) + 1),
            fw_theta_path,
            marker="x",
            label="Framework v1",
        )
    plt.xlabel("Item index (adaptive)")
    plt.ylabel("Estimated θ")
    plt.title("θ Trajectory (example subject)")
    plt.legend()
    path = PLOTS_DIR / "theta_trajectory_example.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 4. SE trajectory for one example subject
    plt.figure()
    if b2_se_path:
        plt.plot(
            range(1, len(b2_se_path) + 1),
            b2_se_path,
            marker="o",
            label="Baseline 2",
        )
    if fw_se_path:
        plt.plot(
            range(1, len(fw_se_path) + 1),
            fw_se_path,
            marker="x",
            label="Framework v1",
        )
    plt.axhline(se_threshold, linestyle="--", linewidth=1.0)
    plt.xlabel("Item index (adaptive)")
    plt.ylabel("SE(θ)")
    plt.title("SE Trajectory (example subject)")
    plt.legend()
    path = PLOTS_DIR / "se_trajectory_example.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 5. Boxplot of final SE
    plt.figure()
    data = [
        df_results["final_se_b1"].values,
        df_results["final_se_b2"].values,
        df_results["final_se_fw"].values,
    ]
    plt.boxplot(data, labels=["Baseline 1", "Baseline 2", "Framework v1"])
    plt.ylabel("Final SE(θ)")
    plt.title("Final SE Distribution")
    path = PLOTS_DIR / "final_se_boxplot.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 6–7. Heatmaps for θ / SE trajectories (Baseline 2 & Framework v1)
    make_heatmaps(
        theta_paths_b2=theta_paths_b2,
        theta_paths_fw=theta_paths_fw,
        se_paths_b2=se_paths_b2,
        se_paths_fw=se_paths_fw,
        se_threshold=se_threshold,
    )


def pad_sequences(seq_list: List[List[float]], max_len: int) -> np.ndarray:
    """
    Pad variable-length sequences with NaN to a fixed length max_len.
    Shape: (n_subjects, max_len)
    """
    n = len(seq_list)
    arr = np.full((n, max_len), np.nan, dtype=float)
    for i, seq in enumerate(seq_list):
        L = min(len(seq), max_len)
        if L > 0:
            arr[i, :L] = np.array(seq[:L], dtype=float)
    return arr


def make_heatmaps(
    theta_paths_b2: List[List[float]],
    theta_paths_fw: List[List[float]],
    se_paths_b2: List[List[float]],
    se_paths_fw: List[List[float]],
    se_threshold: float,
) -> None:
    """
    Create heatmaps for:
    - θ trajectory (Baseline 2 / Framework v1)
    - SE trajectory (Baseline 2 / Framework v1)
    Rows: subjects
    Cols: item index (adaptive steps)
    """

    if not theta_paths_b2 and not theta_paths_fw:
        return

    max_len_b2 = max(len(p) for p in theta_paths_b2) if theta_paths_b2 else 0
    max_len_fw = max(len(p) for p in theta_paths_fw) if theta_paths_fw else 0
    max_len = max(max_len_b2, max_len_fw)

    theta_b2_arr = pad_sequences(theta_paths_b2, max_len)
    theta_fw_arr = pad_sequences(theta_paths_fw, max_len)
    se_b2_arr = pad_sequences(se_paths_b2, max_len)
    se_fw_arr = pad_sequences(se_paths_fw, max_len)

    # θ heatmaps
    plt.figure()
    plt.imshow(theta_b2_arr, aspect="auto")
    plt.colorbar(label="Estimated θ")
    plt.xlabel("Item index")
    plt.ylabel("Subject")
    plt.title("θ Trajectory Heatmap – Baseline 2")
    path = PLOTS_DIR / "heatmap_theta_baseline2.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    plt.figure()
    plt.imshow(theta_fw_arr, aspect="auto")
    plt.colorbar(label="Estimated θ")
    plt.xlabel("Item index")
    plt.ylabel("Subject")
    plt.title("θ Trajectory Heatmap – Framework v1")
    path = PLOTS_DIR / "heatmap_theta_framework_v1.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # SE heatmaps
    plt.figure()
    plt.imshow(se_b2_arr, aspect="auto")
    plt.colorbar(label="SE(θ)")
    plt.xlabel("Item index")
    plt.ylabel("Subject")
    plt.title("SE Trajectory Heatmap – Baseline 2")
    path = PLOTS_DIR / "heatmap_se_baseline2.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    plt.figure()
    plt.imshow(se_fw_arr, aspect="auto")
    plt.colorbar(label="SE(θ)")
    plt.xlabel("Item index")
    plt.ylabel("Subject")
    plt.title("SE Trajectory Heatmap – Framework v1")
    path = PLOTS_DIR / "heatmap_se_framework_v1.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


if __name__ == "__main__":
    # Default: CES-D + Extended-80, 500 virtual patients
    evaluate_all()
