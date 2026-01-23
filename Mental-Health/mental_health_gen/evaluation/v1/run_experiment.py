# run_experiment.py
# mental_health_gen/evaluation/v1/run_experiment.py

# python -m mental_health_gen.evaluation.v1.run_experiment

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mental_health_gen.evaluation.v1.utils_simulation import (
    load_item_bank,
    sample_theta,
)

from .baselines import run_baseline1
from .cat_core import run_cat

# Project root and plots directory
ROOT = Path(__file__).resolve().parents[3]
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_all(
    n_subjects: int = 500,
    # depression
    # base_bank_path: str = "data/calibrated/json/depression_irt_item_bank_cesd.json",
    # extended_bank_path: str = "data/calibrated/json/depression_irt_item_bank_gen.json",  # Depression Our Generated Bank
    # extended_bank_path: str = "data/calibrated/json/depression_irt_item_bank_aig.json",  # Depression Comparison 1
    # anxiety
    base_bank_path: str = "data/calibrated/json/anxiety_irt_item_bank_mas.json",
    # extended_bank_path: str = "data/calibrated/json/anxiety_irt_item_bank_gen.json",  # Anxiety Our Generated Bank
    extended_bank_path: str = "data/calibrated/json/anxiety_irt_item_bank_aig.json",  # Anxiety Comparison 1
    se_threshold: float = 0.45,
    max_items: int = 50,
    theta_pool_path: str = "data/theta_pools/theta_pool_500_seed42.npy",
    theta_seed: int = 42,
    fixed_compare_seed: int = 799,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run multiple conditions on the same set of virtual patients:

    - Baseline1: fixed full survey (original bank)
    - Base_MFI: adaptive CAT (original bank, MFI)
    - Ext_MFI: adaptive CAT (extended bank, MFI)
    - Ext_RANDOMESQUE: adaptive CAT (extended bank, randomesque)
    - Ext_ASTRAT_MFI: adaptive CAT (extended bank, a-stratified MFI)

    Summarize:
    - Average number of items used
    - RMSE vs true θ
    - Correlation vs true θ
    - Average Fisher Information at final θ_hat (for adaptive methods)
    - ΔRMSE relative to Baseline1
    """

    # 1) Load item banks
    base_items = load_item_bank(base_bank_path)
    ab = np.array([(it["a"], it["b"]) for it in base_items], dtype=float)
    print("bank_ab_checksum:", float(ab.mean()), float(ab.std()))

    ext_items = load_item_bank(extended_bank_path)

    # 2) Load / create theta pool (reproducible)
    theta_pool_file = ROOT / theta_pool_path
    theta_pool_file.parent.mkdir(parents=True, exist_ok=True)

    if theta_pool_file.exists():
        theta_true_list = np.load(theta_pool_file)
        if len(theta_true_list) != n_subjects:
            raise ValueError(
                f"theta_pool size mismatch: file has {len(theta_true_list)}, expected {n_subjects}"
            )
    else:
        rng = np.random.default_rng(theta_seed)
        # NOTE: requires sample_theta(n, rng=rng). If your sample_theta doesn't accept rng,
        # keep the older np.random.seed(theta_seed) version.
        theta_true_list = sample_theta(n_subjects, rng=rng)
        np.save(theta_pool_file, theta_true_list)

    print("theta_pool_head:", theta_true_list[:5])
    print(
        "theta_pool_mean_std:",
        float(np.mean(theta_true_list)),
        float(np.std(theta_true_list)),
    )

    # 3) Experiment configurations
    # IMPORTANT: baseline is separated and run first (fixed & deterministic)
    adaptive_experiments = [
        {
            "name": "Base_MFI",
            "type": "adaptive",
            "bank": "base",
            "strategy": "MFI",
            "strategy_kwargs": {},
        },
        {
            "name": "Base_RANDOMESQUE",
            "type": "adaptive",
            "bank": "base",
            "strategy": "RANDOMESQUE",
            "strategy_kwargs": {"top_k": 3},
        },
        {
            "name": "Base_ASTRAT_MFI",
            "type": "adaptive",
            "bank": "base",
            "strategy": "ASTRAT_MFI",
            "strategy_kwargs": {"n_strata": 4},
        },
        {
            "name": "Ext_MFI",
            "type": "adaptive",
            "bank": "ext",
            "strategy": "MFI",
            "strategy_kwargs": {},
        },
        {
            "name": "Ext_RANDOMESQUE",
            "type": "adaptive",
            "bank": "ext",
            "strategy": "RANDOMESQUE",
            "strategy_kwargs": {"top_k": 3},
        },
        {
            "name": "Ext_ASTRAT_MFI",
            "type": "adaptive",
            "bank": "ext",
            "strategy": "ASTRAT_MFI",
            "strategy_kwargs": {"n_strata": 4},
        },
    ]

    records: List[Dict] = []

    # For heatmaps: store trajectories for all subjects (adaptive only)
    theta_paths: Dict[str, List[List[float]]] = {
        e["name"]: [] for e in adaptive_experiments
    }
    se_paths: Dict[str, List[List[float]]] = {
        e["name"]: [] for e in adaptive_experiments
    }

    # Example paths for line plots
    example_paths: Dict = {}

    # -------------------------------------------------------
    # A) Baseline FIRST (fully separated, should be identical across runs)
    # -------------------------------------------------------
    for subj_idx, theta_true in enumerate(theta_true_list):
        base_rng = np.random.default_rng(theta_seed * 1000 + subj_idx)
        res = run_baseline1(float(theta_true), base_items, rng=base_rng)

        records.append(
            {
                "experiment": "Baseline1_fixed",
                "type": "fixed",
                "bank": "base",
                "strategy": "FIXED",
                "theta_true": float(theta_true),
                "theta_hat": float(res["theta_hat"]),
                "n_items": int(res["n_items"]),
                "final_se": float(res["final_se"]),
                "avg_info": np.nan,
            }
        )

    # -------------------------------------------------------
    # A-2) Fixed comparison on EXT bank (same length as baseline)
    # -------------------------------------------------------
    if len(ext_items) < max_items:
        raise ValueError(
            f"ext_items has only {len(ext_items)} items, cannot sample {max_items}"
        )

    for subj_idx, theta_true in enumerate(theta_true_list):
        # subject 20 subset seed 
        # (subject subset subj_idx seed)
        pick_rng = np.random.default_rng(fixed_compare_seed)
        picked_idx = pick_rng.choice(len(ext_items), size=max_items, replace=False)
        fixed_ext_items = [ext_items[i] for i in picked_idx]

        comp_rng = np.random.default_rng((fixed_compare_seed + 999) * 1000 + subj_idx)
        res = run_baseline1(float(theta_true), fixed_ext_items, rng=comp_rng)

        records.append(
            {
                "experiment": "Comparison1_fixed20",
                "type": "fixed",
                "bank": "ext",
                "strategy": "FIXED",
                "theta_true": float(theta_true),
                "theta_hat": float(res["theta_hat"]),
                "n_items": int(res["n_items"]),
                "final_se": float(res["final_se"]),
                "avg_info": np.nan,
            }
        )
    # -------------------------------------------------------
    # B) Adaptive experiments (run after baseline)
    # -------------------------------------------------------
    for subj_idx, theta_true in enumerate(theta_true_list):

        subj_seed = theta_seed + subj_idx

        for exp_i, exp in enumerate(adaptive_experiments):
            bank_items = base_items if exp["bank"] == "base" else ext_items

            exp_rng = np.random.default_rng(subj_seed * 1000 + exp_i)

            res = run_cat(
                theta_true=float(theta_true),
                items=bank_items,
                se_threshold=se_threshold,
                max_items=max_items,
                strategy=exp["strategy"],
                strategy_kwargs=exp.get("strategy_kwargs"),
                rng=exp_rng,
            )

            theta_hat = res["theta_hat"]
            n_items = res["n_items"]
            final_se = res["final_se"]
            avg_info = res.get("avg_info", np.nan)
            theta_path = res.get("theta_path", [])
            se_path = res.get("se_path", [])

            theta_paths[exp["name"]].append(theta_path)
            se_paths[exp["name"]].append(se_path)

            if subj_idx == 0 and exp["name"] == "Ext_MFI":
                example_paths = {
                    "theta_true": float(theta_true),
                    "theta_path": theta_path,
                    "se_path": se_path,
                    "exp_name": exp["name"],
                }

            records.append(
                {
                    "experiment": exp["name"],
                    "type": "adaptive",
                    "bank": exp["bank"],
                    "strategy": exp.get("strategy", "MFI"),
                    "theta_true": float(theta_true),
                    "theta_hat": float(theta_hat),
                    "n_items": int(n_items),
                    "final_se": float(final_se),
                    "avg_info": float(avg_info) if not np.isnan(avg_info) else np.nan,
                }
            )

    df_results = pd.DataFrame(records)

    # 4) Aggregate metrics
    summary = compute_summary_metrics(df_results, baseline_name="Baseline1_fixed")

    print("\n====== EXPERIMENT CONFIG ======\n")
    print(f"n_subjects: {n_subjects}")
    print(f"se_threshold: {se_threshold}")
    print(f"max_items: {max_items}")
    print(f"base_n_items: {len(base_items)}")
    print(f"ext_n_items: {len(ext_items)}")
    print(f"base_bank_path: {base_bank_path}")
    print(f"extended_bank_path: {extended_bank_path}")
    print(f"theta_pool_path: {theta_pool_path}")
    print(summary)

    # Baseline checksum (should now be stable across runs)
    sub = df_results[df_results["experiment"] == "Baseline1_fixed"][
        ["theta_true", "theta_hat"]
    ].to_numpy()
    print("baseline_checksum:", float(sub.mean()), float(sub.std()))

    # 5) Save metrics CSV
    summary_path = PLOTS_DIR / "summary_metrics.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSummary saved to: {summary_path}\n")

    # 6) Generate plots
    make_plots(
        df_results=df_results,
        example_paths=example_paths,
        theta_paths=theta_paths,
        se_paths=se_paths,
        se_threshold=se_threshold,
    )

    return df_results, summary


def compute_summary_metrics(df: pd.DataFrame, baseline_name: str) -> pd.DataFrame:
    experiments = df["experiment"].unique()
    rows: List[Dict] = []

    baseline_rmse = None
    if baseline_name in experiments:
        df_base = df[df["experiment"] == baseline_name]
        baseline_rmse = float(
            np.sqrt(((df_base["theta_hat"] - df_base["theta_true"]) ** 2).mean())
        )

    for exp in experiments:
        sub = df[df["experiment"] == exp]
        rmse = float(np.sqrt(((sub["theta_hat"] - sub["theta_true"]) ** 2).mean()))
        corr = (
            float(sub["theta_hat"].corr(sub["theta_true"])) if len(sub) > 1 else np.nan
        )
        avg_items = float(sub["n_items"].mean())
        avg_info = float(sub["avg_info"].mean(skipna=True))

        delta_rmse = (baseline_rmse - rmse) if baseline_rmse is not None else np.nan

        rows.append(
            {
                "Experiment": exp,
                "Avg_Items": avg_items,
                "RMSE": rmse,
                "Corr": corr,
                "Avg_Fisher_Info": avg_info,
                "Delta_RMSE_vs_Baseline1": delta_rmse,
            }
        )

    return pd.DataFrame(rows)


# -----------------------------------------------------------
# Plot helpers (matplotlib only)
# -----------------------------------------------------------


def make_plots(
    df_results: pd.DataFrame,
    example_paths: Dict,
    theta_paths: Dict[str, List[List[float]]],
    se_paths: Dict[str, List[List[float]]],
    se_threshold: float,
) -> None:
    # 1. θ_true vs θ_hat (one color per experiment)
    plt.figure()
    for exp in df_results["experiment"].unique():
        sub = df_results[df_results["experiment"] == exp]
        plt.scatter(sub["theta_true"], sub["theta_hat"], alpha=0.4, label=exp)

    min_t = float(df_results["theta_true"].min())
    max_t = float(df_results["theta_true"].max())
    plt.plot([min_t, max_t], [min_t, max_t], linestyle="--", linewidth=1.0)

    plt.xlabel("True θ")
    plt.ylabel("Estimated θ")
    plt.title("True vs Estimated θ (by experiment)")
    plt.legend()
    path = PLOTS_DIR / "theta_true_vs_hat.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 2. Histogram of #items
    plt.figure()
    for exp in df_results["experiment"].unique():
        sub = df_results[df_results["experiment"] == exp]
        plt.hist(sub["n_items"], bins=10, alpha=0.5, label=exp)
    plt.xlabel("# Items")
    plt.ylabel("Frequency")
    plt.title("Distribution of Number of Items Used (by experiment)")
    plt.legend()
    path = PLOTS_DIR / "hist_n_items.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    # 3–4. Example subject trajectories
    theta_path = example_paths.get("theta_path", [])
    se_path = example_paths.get("se_path", [])
    exp_name = example_paths.get("exp_name", "Example")

    if theta_path:
        plt.figure()
        plt.plot(range(1, len(theta_path) + 1), theta_path, marker="o")
        plt.xlabel("Item index (adaptive)")
        plt.ylabel("Estimated θ")
        plt.title(f"θ Trajectory (example subject, {exp_name})")
        path = PLOTS_DIR / "theta_trajectory_example.png"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    if se_path:
        plt.figure()
        plt.plot(range(1, len(se_path) + 1), se_path, marker="o")
        plt.axhline(se_threshold, linestyle="--", linewidth=1.0)
        plt.xlabel("Item index (adaptive)")
        plt.ylabel("SE(θ)")
        plt.title(f"SE Trajectory (example subject, {exp_name})")
        path = PLOTS_DIR / "se_trajectory_example.png"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    # 5. Boxplot of final SE
    plt.figure()
    data = []
    for exp in df_results["experiment"].unique():
        sub = df_results[df_results["experiment"] == exp]
        data.append(sub["final_se"].values)
    plt.boxplot(data)
    plt.ylabel("Final SE(θ)")
    plt.title("Final SE Distribution (by experiment)")
    path = PLOTS_DIR / "final_se_boxplot.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    make_heatmaps(theta_paths=theta_paths, se_paths=se_paths)


def pad_sequences(seq_list: List[List[float]], max_len: int) -> np.ndarray:
    n = len(seq_list)
    arr = np.full((n, max_len), np.nan, dtype=float)
    for i, seq in enumerate(seq_list):
        L = min(len(seq), max_len)
        if L > 0:
            arr[i, :L] = np.array(seq[:L], dtype=float)
    return arr


def make_heatmaps(
    theta_paths: Dict[str, List[List[float]]],
    se_paths: Dict[str, List[List[float]]],
) -> None:
    for exp_name, paths in theta_paths.items():
        if not paths:
            continue
        max_len = max(len(p) for p in paths)
        theta_arr = pad_sequences(paths, max_len)

        plt.figure()
        plt.imshow(theta_arr, aspect="auto")
        plt.colorbar(label="Estimated θ")
        plt.xlabel("Item index")
        plt.ylabel("Subject")
        plt.title(f"θ Trajectory Heatmap – {exp_name}")
        path = PLOTS_DIR / f"heatmap_theta_{exp_name}.png"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    for exp_name, paths in se_paths.items():
        if not paths:
            continue
        max_len = max(len(p) for p in paths)
        se_arr = pad_sequences(paths, max_len)

        plt.figure()
        plt.imshow(se_arr, aspect="auto")
        plt.colorbar(label="SE(θ)")
        plt.xlabel("Item index")
        plt.ylabel("Subject")
        plt.title(f"SE Trajectory Heatmap – {exp_name}")
        path = PLOTS_DIR / f"heatmap_se_{exp_name}.png"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()


if __name__ == "__main__":
    evaluate_all()
