# mental_health_gen/evaluation/v1/run_experiment_v3_all.py
# python -m mental_health_gen.evaluation.v1.run_experiment_v3_all

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from mental_health_gen.evaluation.v1.baselines import run_baseline1
from mental_health_gen.evaluation.v1.cat_core import run_cat
from mental_health_gen.evaluation.v1.utils_simulation import (
    load_item_bank,
    sample_theta,
)

ROOT = Path(__file__).resolve().parents[3]
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# Helpers
# ---------------------------------------
def get_theta_pool(
    n_subjects: int,
    theta_pool_path: str,
    theta_seed: int,
) -> np.ndarray:
    theta_pool_file = ROOT / theta_pool_path
    theta_pool_file.parent.mkdir(parents=True, exist_ok=True)

    if theta_pool_file.exists():
        arr = np.load(theta_pool_file)
        if len(arr) != n_subjects:
            raise ValueError(
                f"theta_pool size mismatch: file has {len(arr)}, expected {n_subjects}"
            )
        return arr

    rng = np.random.default_rng(theta_seed)
    arr = sample_theta(n_subjects, rng=rng)
    np.save(theta_pool_file, arr)
    return arr


def run_fixed_on_bank(
    theta_true_list: np.ndarray,
    items: List[Dict],
    fixed_len: int,
    fixed_compare_seed: int,
    theta_seed: int,
    tag: str,
) -> List[Dict]:
    if len(items) < fixed_len:
        raise ValueError(f"{tag}: bank has only {len(items)} items (< {fixed_len})")

    pick_rng = np.random.default_rng(fixed_compare_seed)
    picked_idx = pick_rng.choice(len(items), size=fixed_len, replace=False)
    fixed_items = [items[i] for i in picked_idx]

    recs: List[Dict] = []
    for subj_idx, theta_true in enumerate(theta_true_list):
        rng = np.random.default_rng((fixed_compare_seed + 999) * 1000 + subj_idx)
        res = run_baseline1(float(theta_true), fixed_items, rng=rng)
        recs.append(
            {
                "experiment": tag,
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
    return recs


def run_adaptive_suite(
    theta_true_list: np.ndarray,
    items: List[Dict],
    se_threshold: float,
    max_items: int,
    theta_seed: int,
    bank_tag: str,
    exp_prefix: str,
) -> List[Dict]:
    adaptive_experiments = [
        ("MFI", {}),
        ("RANDOMESQUE", {"top_k": 3}),
        ("ASTRAT_MFI", {"n_strata": 4}),
    ]

    recs: List[Dict] = []
    for subj_idx, theta_true in enumerate(theta_true_list):
        subj_seed = theta_seed + subj_idx
        for exp_i, (strategy, strategy_kwargs) in enumerate(adaptive_experiments):
            exp_rng = np.random.default_rng(subj_seed * 1000 + exp_i)
            res = run_cat(
                theta_true=float(theta_true),
                items=items,
                se_threshold=se_threshold,
                max_items=max_items,
                strategy=strategy,
                strategy_kwargs=strategy_kwargs,
                rng=exp_rng,
            )
            recs.append(
                {
                    "experiment": f"{exp_prefix}_{strategy}",
                    "type": "adaptive",
                    "bank": bank_tag,
                    "strategy": strategy,
                    "theta_true": float(theta_true),
                    "theta_hat": float(res["theta_hat"]),
                    "n_items": int(res["n_items"]),
                    "final_se": float(res["final_se"]),
                    "avg_info": (
                        float(res.get("avg_info", np.nan))
                        if not np.isnan(res.get("avg_info", np.nan))
                        else np.nan
                    ),
                }
            )
    return recs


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


# ---------------------------------------
# Main: run 1 scale with baseline + (aig/rewritten/generated)
# ---------------------------------------
def evaluate_one_scale_v3(
    scale: str,
    n_subjects: int,
    se_threshold: float,
    max_items: int,
    theta_pool_path: str,
    theta_seed: int,
    fixed_compare_seed: int,
    paths: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    paths: {
      "baseline": "...json",
      "aig": "...json",         # Comparison1
      "rewritten": "...json",   # Comparison2
      "generated": "...json",   # (optional) Comparison3 / Our generated bank
    }
    """
    base_items = load_item_bank(paths["baseline"])
    theta_true_list = get_theta_pool(n_subjects, theta_pool_path, theta_seed)

    # ✅ RUN CONFIG PRINT (start)
    print("\n" + "=" * 70)
    print(f"[V1-V3] SCALE: {scale}")
    print("- constraints")
    print(f"  n_subjects      : {n_subjects}")
    print(f"  se_threshold    : {se_threshold}")
    print(f"  max_items       : {max_items}")
    print(f"  theta_seed      : {theta_seed}")
    print(f"  fixed_seed      : {fixed_compare_seed}")
    print(f"  theta_pool_path : {theta_pool_path}")
    print("- bank sizes & paths")
    print(f"  baseline  n={len(base_items):4d}  path={paths['baseline']}")
    for key in ["aig", "rewritten", "generated"]:
        if key in paths:
            try:
                n_items = len(load_item_bank(paths[key]))
            except Exception as e:
                n_items = -1
                print(f"  {key:<9} n=ERR   path={paths[key]}  err={e}")
                continue
            print(f"  {key:<9} n={n_items:4d}  path={paths[key]}")
    fixed_len = int(len(base_items))
    print(f"- derived")
    print(f"  fixed_len (match baseline) : {fixed_len}")
    print("=" * 70 + "\n")
    # ✅ RUN CONFIG PRINT (end)

    # Baseline fixed (original bank full length)
    records: List[Dict] = []
    for subj_idx, theta_true in enumerate(theta_true_list):
        rng = np.random.default_rng(theta_seed * 1000 + subj_idx)
        res = run_baseline1(float(theta_true), base_items, rng=rng)
        records.append(
            {
                "experiment": "Baseline_fixed",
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

    fixed_len = int(len(base_items))  # make Comparison fixed length match baseline

    # Adaptive on original survey (base bank)
    records += run_adaptive_suite(
        theta_true_list=theta_true_list,
        items=base_items,
        se_threshold=se_threshold,
        max_items=max_items,
        theta_seed=theta_seed,
        bank_tag="base",
        exp_prefix="Base",
    )

    # Comparisons (ext banks): fixed20 + adaptive
    # Order matches your table mapping:
    # Comparison1=aig, Comparison2=rewritten, Comparison3=generated
    comparisons = [
        ("Comparison1_AIG_fixed", "AIG", "aig"),
        ("Comparison2_Rewritten_fixed", "Rewritten", "rewritten"),
        ("Comparison3_Generated_fixed", "Generated", "generated"),
    ]

    for fixed_tag, label, key in comparisons:
        if key not in paths:
            continue
        ext_items = load_item_bank(paths[key])

        # fixed compare (same length as baseline)
        records += run_fixed_on_bank(
            theta_true_list=theta_true_list,
            items=ext_items,
            fixed_len=fixed_len,
            fixed_compare_seed=fixed_compare_seed,
            theta_seed=theta_seed,
            tag=fixed_tag,
        )

        # adaptive on this ext bank
        records += run_adaptive_suite(
            theta_true_list=theta_true_list,
            items=ext_items,
            se_threshold=se_threshold,
            max_items=max_items,
            theta_seed=theta_seed,
            bank_tag="ext",
            exp_prefix=f"{label}",
        )

    df_results = pd.DataFrame(records)
    summary = compute_summary_metrics(df_results, baseline_name="Baseline_fixed")

    out_dir = PLOTS_DIR / "v1_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_path = out_dir / f"{scale}_results.csv"
    sm_path = out_dir / f"{scale}_summary.csv"
    df_results.to_csv(df_path, index=False)
    summary.to_csv(sm_path, index=False)

    print(f"[{scale}] results saved: {df_path}")
    print(f"[{scale}] summary saved: {sm_path}")
    # ✅ quick bank usage sanity
    print(
        f"[{scale}] done. rows={len(df_results)}  unique_experiments={df_results['experiment'].nunique()}"
    )
    print(summary)

    return df_results, summary


def run_all_scales_v3(
    n_subjects: int = 500,
    se_threshold: float = 0.45,
    max_items: int = 50,
    theta_pool_path: str = "data/theta_pools/theta_pool_500_seed42.npy",
    theta_seed: int = 42,
    fixed_compare_seed: int = 799,
) -> None:
    BASE = "data/calibrated/v3/json"

    configs = {
        "depression": {
            "baseline": f"{BASE}/depression_baseline_calibrated.json",
            "aig": f"{BASE}/depression_aig_calibrated.json",
            "rewritten": f"{BASE}/depression_rewritten_calibrated.json",
            "generated": f"{BASE}/depression_generated_calibrated.json",
        },
        "anxiety": {
            "baseline": f"{BASE}/anxiety_baseline_calibrated.json",
            "aig": f"{BASE}/anxiety_aig_calibrated.json",
            "rewritten": f"{BASE}/anxiety_rewritten_calibrated.json",
            "generated": f"{BASE}/anxiety_generated_calibrated.json",
        },
        "autism": {
            "baseline": f"{BASE}/autism_baseline_calibrated.json",
            "aig": f"{BASE}/autism_aig_calibrated.json",
            "rewritten": f"{BASE}/autism_rewritten_calibrated.json",
            "generated": f"{BASE}/autism_generated_calibrated.json",
        },
    }
    max_items_by_scale = {
        "depression": 20,
        "anxiety": 50,
        "autism": 50,
    }
    all_rows: List[pd.DataFrame] = []
    for scale, paths in configs.items():
        scale_max_items = max_items_by_scale.get(scale, max_items)
        _, summary = evaluate_one_scale_v3(
            scale=scale,
            n_subjects=n_subjects,
            se_threshold=se_threshold,
            max_items=scale_max_items,
            theta_pool_path=theta_pool_path,
            theta_seed=theta_seed,
            fixed_compare_seed=fixed_compare_seed,
            paths=paths,
        )
        summary = summary.copy()
        summary.insert(0, "Scale", scale)
        all_rows.append(summary)

    merged = pd.concat(all_rows, ignore_index=True)
    out_dir = PLOTS_DIR / "v1_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_path = out_dir / "ALL_scales_summary.csv"
    merged.to_csv(merged_path, index=False)
    print(f"[ALL] merged summary saved: {merged_path}")


if __name__ == "__main__":
    run_all_scales_v3()
