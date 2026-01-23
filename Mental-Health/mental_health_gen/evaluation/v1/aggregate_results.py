# python -m mental_health_gen.evaluation.v1.aggregate_results \
#   --plots_root plots \
#   --pattern "v1_final_seed*/summary.csv" \
#   --out_dir "plots/v1_final_aggregated"

from __future__ import annotations

import argparse
from pathlib import Path
import re
import pandas as pd


METRIC_COLS = [
    "RMSE",
    "Corr",
    "Avg_Items",
    "Median_Items",
    "DoneRate_SE",
    "Mean_Final_SE",
    "N_Subjects",
]

# group key columns we expect in summary.csv
GROUP_COLS = [
    "track",
    "scale",
    "method",
    "bank_size",
    "strategy",
    "strategy_kwargs",
    "se_threshold",
    "stop_early",
    "max_items",
    "C_variant",
    "StoppingRule",
]


def _extract_seed(p: Path) -> int | None:
    # expects path like plots/v1_final_seed7/summary.csv
    m = re.search(r"seed(\d+)", str(p))
    return int(m.group(1)) if m else None


def load_all_summaries(root: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matched: {root}/{pattern}")

    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        seed = _extract_seed(p)
        if seed is None:
            # fallback: unknown seed
            seed = -1
        df["seed"] = seed
        df["summary_path"] = str(p)
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    return out


def aggregate(df_all: pd.DataFrame) -> pd.DataFrame:
    # ensure group cols exist (some might not exist if your summary changed)
    group_cols = [c for c in GROUP_COLS if c in df_all.columns]
    metric_cols = [c for c in METRIC_COLS if c in df_all.columns]

    if not group_cols:
        raise ValueError("No grouping columns found in summary files.")
    if not metric_cols:
        raise ValueError("No metric columns found in summary files.")

    # mean/std over seeds
    agg_mean = df_all.groupby(group_cols, dropna=False)[metric_cols].mean().reset_index()
    agg_std = df_all.groupby(group_cols, dropna=False)[metric_cols].std(ddof=1).reset_index()

    # rename columns
    mean_ren = {c: f"{c}_mean" for c in metric_cols}
    std_ren = {c: f"{c}_std" for c in metric_cols}
    agg_mean = agg_mean.rename(columns=mean_ren)
    agg_std = agg_std.rename(columns=std_ren)

    merged = pd.merge(agg_mean, agg_std, on=group_cols, how="inner")

    # also count how many seeds contributed (useful if some seeds failed)
    seed_counts = df_all.groupby(group_cols, dropna=False)["seed"].nunique().reset_index()
    seed_counts = seed_counts.rename(columns={"seed": "N_Seeds"})
    merged = pd.merge(merged, seed_counts, on=group_cols, how="left")

    # nicer sort
    sort_cols = [c for c in ["track", "scale", "strategy", "method", "bank_size", "se_threshold"] if c in merged.columns]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)

    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--plots_root",
        type=str,
        default="plots",
        help="Directory that contains v1_final_seed*/ folders",
    )
    ap.add_argument(
        "--pattern",
        type=str,
        default="v1_final_seed*/summary.csv",
        help="Glob pattern under plots_root",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="plots/v1_final_aggregated",
        help="Output directory for aggregated csv files",
    )
    args = ap.parse_args()

    plots_root = Path(args.plots_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = load_all_summaries(plots_root, args.pattern)
    df_all.to_csv(out_dir / "all_seeds_summary_concat.csv", index=False)

    df_agg = aggregate(df_all)
    df_agg.to_csv(out_dir / "summary_agg_mean_std.csv", index=False)

    # quick report
    print(f"[OK] Loaded rows: {len(df_all)} from files matching: {plots_root}/{args.pattern}")
    print(f"[OK] Saved: {out_dir/'all_seeds_summary_concat.csv'}")
    print(f"[OK] Saved: {out_dir/'summary_agg_mean_std.csv'}")

    # show missing seeds quickly (optional)
    seeds = sorted(set(int(s) for s in df_all["seed"].unique() if int(s) >= 0))
    print(f"[INFO] seeds found: {seeds}")


if __name__ == "__main__":
    main()

