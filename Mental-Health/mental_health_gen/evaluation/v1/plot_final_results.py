# mental_health_gen/evaluation/v1/plot_final_results.py
# python -m mental_health_gen.evaluation.v1.plot_final_results

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IN_DIR = ROOT / "plots" / "v1_final"
FIG_DIR = IN_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SIZES_BY_SCALE = {
    "depression": [20, 50, 100, 200, 500],
    "anxiety": [50, 100, 200, 500],
    "autism": [50, 100, 200, 500],
}

METHOD_ORDER_A = ["generated", "aig"]
METHOD_ORDER_B = ["baseline", "rewritten", "aig", "generated"]


def _savefig(name: str) -> None:
    out = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"[SAVED] {out}")


def plot_track_a(summary: pd.DataFrame) -> None:
    sub = summary[summary["track"] == "A_main_size_sweep"].copy()
    if sub.empty:
        print("[WARN] Track A not found in summary.")
        return

    for scale in sub["scale"].unique():
        sizes = SIZES_BY_SCALE.get(
            scale, sorted(sub[sub["scale"] == scale]["bank_size"].unique())
        )
        for metric, fname in [
            ("RMSE", f"A_{scale}_rmse_vs_size.png"),
            ("Avg_Items", f"A_{scale}_avgitems_vs_size.png"),
        ]:
            plt.figure()
            for method in METHOD_ORDER_A:
                s2 = sub[(sub["scale"] == scale) & (sub["method"] == method)].copy()
                if s2.empty:
                    continue
                s2 = s2.set_index("bank_size").reindex(sizes).reset_index()
                plt.plot(s2["bank_size"], s2[metric], marker="o", label=method)
            plt.xlabel("Bank size")
            plt.ylabel(metric)
            plt.title(f"Track A ({scale}): {metric} vs bank size")
            plt.xticks(sizes)
            plt.legend()
            _savefig(fname)

    # also save pivot tables
    piv_rmse = sub.pivot_table(
        index=["scale", "method"], columns="bank_size", values="RMSE"
    )
    piv_items = sub.pivot_table(
        index=["scale", "method"], columns="bank_size", values="Avg_Items"
    )
    piv_rmse.to_csv(IN_DIR / "pivot_A_RMSE.csv")
    piv_items.to_csv(IN_DIR / "pivot_A_AvgItems.csv")
    print(f"[SAVED] {IN_DIR / 'pivot_A_RMSE.csv'}")
    print(f"[SAVED] {IN_DIR / 'pivot_A_AvgItems.csv'}")


def plot_track_b(summary: pd.DataFrame) -> None:
    sub = summary[summary["track"] == "B_quality_fixed_length"].copy()
    if sub.empty:
        print("[WARN] Track B not found in summary.")
        return

    for scale in sub["scale"].unique():
        s2 = sub[sub["scale"] == scale].copy()
        # enforce method order
        s2["method"] = pd.Categorical(
            s2["method"], categories=METHOD_ORDER_B, ordered=True
        )
        s2 = s2.sort_values("method")

        plt.figure()
        plt.bar(s2["method"].astype(str), s2["RMSE"].astype(float))
        plt.xlabel("Method")
        plt.ylabel("RMSE")
        qlen = int(s2["bank_size"].iloc[0]) if not s2.empty else -1
        plt.title(f"Track B ({scale}): RMSE at fixed length (k={qlen})")
        _savefig(f"B_{scale}_quality_rmse_bar.png")

        plt.figure()
        plt.bar(s2["method"].astype(str), s2["Corr"].astype(float))
        plt.xlabel("Method")
        plt.ylabel("Correlation")
        plt.title(f"Track B ({scale}): Corr at fixed length (k={qlen})")
        _savefig(f"B_{scale}_quality_corr_bar.png")

    piv = sub.pivot_table(index=["scale"], columns="method", values=["RMSE", "Corr"])
    piv.to_csv(IN_DIR / "pivot_B_quality.csv")
    print(f"[SAVED] {IN_DIR / 'pivot_B_quality.csv'}")


def plot_track_c(summary: pd.DataFrame) -> None:
    sub = summary[summary["track"] == "C_se_threshold_sweep_depression"].copy()
    if sub.empty:
        print("[WARN] Track C not found in summary.")
        return

    # Tradeoff plot: Avg_Items (x) vs RMSE (y), one line per method
    plt.figure()
    for method in sub["method"].unique():
        s2 = sub[sub["method"] == method].copy().sort_values("se_threshold")
        plt.plot(s2["Avg_Items"], s2["RMSE"], marker="o", label=method)
        # annotate thresholds lightly
        for _, row in s2.iterrows():
            plt.text(
                float(row["Avg_Items"]),
                float(row["RMSE"]),
                f"{row['se_threshold']:.2f}",
                fontsize=8,
            )

    plt.xlabel("Avg #items")
    plt.ylabel("RMSE")
    plt.title("Track C (depression): tradeoff across SE thresholds")
    plt.legend()
    _savefig("C_depression_tradeoff_items_vs_rmse.png")

    # Additional: DoneRate vs threshold per method
    plt.figure()
    thresholds = sorted(sub["se_threshold"].unique())
    for method in sub["method"].unique():
        s2 = (
            sub[sub["method"] == method]
            .copy()
            .set_index("se_threshold")
            .reindex(thresholds)
            .reset_index()
        )
        plt.plot(s2["se_threshold"], s2["DoneRate_SE"], marker="o", label=method)
    plt.xlabel("SE threshold")
    plt.ylabel("DoneRate (stop by SE)")
    plt.title("Track C (depression): done rate vs SE threshold")
    plt.xticks(thresholds)
    plt.legend()
    _savefig("C_depression_donerate_vs_threshold.png")

    piv = sub.pivot_table(
        index=["method"],
        columns="se_threshold",
        values=["RMSE", "Avg_Items", "DoneRate_SE", "Mean_Final_SE"],
    )
    piv.to_csv(IN_DIR / "pivot_C_se_sweep.csv")
    print(f"[SAVED] {IN_DIR / 'pivot_C_se_sweep.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", type=str, default=str(IN_DIR / "summary.csv"))
    args = parser.parse_args()

    summary_path = Path(args.summary_csv)
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found: {summary_path}")

    summary = pd.read_csv(summary_path)

    # ensure numeric
    for col in [
        "bank_size",
        "se_threshold",
        "RMSE",
        "Corr",
        "Avg_Items",
        "Median_Items",
        "DoneRate_SE",
        "Mean_Final_SE",
    ]:
        if col in summary.columns:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")

    plot_track_a(summary)
    plot_track_b(summary)
    plot_track_c(summary)

    print(f"\nAll figures saved under: {FIG_DIR}")


if __name__ == "__main__":
    main()
