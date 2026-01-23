# mental_health_gen/evaluation/v1/run_final_experiments.py
# python -m mental_health_gen.evaluation.v1.run_final_experiments

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from mental_health_gen.evaluation.v1.cat_core import run_cat
from mental_health_gen.evaluation.v1.utils_simulation import sample_theta

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]  # project root
BANK_DIR = ROOT / "mental_health_gen" / "data" / "Calibrated_bank"
# OUT_DIR = ROOT / "plots" / "v1_final"
# OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Experiment definitions
# -----------------------------------------------------------------------------
SCALES = ["depression", "anxiety", "autism"]
METHODS_ALL = ["baseline", "rewritten", "aig", "generated"]
SIZES = [20, 50, 75, 100, 150, 200]

# "Original length" (fixed-length quality track, and baseline/rewritten reference in Track A)
QUALITY_LEN_BY_SCALE = {
    "depression": 20,
    "anxiety": 50,
    "autism": 50,
}

# Bank sizes to sweep per scale
SIZES_BY_SCALE = {
    "depression": [20, 50, 75, 100, 150, 200],
    "anxiety": [50, 75, 100, 150, 200],
    "autism": [50, 75, 100, 150, 200],
}

# filename examples:
# depression_generated_calibrated_20items.jsonl
# anxiety_baseline_calibrated.jsonl
FILE_RE = re.compile(
    r"^(?P<scale>depression|anxiety|autism)_(?P<method>baseline|rewritten|aig|generated)_calibrated"
    r"(?:_(?P<size>\d+)items)?(?:_.*)?\.(?P<ext>jsonl|json)$"
)
# -----------------------------------------------------------------------------
# Track-count debug print helper
# -----------------------------------------------------------------------------


def _print_track_counts(recs: List[Dict[str, Any]], label: str) -> None:
    c = Counter(r.get("track", "<missing>") for r in recs)
    if not c:
        print(f"[DEBUG] {label}: no records")
        return
    items = ", ".join([f"{k}={v}" for k, v in sorted(c.items())])
    print(f"[DEBUG] {label}: {items}")


# -----------------------------------------------------------------------------
# Helpers: theta pool
# -----------------------------------------------------------------------------
def get_theta_pool(
    n_subjects: int, theta_pool_path: str, theta_seed: int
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


# -----------------------------------------------------------------------------
# Helpers: item bank loader (json + jsonl) and normalization (a,b extraction)
# -----------------------------------------------------------------------------
def _read_json_or_jsonl(full_path: Path) -> Any:
    if full_path.suffix == ".jsonl":
        rows = []
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_item_bank_flexible(rel_path_from_root: str) -> List[Dict[str, Any]]:
    """
    Loads either:
      - dict with "items": [...]
      - list of items
      - jsonl where each line is an item dict

    Normalizes each item to have float a,b (2PL view).
    If item has GRM in it["irt"], we map b := mean(thresholds) (or b_mean).
    """
    full_path = ROOT / rel_path_from_root
    raw = _read_json_or_jsonl(full_path)

    if isinstance(raw, dict) and "items" in raw:
        items = raw["items"]
        if not isinstance(items, list):
            raise TypeError(f"'items' must be a list in {rel_path_from_root}")
    elif isinstance(raw, list):
        items = raw
    else:
        raise TypeError(f"Unexpected bank format: {rel_path_from_root}")

    rng = np.random.default_rng(42)

    for it in items:
        irt = it.get("irt")
        if irt is not None:
            model = irt.get("model")
            if model == "GRM":
                it["a"] = float(irt["a"])
                b_mean = irt.get("b_mean")
                if b_mean is None:
                    bt = irt.get("b_thresholds", [])
                    b_mean = float(np.mean(bt)) if bt else 0.0
                it["b"] = float(b_mean)
            elif model == "2PL":
                it["a"] = float(irt["a"])
                it["b"] = float(irt["b"])
            else:
                it["a"] = float(rng.normal(1.2, 0.3))
                it["b"] = float(rng.normal(0.0, 1.0))
        elif "a" in it and "b" in it:
            it["a"] = float(it["a"])
            it["b"] = float(it["b"])
        else:
            it["a"] = float(rng.normal(1.2, 0.3))
            it["b"] = float(rng.normal(0.0, 1.0))

    return items


# -----------------------------------------------------------------------------
# Bank discovery: (scale, method, size|None) -> rel_path
# -----------------------------------------------------------------------------
def discover_banks(
    bank_dir: Path = BANK_DIR,
) -> Dict[Tuple[str, str, Optional[int]], str]:
    found: Dict[Tuple[str, str, Optional[int]], str] = {}
    if not bank_dir.exists():
        raise FileNotFoundError(f"Bank directory not found: {bank_dir}")

    for p in bank_dir.glob("*.*"):
        m = FILE_RE.match(p.name)
        if not m:
            continue
        scale = m.group("scale")
        method = m.group("method")
        size_str = m.group("size")
        size = int(size_str) if size_str else None
        rel = p.relative_to(ROOT).as_posix()
        found[(scale, method, size)] = rel
    return found


def resolve_bank_path(
    found: Dict[Tuple[str, str, Optional[int]], str],
    scale: str,
    method: str,
    size: int,
    allow_size_none: bool,
) -> Optional[str]:
    if (scale, method, size) in found:
        return found[(scale, method, size)]
    if allow_size_none and (scale, method, None) in found:
        return found[(scale, method, None)]
    return None


def pick_largest_available_size(
    found: Dict[Tuple[str, str, Optional[int]], str],
    scale: str,
    method: str,
    sizes: List[int],
) -> Optional[int]:
    for k in sorted(sizes, reverse=True):
        if (scale, method, k) in found:
            return k
    return None


# -----------------------------------------------------------------------------
# Strategy specs
# -----------------------------------------------------------------------------
def build_strategy_specs(
    strategies_csv: str,
    randomesque_top_k: int,
    astrat_n_strata: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Returns list of (strategy, kwargs) to be passed into run_cat.
    """
    requested = [s.strip().upper() for s in strategies_csv.split(",") if s.strip()]
    out: List[Tuple[str, Dict[str, Any]]] = []

    for s in requested:
        if s == "MFI":
            out.append(("MFI", {}))
        elif s == "RANDOMESQUE":
            out.append(("RANDOMESQUE", {"top_k": int(randomesque_top_k)}))
        elif s == "ASTRAT_MFI":
            out.append(("ASTRAT_MFI", {"n_strata": int(astrat_n_strata)}))
        else:
            raise ValueError(
                f"Unknown strategy: {s} (allowed: MFI,RANDOMESQUE,ASTRAT_MFI)"
            )
    return out


# -----------------------------------------------------------------------------
# Runner utilities
# -----------------------------------------------------------------------------
def _exp_hash(*parts: Any) -> int:
    s = "|".join(map(str, parts))
    return abs(hash(s)) % 10**9


def _rng_for_run(theta_seed: int, subj_idx: int, exp_hash: int) -> np.random.Generator:
    seed = (theta_seed * 1000003 + subj_idx * 9176 + exp_hash * 101) % (2**32 - 1)
    return np.random.default_rng(seed)


def run_bank_for_subjects(
    *,
    track: str,
    scale: str,
    method: str,
    bank_size: int,
    bank_path: str,
    theta_true_list: np.ndarray,
    theta_seed: int,
    strategy: str,
    strategy_kwargs: Dict[str, Any],
    se_threshold: float,
    max_items: int,
    stop_early: bool,
    extra: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    items = load_item_bank_flexible(bank_path)

    if len(items) < bank_size:
        print(f"[SKIP] {scale}/{method}: {bank_path} has {len(items)} < {bank_size}")
        return []

    # Banks are pre-prepared by size; keep this as a safeguard
    items_k = items[:bank_size]

    effective_se_threshold = se_threshold if stop_early else -1e9

    exp_id = _exp_hash(
        track,
        scale,
        method,
        bank_size,
        strategy,
        json.dumps(strategy_kwargs, sort_keys=True),
        se_threshold,
        max_items,
        stop_early,
        bank_path,
    )

    recs: List[Dict[str, Any]] = []

    pbar = tqdm(
        enumerate(theta_true_list),
        total=len(theta_true_list),
        desc=f"{track} | {scale} | {method} | k={bank_size} | {strategy} | se={se_threshold}",
        leave=False,
    )

    for subj_idx, theta_true in pbar:
        rng = _rng_for_run(theta_seed, subj_idx, exp_id)

        res = run_cat(
            theta_true=float(theta_true),
            items=items_k,
            se_threshold=float(effective_se_threshold),
            max_items=int(max_items),
            strategy=strategy,
            strategy_kwargs=strategy_kwargs,
            rng=rng,
        )

        done_reason = (
            "se_threshold"
            if (stop_early and res["final_se"] <= se_threshold)
            else "max_items_or_bank_end"
        )

        row = {
            "track": track,
            "scale": scale,
            "method": method,
            "bank_size": int(bank_size),
            "bank_path": bank_path,
            "strategy": strategy,
            "strategy_kwargs": json.dumps(strategy_kwargs, sort_keys=True),
            "se_threshold": float(se_threshold),
            "max_items": int(max_items),
            "stop_early": bool(stop_early),
            "theta_true": float(theta_true),
            "theta_hat": float(res["theta_hat"]),
            "n_items": int(res["n_items"]),
            "final_se": float(res["final_se"]),
            "avg_info": float(res.get("avg_info", np.nan)),
            "done_reason": done_reason,
        }
        if extra:
            row.update(extra)
        recs.append(row)

        if subj_idx % 25 == 0:
            pbar.set_postfix(n_items=res["n_items"], final_se=f"{res['final_se']:.3f}")

    return recs


def compute_summary(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for key, sub in df.groupby(group_cols):
        rmse = float(np.sqrt(((sub["theta_hat"] - sub["theta_true"]) ** 2).mean()))
        corr = (
            float(sub["theta_hat"].corr(sub["theta_true"])) if len(sub) > 1 else np.nan
        )
        avg_items = float(sub["n_items"].mean())
        med_items = float(sub["n_items"].median())
        done_rate_se = float((sub["done_reason"] == "se_threshold").mean())
        mean_final_se = float(sub["final_se"].mean())

        rec = {
            col: val
            for col, val in zip(group_cols, key if isinstance(key, tuple) else (key,))
        }
        rec.update(
            {
                "RMSE": rmse,
                "Corr": corr,
                "Avg_Items": avg_items,
                "Median_Items": med_items,
                "DoneRate_SE": done_rate_se,
                "Mean_Final_SE": mean_final_se,
                "N_Subjects": int(len(sub)),
            }
        )
        rows.append(rec)

    out = pd.DataFrame(rows)

    if {"stop_early", "se_threshold", "max_items"}.issubset(set(out.columns)):
        out["StoppingRule"] = out.apply(
            lambda r: (
                f"SE<={float(r['se_threshold']):.2f}"
                if bool(r["stop_early"])
                else f"FIXED_LEN({int(r['max_items'])})"
            ),
            axis=1,
        )

    sort_cols = [
        c
        for c in ["track", "scale", "strategy", "method", "bank_size", "se_threshold"]
        if c in out.columns
    ]
    if sort_cols:
        out = out.sort_values(sort_cols)

    return out


# -----------------------------------------------------------------------------
# Track A: size sweep + SE sweep + baseline/rewritten reference
# -----------------------------------------------------------------------------
def run_track_A(
    *,
    found: Dict[Tuple[str, str, Optional[int]], str],
    theta_true_list: np.ndarray,
    theta_seed: int,
    strategies: List[Tuple[str, Dict[str, Any]]],
    A_se_default: List[float],
    A_se_dep: List[float],
) -> List[Dict[str, Any]]:
    """
    Track A (expanded):
      - generated/aig: size sweep across SIZES_BY_SCALE[scale]
      - baseline/rewritten: reference at original length (dep=20, anx/aut=50)
      - stop_early=True, max_items = bank_size
      - SE list: depression uses A_se_dep, others use A_se_default
    """
    recs: List[Dict[str, Any]] = []
    track = "A_main_size_sweep"

    for scale in SCALES:
        se_list = A_se_dep if scale == "depression" else A_se_default

        # 1) generated/aig size sweep
        for method in ["generated", "aig", "rewritten"]:
            for k in SIZES_BY_SCALE[scale]:
                bank_path = resolve_bank_path(
                    found, scale, method, k, allow_size_none=False
                )
                if bank_path is None:
                    print(
                        f"[SKIP] {track}: missing bank file: ({scale}, {method}, {k})"
                    )
                    continue

                for se_threshold in se_list:
                    for strategy, skwargs in strategies:
                        print(
                            f"[RUN] {track} {scale} {method} k={k} {strategy} se={se_threshold}",
                            flush=True,
                        )
                        recs += run_bank_for_subjects(
                            track=track,
                            scale=scale,
                            method=method,
                            bank_size=k,
                            bank_path=bank_path,
                            theta_true_list=theta_true_list,
                            theta_seed=theta_seed,
                            strategy=strategy,
                            strategy_kwargs=skwargs,
                            se_threshold=float(se_threshold),
                            max_items=k,
                            stop_early=True,
                        )

        # 2) baseline/rewritten reference at original length only
        qlen = QUALITY_LEN_BY_SCALE[scale]
        for method in ["baseline"]:
            bank_path = resolve_bank_path(
                found, scale, method, qlen, allow_size_none=True
            )
            if bank_path is None:
                print(f"[SKIP] {track}: missing bank file: ({scale}, {method}, {qlen})")
                continue

            for se_threshold in se_list:
                for strategy, skwargs in strategies:
                    recs += run_bank_for_subjects(
                        track=track,
                        scale=scale,
                        method=method,
                        bank_size=qlen,
                        bank_path=bank_path,
                        theta_true_list=theta_true_list,
                        theta_seed=theta_seed,
                        strategy=strategy,
                        strategy_kwargs=skwargs,
                        se_threshold=float(se_threshold),
                        max_items=qlen,
                        stop_early=True,
                    )

    return recs


# -----------------------------------------------------------------------------
# Track B: quality fixed length (force fixed length)
# -----------------------------------------------------------------------------
def run_track_B(
    *,
    found: Dict[Tuple[str, str, Optional[int]], str],
    theta_true_list: np.ndarray,
    theta_seed: int,
    strategies: List[Tuple[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Track B (quality fixed length):
      - stop_early=False (force fixed length = original length)
      - methods: baseline, rewritten, aig, generated (only if bank exists at that length)
    """
    track = "B_quality_fixed_length"
    recs: List[Dict[str, Any]] = []

    for scale in SCALES:
        qlen = QUALITY_LEN_BY_SCALE[scale]

        for method in METHODS_ALL:
            allow_size_none = method in ["baseline", "rewritten"]
            bank_path = resolve_bank_path(
                found, scale, method, qlen, allow_size_none=allow_size_none
            )
            if bank_path is None:
                print(f"[SKIP] {track}: missing bank file: ({scale}, {method}, {qlen})")
                continue

            for strategy, skwargs in strategies:
                recs += run_bank_for_subjects(
                    track=track,
                    scale=scale,
                    method=method,
                    bank_size=qlen,
                    bank_path=bank_path,
                    theta_true_list=theta_true_list,
                    theta_seed=theta_seed,
                    strategy=strategy,
                    strategy_kwargs=skwargs,
                    se_threshold=0.0,  # unused when stop_early=False
                    max_items=qlen,
                    stop_early=False,
                )

    return recs


# -----------------------------------------------------------------------------
# Track C: depression SE sweep (largest_only / size_sweep / both)
# -----------------------------------------------------------------------------
def run_track_C(
    *,
    found: Dict[Tuple[str, str, Optional[int]], str],
    theta_true_list: np.ndarray,
    theta_seed: int,
    strategies: List[Tuple[str, Dict[str, Any]]],
    se_thresholds: List[float],
    mode: str = "both",  # "largest_only" | "size_sweep" | "both"
    size_sweep_sizes: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Track C: depression stopping-rule analysis via SE sweep.
    - largest_only: baseline/rewritten(20) + generated/aig(largest available)
    - size_sweep: generated/aig across sizes (if files exist)
    """
    track = "C_se_threshold_sweep_depression"
    scale = "depression"
    recs: List[Dict[str, Any]] = []

    base_len = QUALITY_LEN_BY_SCALE["depression"]  # 20

    # C1: largest-only
    if mode in ("largest_only", "both"):
        gen_k = pick_largest_available_size(found, scale, "generated", SIZES)
        aig_k = pick_largest_available_size(found, scale, "aig", SIZES)

        candidates: List[Tuple[str, int, bool]] = [
            ("baseline", base_len, True),
            ("rewritten", base_len, True),
        ]
        if gen_k is not None:
            candidates.append(("generated", gen_k, False))
        if aig_k is not None:
            candidates.append(("aig", aig_k, False))

        for method, k, allow_none in candidates:
            bank_path = resolve_bank_path(
                found, scale, method, k, allow_size_none=allow_none
            )
            if bank_path is None:
                print(
                    f"[SKIP] {track}(largest_only): missing bank file: ({scale}, {method}, {k})"
                )
                continue

            for th in se_thresholds:
                for strategy, skwargs in strategies:
                    recs += run_bank_for_subjects(
                        track=track,
                        scale=scale,
                        method=method,
                        bank_size=k,
                        bank_path=bank_path,
                        theta_true_list=theta_true_list,
                        theta_seed=theta_seed,
                        strategy=strategy,
                        strategy_kwargs=skwargs,
                        se_threshold=float(th),
                        max_items=int(k),
                        stop_early=True,
                        extra={"C_variant": "largest_only"},
                    )

    # C2: size-sweep
    if mode in ("size_sweep", "both"):
        if size_sweep_sizes is None:
            size_sweep_sizes = [20, 50, 100, 200, 500]

        for method in ["generated", "aig"]:
            for k in size_sweep_sizes:
                if k not in SIZES_BY_SCALE["depression"]:
                    continue
                bank_path = resolve_bank_path(
                    found, scale, method, k, allow_size_none=False
                )
                if bank_path is None:
                    print(
                        f"[SKIP] {track}(size_sweep): missing bank file: ({scale}, {method}, {k})"
                    )
                    continue

                for th in se_thresholds:
                    for strategy, skwargs in strategies:
                        recs += run_bank_for_subjects(
                            track=track,
                            scale=scale,
                            method=method,
                            bank_size=k,
                            bank_path=bank_path,
                            theta_true_list=theta_true_list,
                            theta_seed=theta_seed,
                            strategy=strategy,
                            strategy_kwargs=skwargs,
                            se_threshold=float(th),
                            max_items=int(k),
                            stop_early=True,
                            extra={"C_variant": "size_sweep"},
                        )

    return recs


# -----------------------------------------------------------------------------
# Saving helpers: split summaries and pivots
# -----------------------------------------------------------------------------
def save_split_summaries(summary: pd.DataFrame, out_dir: Path) -> None:
    split_dir = out_dir / "summary_by_strategy"
    split_dir.mkdir(parents=True, exist_ok=True)

    if "strategy" not in summary.columns:
        print("[WARN] summary has no 'strategy' column. skip split.")
        return

    for strat, sub in summary.groupby("strategy"):
        (split_dir / f"summary_{strat}.csv").write_text(
            sub.to_csv(index=False), encoding="utf-8"
        )

    print(f"[SAVED] split summaries: {split_dir}")


def save_pivots(summary: pd.DataFrame, out_dir: Path) -> None:
    pivot_dir = out_dir / "pivots_by_strategy"
    pivot_dir.mkdir(parents=True, exist_ok=True)

    if "strategy" not in summary.columns:
        return

    metrics = ["RMSE", "Corr", "Avg_Items", "DoneRate_SE", "Mean_Final_SE"]
    needed_cols = {"track", "scale", "method", "se_threshold", "bank_size", "strategy"}

    if not needed_cols.issubset(set(summary.columns)):
        print("[WARN] summary missing cols for pivots. skip pivots.")
        return

    for strat, sub in summary.groupby("strategy"):
        for m in metrics:
            if m not in sub.columns:
                continue
            pv = sub.pivot_table(
                index=["track", "scale", "method", "se_threshold"],
                columns="bank_size",
                values=m,
                aggfunc="first",
            )
            pv.to_csv(pivot_dir / f"{m}_{strat}.csv")

    print(f"[SAVED] pivots: {pivot_dir}")


# -----------------------------------------------------------------------------
# Optional: simple figures (summary-level)
# -----------------------------------------------------------------------------
def make_figures(summary: pd.DataFrame, out_dir: Path) -> None:
    """
    Minimal plotting to keep it readable:
      - Track A: per (scale, strategy, se_threshold): RMSE vs bank_size (methods overlay)
      - Track B: per (scale, strategy): RMSE bar (methods)
      - Track C (largest_only): per (strategy): RMSE vs se_threshold (methods overlay)
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available: {e}")
        return

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Track A ---
    subA = summary[summary["track"] == "A_main_size_sweep"].copy()
    if not subA.empty:
        for (scale, strat, se), g in subA.groupby(
            ["scale", "strategy", "se_threshold"]
        ):
            g2 = g.sort_values("bank_size")
            plt.figure()
            for method, gg in g2.groupby("method"):
                gg = gg.sort_values("bank_size")
                plt.plot(gg["bank_size"], gg["RMSE"], marker="o", label=method)
            plt.xlabel("bank_size")
            plt.ylabel("RMSE")
            plt.title(f"Track A RMSE vs bank_size | {scale} | {strat} | SE={se}")
            plt.legend()
            base = f"A_RMSE_{scale}_{strat}_SE{se}".replace(".", "p")
            plt.savefig(fig_dir / f"{base}.png", bbox_inches="tight")
            plt.savefig(fig_dir / f"{base}.pdf", bbox_inches="tight")
            plt.close()

            plt.figure()
            for method, gg in g2.groupby("method"):
                gg = gg.sort_values("bank_size")
                plt.plot(gg["bank_size"], gg["Avg_Items"], marker="o", label=method)
            plt.xlabel("bank_size")
            plt.ylabel("Avg_Items")
            plt.title(f"Track A Avg_Items vs bank_size | {scale} | {strat} | SE={se}")
            plt.legend()
            base = f"A_ITEMS_{scale}_{strat}_SE{se}".replace(".", "p")
            plt.savefig(fig_dir / f"{base}.png", bbox_inches="tight")
            plt.savefig(fig_dir / f"{base}.pdf", bbox_inches="tight")
            plt.close()

    # --- Track B ---
    subB = summary[summary["track"] == "B_quality_fixed_length"].copy()
    if not subB.empty:
        for (scale, strat), g in subB.groupby(["scale", "strategy"]):
            g2 = g.sort_values("method")
            plt.figure()
            plt.bar(g2["method"], g2["RMSE"])
            plt.xlabel("method")
            plt.ylabel("RMSE")
            plt.title(f"Track B RMSE (fixed length) | {scale} | {strat}")
            plt.xticks(rotation=25, ha="right")
            base = f"B_RMSE_{scale}_{strat}"
            plt.savefig(fig_dir / f"{base}.png", bbox_inches="tight")
            plt.savefig(fig_dir / f"{base}.pdf", bbox_inches="tight")
            plt.close()

    # --- Track C: largest_only only (cleanest) ---
    subC = summary[(summary["track"] == "C_se_threshold_sweep_depression")].copy()
    if "C_variant" in subC.columns:
        subC = subC[subC["C_variant"] == "largest_only"]
    if not subC.empty:
        for strat, g in subC.groupby("strategy"):
            g2 = g.sort_values("se_threshold")
            plt.figure()
            for method, gg in g2.groupby("method"):
                gg = gg.sort_values("se_threshold")
                plt.plot(gg["se_threshold"], gg["RMSE"], marker="o", label=method)
            plt.xlabel("se_threshold")
            plt.ylabel("RMSE")
            plt.title(f"Track C (largest_only) RMSE vs SE | depression | {strat}")
            plt.legend()
            base = f"C_RMSE_dep_{strat}"
            plt.savefig(fig_dir / f"{base}.png", bbox_inches="tight")
            plt.savefig(fig_dir / f"{base}.pdf", bbox_inches="tight")
            plt.close()

            plt.figure()
            for method, gg in g2.groupby("method"):
                gg = gg.sort_values("se_threshold")
                plt.plot(gg["se_threshold"], gg["Avg_Items"], marker="o", label=method)
            plt.xlabel("se_threshold")
            plt.ylabel("Avg_Items")
            plt.title(f"Track C (largest_only) Avg_Items vs SE | depression | {strat}")
            plt.legend()
            base = f"C_ITEMS_dep_{strat}"
            plt.savefig(fig_dir / f"{base}.png", bbox_inches="tight")
            plt.savefig(fig_dir / f"{base}.pdf", bbox_inches="tight")
            plt.close()

    print(f"[SAVED] figures: {fig_dir}")


# -----------------------------------------------------------------------------
# CLI parsing helpers
# -----------------------------------------------------------------------------
def _parse_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def audit_banks_for_track_A(
    found: Dict[Tuple[str, str, Optional[int]], str],
    *,
    fail_fast: bool = False,
    check_counts: bool = True,
) -> None:
    """
    Track A (scale, method, size).
    - size sweep methods: generated, aig, rewritten (Table2)
    - baseline: scale QUALITY_LEN_BY_SCALE만 reference
    """
    required_methods_sweep = ["generated", "aig", "rewritten"]
    missing = []

    # 1) size sweep: generated/aig/rewritten
    for scale in SCALES:
        for method in required_methods_sweep:
            for k in SIZES_BY_SCALE[scale]:
                if (scale, method, k) not in found:
                    missing.append((scale, method, k))

    # 2) baseline reference: original length만
    for scale in SCALES:
        qlen = QUALITY_LEN_BY_SCALE[scale]
        # baseline size None
        if (scale, "baseline", qlen) not in found and (
            scale,
            "baseline",
            None,
        ) not in found:
            missing.append((scale, "baseline", qlen))

    print("\n" + "=" * 80)
    print("[AUDIT] Track A bank coverage check")
    print(f"[AUDIT] BANK_DIR = {BANK_DIR}")
    print(f"[AUDIT] discovered files = {len(found)}")
    if not missing:
        print("[AUDIT] OK: all required banks for Track A are present.")
    else:
        print(f"[AUDIT] MISSING ({len(missing)}):")
        for x in missing[:200]:
            print("  -", x)
        if len(missing) > 200:
            print(f"  ... and {len(missing) - 200} more")

    zero_bytes = []
    for (scale, method, size), rel in found.items():
        p = ROOT / rel
        try:
            if p.exists() and p.stat().st_size == 0:
                zero_bytes.append(rel)
        except Exception:
            pass
    if zero_bytes:
        print(f"[AUDIT] ZERO-BYTE files ({len(zero_bytes)}):")
        for z in zero_bytes:
            print("  -", z)

    insufficient = []
    if check_counts:
        # Track A
        required_keys = []

        # size sweep: generated/aig/rewritten
        for scale in SCALES:
            for method in ["generated", "aig", "rewritten"]:
                for k in SIZES_BY_SCALE[scale]:
                    required_keys.append((scale, method, k))

        # baseline reference: scale qlen (None count size)
        for scale in SCALES:
            qlen = QUALITY_LEN_BY_SCALE[scale]
            required_keys.append((scale, "baseline", qlen))

        # found
        for (scale, method, size) in required_keys:
            rel = found.get((scale, method, size))
            if rel is None:
                # missing
                continue
            try:
                items = load_item_bank_flexible(rel)
                n = len(items)
                if n < size:
                    insufficient.append((scale, method, size, n, rel))
            except Exception as e:
                insufficient.append((scale, method, size, -1, f"{rel} (load_error: {e})"))
    if insufficient:
        print(f"[AUDIT] INSUFFICIENT COUNT ({len(insufficient)}):")
        for scale, method, k, n, rel in insufficient[:200]:
            print(f"  - {scale}/{method} k={k}: n={n} ({rel})")
        if len(insufficient) > 200:
            print(f"  ... and {len(insufficient) - 200} more")
    else:
        if check_counts:
            print("[AUDIT] OK: all required banks have sufficient item counts.")

    print("=" * 80 + "\n")

    if fail_fast and (missing or insufficient):
        raise RuntimeError("Bank audit failed (missing or insufficient items). See audit above.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--n_subjects", type=int, default=500)

    parser.add_argument("--theta_seed", type=int, default=42)

    parser.add_argument("--theta_pool_seed", type=int, default=42)

    parser.add_argument("--theta_pool_path", type=str, default="")

    # Strategy controls
    parser.add_argument(
        "--strategies",
        type=str,
        default="MFI,RANDOMESQUE,ASTRAT_MFI",
        help="comma-separated strategies: MFI,RANDOMESQUE,ASTRAT_MFI",
    )
    parser.add_argument("--randomesque_top_k", type=int, default=3)
    parser.add_argument("--astrat_n_strata", type=int, default=4)
    parser.add_argument(
        "--scales",
        type=str,
        default="depression,anxiety,autism",
        help="comma-separated subset of {depression,anxiety,autism}",
    )
    # Track A SE sweep controls
    parser.add_argument("--A_se_default", type=str, default="0.45")
    parser.add_argument("--A_se_dep", type=str, default="0.45,0.60")

    # Track C SE sweep list
    parser.add_argument("--se_sweep", type=str, default="0.70,0.60,0.50,0.45")

    parser.add_argument(
        "--C_mode",
        type=str,
        default="both",
        choices=["largest_only", "size_sweep", "both"],
    )

    parser.add_argument(
        "--C_sizes",
        type=str,
        default="20,50,75,100,150,200",
        help="sizes for Track C size_sweep variant",
    )

    parser.add_argument("--make_figures", action="store_true")

    parser.add_argument("--run_A", action="store_true")
    parser.add_argument("--run_B", action="store_true")
    parser.add_argument("--run_C", action="store_true")
    parser.add_argument("--run_all", action="store_true")

    args = parser.parse_args()

    global SCALES

    requested = [x.strip().lower() for x in args.scales.split(",") if x.strip()]
    allowed = {"depression", "anxiety", "autism"}
    bad = [x for x in requested if x not in allowed]
    if bad:
        raise ValueError(f"--scales has invalid entries: {bad} (allowed={sorted(allowed)})")
    SCALES = requested
    print(f"[CONFIG] scales={SCALES}")
    # ✅ out_dir seed (seed sweep)
    out_dir = ROOT / "plots" / f"v1_final_seed{args.theta_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ✅ theta pool path
    if not args.theta_pool_path:
        args.theta_pool_path = f"data/theta_pools/theta_pool_{args.n_subjects}_seed{args.theta_pool_seed}.npy"

    run_A = args.run_A or args.run_all
    run_B = args.run_B or args.run_all
    run_C = args.run_C or args.run_all
    if not (run_A or run_B or run_C):
        run_A = run_B = run_C = True

    strategies = build_strategy_specs(
        args.strategies, args.randomesque_top_k, args.astrat_n_strata
    )

    A_se_default = _parse_floats(args.A_se_default)
    A_se_dep = _parse_floats(args.A_se_dep)
    C_se_thresholds = _parse_floats(args.se_sweep)
    C_sizes = _parse_ints(args.C_sizes)

    print(f"[CONFIG] n_subjects={args.n_subjects}")
    print(f"[CONFIG] theta_seed (run randomness)={args.theta_seed}")
    print(f"[CONFIG] theta_pool_seed (fixed subjects)={args.theta_pool_seed}")
    print(f"[CONFIG] theta_pool_path={args.theta_pool_path}")

    found = discover_banks()
    audit_banks_for_track_A(found, fail_fast=True, check_counts=True)

    theta_true_list = get_theta_pool(
        args.n_subjects, args.theta_pool_path, args.theta_pool_seed
    )

    # ------
    all_recs: List[Dict[str, Any]] = []
    if run_A:
        all_recs += run_track_A(
            found=found,
            theta_true_list=theta_true_list,
            theta_seed=args.theta_seed,
            strategies=strategies,
            A_se_default=A_se_default,
            A_se_dep=A_se_dep,
        )

    if run_B:
        all_recs += run_track_B(
            found=found,
            theta_true_list=theta_true_list,
            theta_seed=args.theta_seed,
            strategies=strategies,
        )

    if run_C:
        all_recs += run_track_C(
            found=found,
            theta_true_list=theta_true_list,
            theta_seed=args.theta_seed,
            strategies=strategies,
            se_thresholds=C_se_thresholds,
            mode=args.C_mode,
            size_sweep_sizes=C_sizes,
        )

    if not all_recs:
        print("[DONE] No records generated.")
        return

    df = pd.DataFrame(all_recs)
    df.to_csv(out_dir / "results_raw.csv", index=False)

    if "C_variant" not in df.columns:
        df["C_variant"] = "NA"
    else:
        df["C_variant"] = df["C_variant"].fillna("NA")

    group_cols = [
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
    ]
    summary = compute_summary(df, group_cols=group_cols)
    summary.to_csv(out_dir / "summary.csv", index=False)

    save_split_summaries(summary, out_dir)
    save_pivots(summary, out_dir)
    if args.make_figures:
        make_figures(summary, out_dir)

    print(summary)


if __name__ == "__main__":
    main()
