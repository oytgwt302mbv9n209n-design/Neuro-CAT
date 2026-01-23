# mental_health_gen/analysis/summarize_v2_batch_eval.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: int = -1) -> int:
    try:
        return int(x)
    except Exception:
        return default


def quantiles(
    arr: np.ndarray, qs: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if arr.size == 0:
        for q in qs:
            out[f"q{int(q*100):02d}"] = float("nan")
        return out
    vals = np.quantile(arr, qs)
    for q, v in zip(qs, vals):
        out[f"q{int(q*100):02d}"] = float(v)
    return out


def summarize(rows: List[Dict[str, Any]], bin_edges: List[float]) -> None:
    if not rows:
        print("No rows found.")
        return

    # Normalize arrays
    theta_true = np.array([safe_float(r.get("theta_true")) for r in rows], dtype=float)
    theta_hat = np.array([safe_float(r.get("theta_hat")) for r in rows], dtype=float)
    se = np.array([safe_float(r.get("se")) for r in rows], dtype=float)
    step = np.array([safe_int(r.get("step")) for r in rows], dtype=int)
    done = np.array([bool(r.get("done", False)) for r in rows], dtype=bool)
    reason = [str(r.get("reason", "")) for r in rows]
    scale = rows[0].get("scale", "unknown")
    tag = rows[0].get("tag", "unknown")

    n = len(rows)
    n_done = int(done.sum())
    done_rate = n_done / n

    # Core metrics
    err = theta_hat - theta_true
    rmse = float(np.sqrt(np.mean(err**2))) if n > 0 else float("nan")
    mae = float(np.mean(np.abs(err))) if n > 0 else float("nan")
    corr = float(np.corrcoef(theta_true, theta_hat)[0, 1]) if n > 1 else float("nan")

    print(f"\n=== V2 batch_eval summary ===")
    print(f"tag={tag}  scale={scale}  n={n}")
    print(f"done_rate={done_rate:.3f} ({n_done}/{n})")
    print(f"RMSE(theta_hat vs theta_true)={rmse:.4f}  MAE={mae:.4f}  Corr={corr:.4f}")
    print(f"SE mean={float(np.mean(se)):.4f}  median={float(np.median(se)):.4f}")
    print(f"Steps mean={float(np.mean(step)):.2f}  median={float(np.median(step)):.2f}")

    # Step quantiles
    q_step = quantiles(step.astype(float))
    print("\n[step quantiles]")
    print("  " + "  ".join([f"{k}={v:.2f}" for k, v in q_step.items()]))

    # Reason counts
    from collections import Counter

    rc = Counter(reason)
    print("\n[stop reasons]")
    for k, v in rc.most_common():
        print(f"  {k}: {v}")

    # Bin analysis: by theta_true bins
    edges = np.array(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        print("\n[theta bins] skipped (invalid edges)")
        return

    print("\n[by theta_true bins]")
    # bins: [e0,e1), ... last includes right edge
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i < len(edges) - 2:
            mask = (theta_true >= lo) & (theta_true < hi)
            label = f"[{lo:.1f},{hi:.1f})"
        else:
            mask = (theta_true >= lo) & (theta_true <= hi)
            label = f"[{lo:.1f},{hi:.1f}]"

        m = int(mask.sum())
        if m == 0:
            print(f"  {label}: n=0")
            continue

        rmse_b = float(np.sqrt(np.mean((theta_hat[mask] - theta_true[mask]) ** 2)))
        mae_b = float(np.mean(np.abs(theta_hat[mask] - theta_true[mask])))
        step_mean_b = float(np.mean(step[mask]))
        step_med_b = float(np.median(step[mask]))
        done_rate_b = float(np.mean(done[mask]))
        se_med_b = float(np.median(se[mask]))

        print(
            f"  {label}: n={m:3d}  done={done_rate_b:.2f}  "
            f"step(mean/med)={step_mean_b:.2f}/{step_med_b:.2f}  "
            f"SE(med)={se_med_b:.3f}  RMSE={rmse_b:.3f}  MAE={mae_b:.3f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in", dest="in_path", required=True, help="Path to v2_batch_eval.jsonl"
    )
    ap.add_argument(
        "--theta_bins",
        type=str,
        default="-4,-2,-1,0,1,2,4",
        help="Comma-separated bin edges for theta_true (default: -4,-2,-1,0,1,2,4)",
    )
    args = ap.parse_args()

    path = Path(args.in_path)
    rows = load_jsonl(path)

    edges = [float(x.strip()) for x in args.theta_bins.split(",") if x.strip()]
    summarize(rows, edges)


if __name__ == "__main__":
    main()
