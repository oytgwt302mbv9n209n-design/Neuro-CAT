# mental_health_gen/pipelines/v2_realtime_cat/batch_eval.py
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from mental_health_gen.pipelines.v2_realtime_cat.run import (
    _resolve_calibrated_bank_path,
    make_initial_state,
    run_full_graph,
)

DEFAULT_MAX_STEPS = {
    "depression": 20,
    "anxiety": 50,
    "autism": 50,
}


def sample_thetas(theta_mode: str, n: int, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    if theta_mode == "normal":
        xs = rng.normal(0.0, 1.0, size=n)
        xs = np.clip(xs, -4.0, 4.0)
        return [float(x) for x in xs]
    if theta_mode == "grid":
        xs = np.linspace(-3.0, 3.0, n)
        return [float(x) for x in xs]
    raise ValueError(f"Unknown theta_mode={theta_mode}")


def load_theta_pool(theta_pool_path: str, n_subjects: int, seed: int) -> List[float]:
    p = Path(theta_pool_path)
    if not p.exists():
        raise FileNotFoundError(f"theta_pool_path not found: {p}")

    suffix = p.suffix.lower()
    pool: List[float] = []

    if suffix == ".npy":
        arr = np.load(str(p))
        arr = np.asarray(arr).reshape(-1)
        pool = [float(x) for x in arr.tolist()]

    elif suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("theta_pool json must be a list of numbers")
        pool = [float(x) for x in data]

    elif suffix == ".jsonl":
        lines = p.read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, (int, float)):
                pool.append(float(obj))
            elif isinstance(obj, dict) and "theta" in obj:
                pool.append(float(obj["theta"]))
            else:
                raise ValueError(
                    "theta_pool jsonl must be number per line or {'theta': number}"
                )

    else:
        # .txt/.csv etc: one number per line
        lines = p.read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            token = line.split(",")[0].strip()
            pool.append(float(token))

    pool = [float(np.clip(x, -4.0, 4.0)) for x in pool]
    if len(pool) == 0:
        raise ValueError("theta_pool is empty after loading")

    rng = np.random.default_rng(seed)
    n = min(n_subjects, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[int(i)] for i in idx]


def _maybe_reset_bank(dimension: str) -> None:
    try:
        from mental_health_gen.calibration.itemprovider import (
            cat_reset_bank,
        )  # type: ignore

        cat_reset_bank(dimension=dimension)
        print(f"[bank] reset_bank OK (dimension={dimension})", flush=True)
    except Exception as e:
        print(f"[bank] reset_bank skipped: {repr(e)}", flush=True)


def _apply_v2_knobs(
    state: Dict[str, Any],
    *,
    args: argparse.Namespace,
    calibrated_bank_path: str,
    personas: Dict[str, str],
) -> None:
    """
    Inject V2 runtime knobs into state without requiring run.py changes.
    """
    # top-level
    state["personas"] = personas
    state["gen_output_irt"] = bool(args.gen_output_irt)

    # target-level knobs (generation + calibration + evaluation)
    tgt = state.get("target", {}) or {}
    tgt.update(
        {
            # CAT dynamic targeting
            "b_center": 0.0,
            "b_width": float(args.b_width),
            "b_floor": float(
                args.b_floor
            ),  # NOTE: generation_node must use this if you want it enforced
            "a_min": float(args.a_min),
            "a_max": float(args.a_max),
            # generation runtime knobs
            "use_semantic_filter": bool(args.use_semantic_filter),
            "quality_threshold": float(args.quality_threshold),
            "min_kept": int(args.min_kept),
            "gen_verbose": bool(args.gen_verbose),
            # calibration runtime knobs
            "n_patients": int(args.n_patients),
            "require_converged": bool(args.require_converged),
            # evaluation bank-first knobs
            "bank_limit": int(args.bank_limit),
            # generation planner reference bank path
            "calibrated_bank_path": calibrated_bank_path,
        }
    )
    state["target"] = tgt


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--scale", type=str, choices=["depression", "anxiety", "autism"], required=True
    )
    ap.add_argument(
        "--theta_mode", type=str, choices=["normal", "grid"], default="normal"
    )
    ap.add_argument("--n_subjects", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--se_threshold", type=float, default=0.45)
    ap.add_argument("--max_steps", type=int, default=None)

    ap.add_argument("--strategy", type=str, default="MFI")
    ap.add_argument("--strategy_kwargs_json", type=str, default="{}")

    # v2 knobs
    ap.add_argument("--b_width", type=float, default=0.4)
    ap.add_argument("--b_floor", type=float, default=-2.0)
    ap.add_argument("--a_min", type=float, default=1.0)
    ap.add_argument("--a_max", type=float, default=5.0)

    ap.add_argument("--n_patients", type=int, default=120)

    # IMPORTANT: this default should match your intention
    ap.add_argument(
        "--require_converged",
        action="store_true",
        help="If set, filter to only converged calibrated items (can reduce available candidates).",
    )

    ap.add_argument("--use_semantic_filter", action="store_true")
    ap.add_argument("--quality_threshold", type=float, default=0.45)
    ap.add_argument("--min_kept", type=int, default=1)
    ap.add_argument("--gen_verbose", action="store_true")
    ap.add_argument("--gen_output_irt", action="store_true")

    ap.add_argument("--bank_limit", type=int, default=300)
    ap.add_argument("--reset_bank_each_subject", action="store_true")

    ap.add_argument("--tag", type=str, default="batch")
    ap.add_argument(
        "--out", type=str, default="mental_health_gen/outputs/v2_batch_eval.jsonl"
    )

    # This is the one you asked about:
    ap.add_argument(
        "--calibrated_bank_path",
        type=str,
        default=None,
        help="Path to calibrated item bank files for generation planner (dir or file). Use v3 dir here.",
    )

    ap.add_argument("--theta_pool_path", type=str, default=None)

    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--flush_every", type=int, default=1)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--fail_fast", action="store_true")

    ap.add_argument("--recursion_limit", type=int, default=2000)

    args = ap.parse_args()

    max_steps = (
        args.max_steps if args.max_steps is not None else DEFAULT_MAX_STEPS[args.scale]
    )

    # strategy kwargs parse
    try:
        strategy_kwargs = json.loads(args.strategy_kwargs_json or "{}")
        if not isinstance(strategy_kwargs, dict):
            raise ValueError
    except Exception as e:
        raise ValueError(
            "--strategy_kwargs_json must be a JSON object like '{\"top_k\":3}'"
        ) from e

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # theta_true sampling
    if args.theta_pool_path:
        thetas = load_theta_pool(args.theta_pool_path, args.n_subjects, args.seed)
        n_subjects = len(thetas)
    else:
        thetas = sample_thetas(args.theta_mode, args.n_subjects, args.seed)
        n_subjects = args.n_subjects

    raw_bank_path = (
        args.calibrated_bank_path
        or f"mental_health_gen/data/item_bank/{args.scale}_irt_item_bank.jsonl"
    )
    resolved_bank_file = _resolve_calibrated_bank_path(args.scale, raw_bank_path)

    print("[batch] calibrated_bank_path input:", raw_bank_path, flush=True)
    print("[batch] calibrated_bank_file resolved:", resolved_bank_file, flush=True)

    # Personas (must exist on disk if calibration uses them)
    personas = {
        "depression": "mental_health_gen/data/patient_profiles/depression_profiles_120.jsonl",
        "anxiety": "mental_health_gen/data/patient_profiles/anxiety_profiles_120.jsonl",
        "autism": "mental_health_gen/data/patient_profiles/autism_profiles_120.jsonl",
    }

    # warmup
    if args.warmup:
        if args.reset_bank_each_subject:
            _maybe_reset_bank(dimension=args.scale)

        w_theta = thetas[0]
        w_state = make_initial_state(
            seed=args.seed,
            theta_true=w_theta,
            se_threshold=args.se_threshold,
            max_steps=max_steps,
            strategy=args.strategy,
            strategy_kwargs=strategy_kwargs,
            scale=args.scale,
            response_type="binary",
            theta_hat=0.0,
            se=999.0,
            step=0,
        )
        _apply_v2_knobs(
            w_state,
            args=args,
            calibrated_bank_path=resolved_bank_file,
            personas=personas,
        )

        print(f"[warmup] scale={args.scale} theta_true={w_theta:.3f}", flush=True)
        _ = run_full_graph(
            w_state,
            debug=False,
            recursion_limit=args.recursion_limit,
            print_mermaid=False,
        )
        print("[warmup] done", flush=True)

    t0 = time.time()
    ema_sec: Optional[float] = None

    import sys

    with out_path.open("w", encoding="utf-8") as f:
        pbar = tqdm(
            range(n_subjects),
            desc=f"batch_eval({args.scale})",
            unit="subj",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True,
        )

        for i in pbar:
            theta_true = thetas[i]
            subj_start = time.time()

            if args.reset_bank_each_subject:
                _maybe_reset_bank(dimension=args.scale)

            init_state = make_initial_state(
                seed=args.seed + i,
                theta_true=theta_true,
                se_threshold=args.se_threshold,
                max_steps=max_steps,
                strategy=args.strategy,
                strategy_kwargs=strategy_kwargs,
                scale=args.scale,
                response_type="binary",
                theta_hat=0.0,
                se=999.0,
                step=0,
            )
            _apply_v2_knobs(
                init_state,
                args=args,
                calibrated_bank_path=resolved_bank_file,
                personas=personas,
            )

            try:
                final_state = run_full_graph(
                    init_state,
                    debug=False,
                    recursion_limit=args.recursion_limit,
                    print_mermaid=False,
                )
                fisher_infos = final_state.get("fisher_infos", []) or []
                avg_fisher_info = (
                    float(np.mean(fisher_infos)) if fisher_infos else float("nan")
                )

                rec: Dict[str, Any] = {
                    "tag": args.tag,
                    "scale": args.scale,
                    "theta_mode": args.theta_mode,
                    "seed_base": args.seed,
                    "subject_idx": i,
                    "theta_true": float(theta_true),
                    "theta_hat": float(final_state.get("theta_hat", 0.0)),
                    "se": float(final_state.get("se", 999.0)),
                    "step": int(final_state.get("step", 0)),
                    "done": bool(final_state.get("done", False)),
                    "reason": final_state.get("reason", ""),
                    "n_responses": len(final_state.get("responses", []) or []),
                    "avg_fisher_info": avg_fisher_info,
                    "strategy": args.strategy,
                    "strategy_kwargs": strategy_kwargs,
                    # snapshot knobs
                    "b_width": float(args.b_width),
                    "b_floor": float(args.b_floor),
                    "a_min": float(args.a_min),
                    "a_max": float(args.a_max),
                    "n_patients": int(args.n_patients),
                    "require_converged": bool(args.require_converged),
                    "use_semantic_filter": bool(args.use_semantic_filter),
                    "quality_threshold": float(args.quality_threshold),
                    "min_kept": int(args.min_kept),
                    "bank_limit": int(args.bank_limit),
                    "reset_bank_each_subject": bool(args.reset_bank_each_subject),
                    "calibrated_bank_path": resolved_bank_file,
                    "recursion_limit": int(args.recursion_limit),
                }

            except Exception as e:
                rec = {
                    "tag": args.tag,
                    "scale": args.scale,
                    "theta_mode": args.theta_mode,
                    "seed_base": args.seed,
                    "subject_idx": i,
                    "theta_true": float(theta_true),
                    "strategy": args.strategy,
                    "strategy_kwargs": strategy_kwargs,
                    "calibrated_bank_path": resolved_bank_file,
                    "error": repr(e),
                }
                pbar.write(
                    f"[error] subj={i} theta_true={theta_true:.3f} err={repr(e)}"
                )
                if args.fail_fast:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    raise

            subj_sec = time.time() - subj_start
            ema_sec = subj_sec if ema_sec is None else (0.9 * ema_sec + 0.1 * subj_sec)
            remaining = n_subjects - (i + 1)
            eta_sec = remaining * (ema_sec or 0.0)

            pbar.set_postfix(
                last=f"{subj_sec:.1f}s",
                avg=f"{(ema_sec or 0.0):.1f}s",
                eta=f"{eta_sec/60:.1f}m",
            )

            f.write(json.dumps(rec) + "\n")
            if args.flush_every > 0 and ((i + 1) % args.flush_every == 0):
                f.flush()

            if args.log_every > 0 and ((i + 1) % args.log_every == 0):
                elapsed = time.time() - t0
                pbar.write(
                    f"[progress] {i+1}/{n_subjects} "
                    f"elapsed={elapsed/60:.1f}m last={subj_sec:.1f}s avg={(ema_sec or 0.0):.1f}s "
                    f"eta={eta_sec/60:.1f}m out={out_path}"
                )

    total = time.time() - t0
    print(
        f"✅ wrote {n_subjects} rows to {out_path} "
        f"(scale={args.scale}, max_steps={max_steps}, total={total/60:.1f}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
