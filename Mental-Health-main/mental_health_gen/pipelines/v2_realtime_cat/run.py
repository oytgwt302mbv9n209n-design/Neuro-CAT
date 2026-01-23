# mental_health_gen/pipelines/v2_realtime_cat/run.py
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, cast

# Ensure project root on sys.path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mental_health_gen.pipelines.v2_realtime_cat.graph import build_graph
from mental_health_gen.pipelines.v2_realtime_cat.state import CATState


def _resolve_calibrated_bank_path(
    scale: str, calibrated_bank_path: Optional[str]
) -> str:
    """
    Accept either:
      - file path to a calibrated jsonl
      - directory that contains calibrated jsonl files
    ...
    """
    default_file = f"mental_health_gen/data/item_bank/{scale}_irt_item_bank.jsonl"
    raw = calibrated_bank_path or default_file

    p = Path(raw)
    # Make relative paths stable across servers: resolve from PROJECT_ROOT
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()

    if not p.exists():
        raise FileNotFoundError(f"calibrated_bank_path not found: {p} (scale={scale})")

    if p.is_file():
        return str(p)

    dirp = p
    candidates = [
        dirp / f"{scale}_generated_calibrated.jsonl",
        dirp / f"{scale}_baseline_calibrated.jsonl",
    ]
    for fp in candidates:
        if fp.exists() and fp.is_file():
            return str(fp)

    globbed = sorted(dirp.glob(f"{scale}_*_calibrated.jsonl"))
    if globbed:
        return str(globbed[0])

    raise FileNotFoundError(
        f"Directory {dirp} does not contain any '{scale}_*_calibrated.jsonl' files.\n"
        f"Expected one of:\n"
        f"  - {scale}_generated_calibrated.jsonl\n"
        f"  - {scale}_baseline_calibrated.jsonl\n"
        f"Or generally: {scale}_*_calibrated.jsonl"
    )


def make_initial_state(
    *,
    seed: int,
    theta_true: Optional[float],
    se_threshold: float,
    max_steps: int,
    strategy: str,
    strategy_kwargs: Dict[str, Any],
    scale: str,
    response_type: str,
    theta_hat: float = 0.0,
    se: float = 999.0,
    step: int = 0,
    # --- dynamic target knobs ---
    b_center: float = 0.0,
    b_width: float = 0.4,
    b_floor: float = -2.0,
    a_min: float = 1.0,
    a_max: float = 5.0,
    # --- generation knobs ---
    gen_output_irt: bool = False,
    use_semantic_filter: bool = False,
    quality_threshold: float = 0.45,
    min_kept: int = 1,
    gen_verbose: bool = False,
    calibrated_bank_path: Optional[str] = None,
    # --- calibration knobs ---
    n_patients: int = 120,
    require_converged: bool = False,
    # --- evaluation(bank-first) knobs ---
    bank_limit: int = 300,
    generated_seen_path: str = "generated_seen.txt",
    personas: Optional[Dict[str, str]] = None,
) -> CATState:
    """
    Backward-compatible initializer.
    - Keeps keyword-only style, but provides defaults so callers (batch_eval) won't break.
    - calibrated_bank_path can be:
        * None -> uses default bank
        * file path
        * directory -> resolved by _resolve_calibrated_bank_path()
    """
    # personas default
    if personas is None:
        personas = {
            "depression": "mental_health_gen/data/patient_profiles/depression_profiles.jsonl",
            "anxiety": "mental_health_gen/data/patient_profiles/anxiety_profiles.jsonl",
            "autism": "mental_health_gen/data/patient_profiles/autism_profiles.jsonl",
        }

    # resolve calibrated bank to a FILE (not directory)
    resolved_bank_file = _resolve_calibrated_bank_path(scale, calibrated_bank_path)

    state: CATState = {
        # running stats
        "theta_hat": float(theta_hat),
        "se": float(se),
        "step": int(step),
        "done": False,
        "reason": "init",
        # config
        "seed": int(seed),
        "strategy": str(strategy),
        "strategy_kwargs": dict(strategy_kwargs),
        "se_threshold": float(se_threshold),
        "max_steps": int(max_steps),
        "gen_output_irt": bool(gen_output_irt),
        # io buffers
        "generated_items": [],
        "calibrated_items": [],
        "responses": [],
        "fisher_infos": [],
        "_cache": {},
        "personas": dict(personas),
        "model_path": os.environ.get("MODEL_PATH"),
        # target knobs
        "target": {
            "scale": str(scale),
            "response_type": str(response_type),
            "b_center": float(b_center),
            "b_width": float(b_width),
            "b_floor": float(b_floor),
            "a_min": float(a_min),
            "a_max": float(a_max),
            "use_semantic_filter": bool(use_semantic_filter),
            "quality_threshold": float(quality_threshold),
            "min_kept": int(min_kept),
            "gen_verbose": bool(gen_verbose),
            "calibrated_bank_path": str(resolved_bank_file),
            "n_patients": int(n_patients),
            "require_converged": bool(require_converged),
            "bank_limit": int(bank_limit),
            "generated_seen_path": str(generated_seen_path),
        },
    }

    if theta_true is not None:
        state["theta_true"] = float(theta_true)

    return state


def run_full_graph(
    init_state: CATState,
    *,
    debug: bool,
    recursion_limit: int,
    print_mermaid: bool,
) -> CATState:
    app = build_graph()

    if print_mermaid:
        print(app.get_graph().draw_mermaid())

    final_state = cast(
        CATState,
        app.invoke(init_state, config={"recursion_limit": recursion_limit}),
    )

    if debug:
        print("\n=== FINAL STATE ===")
        print(json.dumps(final_state, indent=2, ensure_ascii=False))

        print("\n=== SUMMARY ===")
        print(f"done: {final_state.get('done')}")
        print(f"reason: {final_state.get('reason')}")
        print(f"step: {final_state.get('step')}")
        print(f"theta_hat: {float(final_state.get('theta_hat', 0.0)):.4f}")
        print(f"se: {float(final_state.get('se', 999.0)):.4f}")
        print(f"n_responses: {len(final_state.get('responses', []) or [])}")

    return final_state


def _maybe_reset_bank(dimension: str) -> None:
    try:
        from mental_health_gen.calibration.itemprovider import (
            cat_reset_bank,
        )  # type: ignore

        cat_reset_bank(dimension=dimension)
        print(f"[bank] reset_bank OK (dimension={dimension})", flush=True)
    except Exception as e:
        print(f"[bank] reset_bank skipped: {repr(e)}", flush=True)


def _maybe_reset_generated_seen(path_str: str) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("", encoding="utf-8")
    print(f"[gen] reset generated_seen: {p}", flush=True)


def main():
    t0 = time.time()

    parser = argparse.ArgumentParser()

    # core run
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theta_true", type=float, default=None)
    parser.add_argument("--se_threshold", type=float, default=0.45)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--recursion_limit", type=int, default=2000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--print_mermaid", action="store_true")

    # scale/strategy
    parser.add_argument(
        "--scale",
        type=str,
        default="depression",
        choices=["depression", "anxiety", "autism"],
    )
    parser.add_argument("--strategy", type=str, default="MFI")
    parser.add_argument("--strategy_kwargs_json", type=str, default="{}")

    # CAT target knobs
    parser.add_argument("--b_width", type=float, default=0.4)
    parser.add_argument("--b_center", type=float, default=0.0)
    parser.add_argument("--b_floor", type=float, default=-2.0)
    parser.add_argument("--a_min", type=float, default=1.0)
    parser.add_argument("--a_max", type=float, default=5.0)

    # generation knobs
    parser.add_argument("--use_semantic_filter", action="store_true")  # default False
    parser.add_argument("--quality_threshold", type=float, default=0.45)
    parser.add_argument("--min_kept", type=int, default=1)
    parser.add_argument("--gen_verbose", action="store_true")
    parser.add_argument(
        "--calibrated_bank_path",
        type=str,
        default=None,
        help=(
            "Either a calibrated .jsonl file or a directory containing "
            "{scale}_*_calibrated.jsonl. If omitted, uses "
            "mental_health_gen/data/item_bank/{scale}_irt_item_bank.jsonl"
        ),
    )
    parser.add_argument("--gen_output_irt", action="store_true")  # default False

    parser.add_argument(
        "--generated_seen_path",
        type=str,
        default="generated_seen.txt",
        help="Path to generated_seen.txt used by generation dedup. Default: generated_seen.txt",
    )
    parser.add_argument(
        "--reset_generated_seen",
        action="store_true",
        help="If set, truncates generated_seen_path at the start of the run.",
    )

    # calibration knobs
    parser.add_argument("--n_patients", type=int, default=120)
    parser.add_argument("--require_converged", action="store_true")

    # evaluation/bank knobs
    parser.add_argument("--bank_limit", type=int, default=300)
    parser.add_argument("--reset_bank", action="store_true")

    args = parser.parse_args()

    if args.reset_generated_seen:
        _maybe_reset_generated_seen(args.generated_seen_path)

    # strategy kwargs parse
    try:
        strategy_kwargs = json.loads(args.strategy_kwargs_json or "{}")
        if not isinstance(strategy_kwargs, dict):
            raise ValueError
    except Exception as e:
        raise ValueError(
            "--strategy_kwargs_json must be a JSON object like '{\"top_k\":3}'"
        ) from e

    scale = str(args.scale)
    resolved_bank_file = _resolve_calibrated_bank_path(scale, args.calibrated_bank_path)

    personas = {
        "depression": "mental_health_gen/data/patient_profiles/depression_profiles.jsonl",
        "anxiety": "mental_health_gen/data/patient_profiles/anxiety_profiles.jsonl",
        "autism": "mental_health_gen/data/patient_profiles/autism_profiles.jsonl",
    }

    print("[run] scale:", scale, flush=True)
    print("[run] calibrated_bank_path input:", args.calibrated_bank_path, flush=True)
    print("[run] calibrated_bank_file resolved:", resolved_bank_file, flush=True)

    if args.reset_bank:
        _maybe_reset_bank(dimension=scale)

    init_state = make_initial_state(
        seed=int(args.seed),
        theta_true=args.theta_true,
        se_threshold=float(args.se_threshold),
        max_steps=int(args.max_steps),
        strategy=str(args.strategy),
        strategy_kwargs=strategy_kwargs,
        scale=scale,
        response_type="binary",
        theta_hat=0.0,
        se=999.0,
        step=0,
        b_center=float(args.b_center),
        b_width=float(args.b_width),
        b_floor=float(args.b_floor),
        a_min=float(args.a_min),
        a_max=float(args.a_max),
        gen_output_irt=bool(args.gen_output_irt),
        use_semantic_filter=bool(args.use_semantic_filter),
        quality_threshold=float(args.quality_threshold),
        min_kept=int(args.min_kept),
        gen_verbose=bool(args.gen_verbose),
        calibrated_bank_path=resolved_bank_file,  # always a FILE
        generated_seen_path=str(args.generated_seen_path),
        n_patients=int(args.n_patients),
        require_converged=bool(args.require_converged),
        bank_limit=int(args.bank_limit),
        personas=personas,
    )

    _ = run_full_graph(
        init_state,
        debug=bool(args.debug),
        recursion_limit=int(args.recursion_limit),
        print_mermaid=bool(args.print_mermaid),
    )

    total_min = (time.time() - t0) / 60.0
    print(f"[run] total_runtime_min: {total_min:.2f}", flush=True)


if __name__ == "__main__":
    main()
