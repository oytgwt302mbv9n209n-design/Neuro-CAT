# V2 Real-Time CAT Pipeline (LangGraph)

This folder contains the **V2 orchestration layer** (LangGraph) that connects:

1. **Generation** (CAT request → candidate items)
2. **Realtime Calibration** (generated items + patient profiles → calibrated 2PL params)
3. **Evaluation (CAT)** (adaptive selection → response → theta_hat/SE update)
4. **Stopping** (SE threshold or max steps)

Core idea: **per step**, we generate items conditioned on the current estimate `theta_hat`, calibrate them, then perform a CAT step to update `theta_hat`/`SE`, and repeat until stopping.

---

## Data flow per step

(TargetSpec + theta_hat) → Generation → ItemDraft[] → Calibration → CalibratedItem[] → Evaluation(CAT) → ResponseRecord + updated theta_hat/SE + next TargetSpec → Stopping

Loop until stopping condition is met.

---

## Current runnable status

✅ End-to-end loop runs (v2 realtime CAT):

- Generation → Realtime calibration → CAT selection (**MFI / RANDOMESQUE / ASTRAT_MFI**) → Stop
- **Binary 2PL CAT** (current implementation)

What’s new in the latest wiring:

- `--calibrated_bank_path` can be a **file** or a **directory** (e.g., `data/calibrated/v3`). If it’s a directory, `run.py` resolves the best matching `{scale}_*_calibrated.jsonl` file.
- Extra run-time logging was added (resolved calibrated bank file, per-run total runtime; batch eval prints rolling summaries).

⚠️ Notes

- Calibration uses persona profiles (JSONL) under `mental_health_gen/data/patient_profiles/`.
- Realtime calibration registers items into an in-memory bank for the run (no persistence yet).

---

## State schema (CATState)

The orchestrator maintains a shared state:

- **Running stats**: `theta_hat`, `se`, `step`, `done`, `reason`
- **Config**: `seed`, `se_threshold`, `max_steps`, `strategy`, `strategy_kwargs`
- **Buffers**: `target`, `generated_items`, `calibrated_items`, `responses`

---

## Schemas

### 1) TargetSpec (Evaluation → Generation)

```json
{
  "scale": "depression",
  "response_type": "binary",
  "b_center": 0.0,
  "b_width": 0.4,
  "b_floor": -2.0,
  "a_min": 1.0,
  "a_max": 5.0,
  "use_semantic_filter": false,
  "quality_threshold": 0.45,
  "min_kept": 1,
  "gen_verbose": false,
  "calibrated_bank_path": "data/calibrated/v3"
}
```

**Meaning**

- `scale`: disorder dimension (`depression`, `anxiety`, `autism`)
- `b_center`: difficulty center (in v2 this is effectively driven by current `theta_hat`)
- `b_width`: sampling range half-width around `b_center`
- `b_floor`: minimum allowed difficulty (clamps the requested b-range)
- `a_min` / `a_max`: requested discrimination range
- `use_semantic_filter`: enable/disable semantic sieve
- `quality_threshold`: semantic sieve cutoff
- `min_kept`: minimum kept items after filtering (or generation step may fall back)
- `calibrated_bank_path`: reference calibrated bank for the planner (file or directory)

---

### 2) ItemDraft (Generation output)

```json
{
  "item_id": "gen_0001",
  "text": "I felt down most of the day.",
  "dimension": "depression",
  "reverse": false,
  "source": { "scale": "depression-generated" },
  "irt": { "a": 1.2, "b": 0.3 }
}
```

Required:

- `item_id` (or `id`)
- `text`
- `dimension` (or `scale`)

---

### 3) CalibratedItem (Calibration output)

```json
{
  "id": "gen_0001",
  "text": "...",
  "scale": "depression",
  "reverse": false,
  "response_type": "binary",
  "irt": { "model": "2PL", "a": 1.23, "b": 0.45 },
  "quality": { "irt_converged": true, "n_patients": 150 }
}
```

Normalization applied for CAT:

- `item["a"] = irt["a"]`
- `item["b"] = irt["b"]`

---

### 4) ResponseRecord (Evaluation history)

```json
{
  "item_id": "gen_0001",
  "response": 1,
  "response_type": "binary",
  "a": 1.23,
  "b": 0.45,
  "reverse": false
}
```

Stored per step to allow deterministic theta updates.

---

## Selection strategies

Configured via CLI flags `--strategy` and `--strategy_kwargs_json`.

### MFI

- Maximum Fisher Information at current `theta_hat`
- kwargs: `{}`

### RANDOMESQUE

- Randomly select from top-k most informative items
- kwargs example:

```json
{ "top_k": 3 }
```

### ASTRAT_MFI

- a-stratified MFI
- Sort by discrimination `a`, split into strata, choose stratum by progress, apply MFI inside
- kwargs example:

```json
{ "n_strata": 4 }
```

---

## Stopping rules

The pipeline stops when:

- `se <= se_threshold`, or
- `step >= max_steps`

In v2, **max_steps = max administered items**.

---

## Batch evaluation (offline simulation)

`batch_eval.py` runs the full V2 loop **for many simulated subjects** and writes one JSON record per subject to a JSONL file. It also prints a rolling summary during the run (elapsed time, ETA, done-rate, avg step, and SE stats).

### Inputs

- `--n_subjects`: number of subjects to run
- `--theta_pool_path` (recommended): load a pre-generated theta pool (e.g., `.npy`) and sample without replacement
- `--scale`: `depression` or `anxiety`
- `--strategy` / `--strategy_kwargs_json`: selection rule (MFI / RANDOMESQUE / ASTRAT_MFI)
- `--max_steps`: max administered items (20 for depression / 50 for anxiety)
- `--se_threshold`: stopping threshold
- `--out`: JSONL output path

### Example (single batch run)

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.batch_eval \
  --scale depression \
  --n_subjects 50 \
  --seed 42 \
  --theta_pool_path data/theta_pools/theta_pool_500_seed42.npy \
  --se_threshold 0.45 \
  --max_steps 20 \
  --strategy MFI \
  --strategy_kwargs_json "{}" \
  --n_patients 120 \
  --bank_limit 300 \
  --calibrated_bank_path data/calibrated/v3 \
  --tag dep_mfi_v3 \
  --out mental_health_gen/outputs/v2_batch_dep_mfi_v3.jsonl \
  --log_every 10 \
  --flush_every 1
```

### Example (run all 6 configs)

Recommended setup for a 2×3 grid:

- scales: `depression`, `anxiety`
- strategies: `MFI`, `RANDOMESQUE(top_k=3)`, `ASTRAT_MFI(n_strata=4)`

Run each config as a separate command, producing 6 JSONL files (one per config).

### Output schema (one JSON object per subject)

Each line in the JSONL contains at least:

- `theta_true`, `theta_hat`, `se`
- `step`, `n_responses`, `done`, `reason`
- `scale`, `strategy`, `strategy_kwargs`, `seed_base`

Tip: you can aggregate results with a small script to compute MAE/RMSE and mean steps.

---

## How to run

### Depression (max 20 items)

MFI:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale depression \
  --max_steps 20 \
  --strategy MFI \
  --strategy_kwargs_json "{}"
```

RANDOMESQUE:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale depression \
  --max_steps 20 \
  --strategy RANDOMESQUE \
  --strategy_kwargs_json '{"top_k":3}'
```

ASTRAT_MFI:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale depression \
  --max_steps 20 \
  --strategy ASTRAT_MFI \
  --strategy_kwargs_json '{"n_strata":4}'
```

---

### Anxiety (max 50 items)

MFI:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale anxiety \
  --max_steps 50 \
  --strategy MFI \
  --strategy_kwargs_json "{}"
```

RANDOMESQUE:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale anxiety \
  --max_steps 50 \
  --strategy RANDOMESQUE \
  --strategy_kwargs_json '{"top_k":3}'
```

ASTRAT_MFI:

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale anxiety \
  --max_steps 50 \
  --strategy ASTRAT_MFI \
  --strategy_kwargs_json '{"n_strata":4}'
```

---

## Optional: override generation reference bank

```bash
python -m mental_health_gen.pipelines.v2_realtime_cat.run \
  --scale depression \
  --max_steps 20 \
  --strategy MFI \
  --strategy_kwargs_json "{}" \
  --calibrated_bank_path data/calibrated/v3
```

---

## Paper-style experiment checklist

This repository currently supports **relative comparisons** across selection strategies and scales. For paper-quality results, standardize the following:

### 1) Fixed experimental grid

- Scales: `depression` (max_steps=20), `anxiety` (max_steps=50)
- Strategies: `MFI`, `RANDOMESQUE(top_k=3)`, `ASTRAT_MFI(n_strata=4)`
- `se_threshold`: one fixed value (e.g., 0.45) across all runs
- Theta sampling: use a fixed pool file (e.g., `theta_pool_500_seed42.npy`) and document it

### 2) Recommended sizes (guideline)

- Subjects per config: start with `n_subjects ≥ 200` (increase if variance is high)
- Calibration personas: increase as compute allows; report the persona count used

> Note: V2 calibration uses LLM personas (simulation). Treat results as _simulation-based_ unless validated with real responses.

### 3) Metrics to report

Per config (scale × strategy):

- Estimation error: `MAE(|theta_hat - theta_true|)` and/or `RMSE`
- Efficiency: mean/median `n_responses` until stop
- Stopping composition: fraction stopped by `se_threshold` vs `max_steps`
- Optional: correlation between `theta_true` and `theta_hat`

### 4) Reproducibility requirements

Always log:

- code commit hash
- model checkpoint identifiers (generation + calibration)
- exact CLI arguments
- theta pool file path and seed
- persona profile file paths and persona count

### 5) Suggested artifacts

- `mental_health_gen/outputs/*.jsonl` (raw)
- aggregated CSV/JSON summary per config
- plots: error vs theta, steps distribution, se trajectory (optional)

---

## Notes for contributors

- Generation reads `state["target"]["calibrated_bank_path"]` for planning
- Calibration loads patient profiles by scale and fits 2PL `(a,b)`
- Evaluation supports **MFI / RANDOMESQUE / ASTRAT_MFI** via CLI flags

---

## Common pitfalls

- `run_full_graph()` must call `app.invoke(init_state)` **exactly once**
- `calibrated_bank_path` may be a file **or** a directory.
- If you pass a directory (e.g., `data/calibrated/v3`), `run.py` resolves a `{scale}_*_calibrated.jsonl` file and prints the resolved file in logs.
