# CAT Experiments for Mental Health Item Banks

This directory contains the simulation pipeline for evaluating **Computerized Adaptive Testing (CAT)** on mental health questionnaires (e.g., depression/anxiety scales).

We compare:

- **Baseline 1**: original survey as a fixed-length test (no adaptivity)
- **Adaptive CAT on original item bank** (e.g., MAS / CES-D)
- **Adaptive CAT on extended/generated item banks**
- Multiple **item selection strategies** (MFI, Randomesque, a-stratified MFI)

The code is organized so that:

- All IRT + simulation utilities live in one place
- The CAT engine is generic and strategy-pluggable
- Experiments are defined and run from a single script (`run_experiment.py`)

---

## File structure

Inside `mental_health_gen/evaluation/CAT/`:

```text
CAT/
├─ utils_simulation.py   # IRT, θ sampling, response simulation, SE, item bank loading
├─ cat_core.py           # CAT engine + item selection strategies
├─ baselines.py          # Baseline 1: fixed full survey (no CAT)
└─ run_experiment.py     # Experiment definitions + loop + summary + plotting
```

⸻

JSON item bank format

utils_simulation.load_item_bank() supports multiple JSON formats and normalizes them into a list of items where each item has at least:
• item["a"]: discrimination (float)
• item["b"]: difficulty / location (float)
• item.get("reverse", False): whether the item is reverse-scored (bool)

Supported formats:

1. New calibrated format (recommended)

```
{
  "scale_name": "Depression-Generated-GRM",
  "items": [
    {
      "id": "item_001",
      "text": "I felt sad.",
      "reverse": false,
      "irt": {
        "model": "GRM",
        "a": 3.8141,
        "b_thresholds": [-1.0, 0.0, 1.0],
        "b_mean": -0.4307
      }
    }
  ]
}
```

• If irt.model == "GRM":
• a is taken from irt["a"]
• b is taken from irt["b_mean"] if present, otherwise the mean of b_thresholds
• We then treat (a, b) as if it were a 2PL item for CAT and θ estimation.

2. 2PL format

{
"scale_name": "Anxiety-Generated-2PL",
"items": [
{
"id": "item_001",
"text": "I felt nervous.",
"reverse": true,
"irt": {
"model": "2PL",
"a": 1.3,
"b": 0.4
}
}
]
}

    •	If irt.model == "2PL":
    •	a = irt["a"]
    •	b = irt["b"]

3. Legacy flat a/b format

[
{ "a": 1.2, "b": -0.3, "reverse": true, "text": "I felt lonely." },
{ "a": 0.9, "b": 0.5, "reverse": false, "text": "I felt hopeful." }
]

    •	If a and b are at top-level:
    •	a = float(it["a"])
    •	b = float(it["b"])

Any item without irt and without a/b gets placeholder a and b from a normal distribution (for debugging).

⸻

Modules

1. utils_simulation.py

Provides shared utilities for IRT and simulation:
• 2PL helpers
• p_2pl(theta, a, b) – probability of endorsement
• fisher_info_2pl(theta, a, b) – item Fisher information
• mle_theta_2pl(responses, theta0, lr, iters) – simple MLE for θ using dichotomized responses
• Item bank loader
• load_item_bank(json_path)
Loads and normalizes different JSON formats into a list of items with a, b, and reverse.
• θ sampling
• sample_theta(n)
Samples true latent traits from N(0, 1).
• Response simulation
• simulate_response(theta_true, item)
Uses 2PL to compute a probability, then maps it to a 4-point Likert response (0–3) using cutoffs at 0.25, 0.5, 0.75.
• Scoring and SE
• compute_total_score(responses, items)
Applies reverse scoring (3 - value if reverse=True) and sums across items.
• compute_se(theta_hat, items_used)
SE of θ-hat: SE = 1 / sqrt(sum_i I_i(theta_hat)).
• estimate_theta_from_responses(responses, items_used, theta0)
Wraps mle_theta_2pl, mapping 4-point responses to binary (≥2 → 1, <2 → 0).

⸻

2. cat_core.py

Contains the CAT engine and item selection strategies.

Selection strategies
• select_item_mfi(theta_hat, remaining_items)
• MFI (Maximum Fisher Information): selects the item with the highest Fisher information at the current θ-hat.
• select_item_randomesque(theta_hat, remaining_items, top_k=3, rng=None)
• Randomesque:
• Compute Fisher info for all remaining items
• Take the top k most informative items
• Randomly sample one of them
• \_assign_strata_by_a(items, n_strata)
• Internal helper: assigns each item to a stratum 0..n_strata-1 based on its a value (low a → low stratum, high a → high stratum).
• select_item_astrat_mfi(theta_hat, remaining_items, step, max_items, n_strata=4)
• Basic a-stratified MFI:
• The test is divided into stages determined by step and max_items
• For each stage, only items in the corresponding stratum are considered
• Within that stratum, MFI is applied
• Falls back to global MFI if no items remain in the current stratum
• select_next_item(theta_hat, remaining_items, step, strategy="MFI", rng=None, strategy_kwargs=None, max_items=20)
• Unified dispatcher:
• "MFI"
• "RANDOMESQUE"
• "ASTRAT_MFI"

Generic CAT runner
• run_cat(theta_true, items, se_threshold=0.45, max_items=20, strategy="MFI", strategy_kwargs=None, rng=None)

Implements the complete CAT loop: 1. Initialize theta_hat = 0.0 2. Repeatedly:
• Select next item via select_next_item(...)
• Simulate response given theta_true
• Update theta_hat using estimate_theta_from_responses(...)
• Compute SE using compute_se(...)
• Stop if SE <= se_threshold or step >= max_items 3. Returns:

{
"theta_true": theta_true,
"theta_hat": float(theta_hat),
"n_items": len(used_items),
"final_se": se_path[-1] or inf,
"theta_path": [θ̂ after each item],
"se_path": [SE after each item],
"avg_info": average Fisher information at final θ̂
}

⸻

3. baselines.py

Implements non-adaptive baselines.
• run_baseline1(theta_true, items)

Baseline 1: original full survey, no adaptivity.
• Administer all items in the bank
• Simulate Likert responses from theta_true
• Estimate θ using all responses
• Compute SE at θ-hat and total score

Returns:

{
"theta_true": theta_true,
"theta_hat": theta_hat,
"n_items": len(items),
"final_se": se,
"responses": responses,
"total_score": total_score,
}

This is used as the “fixed test” reference condition.

⸻

4. run_experiment.py

Orchestrates all experiments:
• Loads item banks
• Samples true θ
• Defines experimental conditions
• Runs each condition for each virtual subject
• Aggregates metrics and produces plots

Main entry point

if **name** == "**main**":
evaluate_all()

evaluate_all(...)
Signature:

def evaluate_all(
n_subjects: int = 500,
base_bank_path: str = "mental_health_gen/data/MAS/Baseline2_before_cali.json",
extended_bank_path: str = "mental_health_gen/data/MAS/Generated_depression2_before_cali.json",
se_threshold: float = 0.45,
max_items: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

Experiment configurations (can be edited in the code):

experiments = [
{
"name": "Baseline1_fixed",
"type": "fixed", # uses run_baseline1
"bank": "base",
},
{
"name": "Base_MFI",
"type": "adaptive", # uses run_cat
"bank": "base",
"strategy": "MFI",
"strategy_kwargs": {},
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

For each subject × experiment:
• type == "fixed" → run_baseline1
• type == "adaptive" → run_cat(...)

All results are stored in a long-form DataFrame df_results with columns:
• experiment
• type ("fixed" or "adaptive")
• bank ("base" or "ext")
• strategy (e.g., "MFI", "RANDOMESQUE", "ASTRAT_MFI", "FIXED")
• theta_true
• theta_hat
• n_items
• final_se
• avg_info (NaN for fixed tests)

Summary metrics
compute_summary_metrics(df_results, baseline_name="Baseline1_fixed") computes per-experiment:
• Avg_Items
• RMSE
• Corr (correlation between theta_true and theta_hat)
• Avg_Fisher_Info
• Delta_RMSE_vs_Baseline1 (if baseline is present)

Summary is saved to:

code/experiments/CESD/plots/summary_metrics.csv

Plots
make*plots(...) generates: 1. theta_true_vs_hat.png – scatter plot of true vs estimated θ (per experiment) 2. hist_n_items.png – histogram of number of items administered 3. theta_trajectory_example.png – θ trajectory for a single example subject (one adaptive condition) 4. se_trajectory_example.png – SE trajectory for the same subject 5. final_se_boxplot.png – boxplot of final SE across experiments 6. heatmap_theta*<exp*name>.png – θ trajectory heatmap for each adaptive experiment 7. heatmap_se*<exp_name>.png – SE trajectory heatmap for each adaptive experiment

All plots are written to:

code/experiments/CESD/plots/

⸻

How to run

0. Dependencies

You need:
• Python 3.x
• numpy
• pandas
• matplotlib

Install via:

pip install numpy pandas matplotlib

1. From repo root

Assuming repo root is something like:

/.../Mental-Health/

Run:

cd /path/to/Mental-Health
python mental_health_gen/evaluation/CAT/run_experiment.py

This will:
• Load the default base and extended item banks
• Simulate n_subjects virtual participants
• Print a summary table to stdout
• Save summary_metrics.csv and plots under code/experiments/CESD/plots/

2. Run with different banks / settings

In Python (e.g., a notebook or REPL):

from mental_health_gen.evaluation.CAT.run_experiment import evaluate_all

df_results, summary = evaluate_all(
n_subjects=1000,
base_bank_path="mental_health_gen/data/MAS/calibrated_original_bank.json",
extended_bank_path="mental_health_gen/data/MAS/calibrated_generated_bank.json",
se_threshold=0.40,
max_items=40,
)

Or modify the if **name** == "**main**": section at the bottom of run_experiment.py to pass custom arguments.

⸻

Extending the framework

To add a new selection strategy: 1. Implement it in cat_core.py:
• Add a new helper (e.g., select_item_pwfi(...))
• Extend select_next_item(...) to handle a new strategy name (e.g., "PWFI") 2. Add an experiment config in run_experiment.py:

experiments.append(
{
"name": "Ext_PWFI",
"type": "adaptive",
"bank": "ext",
"strategy": "PWFI",
"strategy_kwargs": {...},
}
)

Then re-run run_experiment.py to compare performance with existing strategies.

# CAT Experiments for Mental Health Item Banks

This directory contains the simulation pipeline for evaluating **Computerized Adaptive Testing (CAT)** on mental health questionnaires (e.g., depression/anxiety scales).

We compare:

- **Baseline 1**: original survey as a fixed-length test (no adaptivity)
- **Adaptive CAT on the original item bank** (e.g., MAS / CES-D)
- **Adaptive CAT on extended / generated item banks**
- Multiple **item selection strategies** (MFI, Randomesque, a-stratified MFI)

The code is organized so that:

- All IRT + simulation utilities live in one place
- The CAT engine is generic and strategy-pluggable
- Experiments are defined and run from a single script (`run_experiment.py`)

---

## File structure

Inside `mental_health_gen/evaluation/CAT/`:

```text
CAT/
├─ utils_simulation.py   # IRT, θ sampling, response simulation, SE, item bank loading
├─ cat_core.py           # CAT engine + item selection strategies
├─ baselines.py          # Baseline 1: fixed full survey (no CAT)
└─ run_experiment.py     # Experiment definitions + loop + summary + plotting
```

---

## JSON item bank format

`utils_simulation.load_item_bank()` supports multiple JSON formats and normalizes them into a list of items where each item has at least:

- `item["a"]`: discrimination (float)
- `item["b"]`: difficulty / location (float)
- `item.get("reverse", False)`: whether the item is reverse-scored (bool)

Supported formats:

### 1. New calibrated format (recommended)

```json
{
  "scale_name": "Depression-Generated-GRM",
  "items": [
    {
      "id": "item_001",
      "text": "I felt sad.",
      "reverse": false,
      "irt": {
        "model": "GRM",
        "a": 3.8141,
        "b_thresholds": [-1.0, 0.0, 1.0],
        "b_mean": -0.4307
      }
    }
  ]
}
```

If `irt.model == "GRM"`:

- `a` is taken from `irt["a"]`
- `b` is taken from `irt["b_mean"]` if present, otherwise the mean of `b_thresholds`

We then treat `(a, b)` as if it were a 2PL item for CAT and θ estimation.

### 2. 2PL format

```json
{
  "scale_name": "Anxiety-Generated-2PL",
  "items": [
    {
      "id": "item_001",
      "text": "I felt nervous.",
      "reverse": true,
      "irt": {
        "model": "2PL",
        "a": 1.3,
        "b": 0.4
      }
    }
  ]
}
```

If `irt.model == "2PL"`:

- `a = irt["a"]`
- `b = irt["b"]`

### 3. Legacy flat a/b format

```json
[
  { "a": 1.2, "b": -0.3, "reverse": true, "text": "I felt lonely." },
  { "a": 0.9, "b": 0.5, "reverse": false, "text": "I felt hopeful." }
]
```

If `a` and `b` are at top-level:

- `a = float(it["a"])`
- `b = float(it["b"])`

Any item without `irt` and without `a`/`b` gets placeholder `a` and `b` from a normal distribution (for debugging).

---

## Modules

### 1. `utils_simulation.py`

Shared utilities for IRT and simulation:

- **2PL helpers**

  - `p_2pl(theta, a, b)` – probability of endorsement
  - `fisher_info_2pl(theta, a, b)` – item Fisher information
  - `mle_theta_2pl(responses, theta0, lr, iters)` – simple MLE for θ using dichotomized responses

- **Item bank loader**

  - `load_item_bank(json_path)`  
    Loads and normalizes different JSON formats into a list of items with `a`, `b`, and `reverse`.

- **θ sampling**

  - `sample_theta(n)`  
    Samples true latent traits from `N(0, 1)`.

- **Response simulation**

  - `simulate_response(theta_true, item)`  
    Uses 2PL to compute a probability, then maps it to a 4-point Likert response (0–3) using cutoffs at 0.25, 0.5, 0.75.

- **Scoring and SE**
  - `compute_total_score(responses, items)`  
    Applies reverse scoring (`3 - value` if `reverse=True`) and sums across items.
  - `compute_se(theta_hat, items_used)`  
    SE of θ-hat: `SE = 1 / sqrt(sum_i I_i(theta_hat))`.
  - `estimate_theta_from_responses(responses, items_used, theta0)`  
    Wraps `mle_theta_2pl`, mapping 4-point responses to binary (≥2 → 1, <2 → 0).

---

### 2. `cat_core.py`

CAT engine and item selection strategies.

**Selection strategies**

- `select_item_mfi(theta_hat, remaining_items)`  
  MFI (Maximum Fisher Information): selects the item with the highest Fisher information at the current θ-hat.

- `select_item_randomesque(theta_hat, remaining_items, top_k=3, rng=None)`  
  Randomesque strategy:

  - Compute Fisher info for all remaining items
  - Take the top `k` most informative items
  - Randomly sample one of them

- `_assign_strata_by_a(items, n_strata)`  
  Internal helper: assigns each item to a stratum `0..n_strata-1` based on its `a` value (low `a` → low stratum, high `a` → high stratum).

- `select_item_astrat_mfi(theta_hat, remaining_items, step, max_items, n_strata=4)`  
  Basic a-stratified MFI:

  - The test is divided into stages determined by `step` and `max_items`
  - For each stage, only items in the corresponding stratum are considered
  - Within that stratum, MFI is applied
  - Falls back to global MFI if no items remain in the current stratum

- `select_next_item(theta_hat, remaining_items, step, strategy="MFI", rng=None, strategy_kwargs=None, max_items=20)`  
  Unified dispatcher for:
  - `"MFI"`
  - `"RANDOMESQUE"`
  - `"ASTRAT_MFI"`

**Generic CAT runner**

- `run_cat(theta_true, items, se_threshold=0.45, max_items=20, strategy="MFI", strategy_kwargs=None, rng=None)`

Complete CAT loop:

1. Initialize `theta_hat = 0.0`
2. Repeatedly:
   - Select next item via `select_next_item(...)`
   - Simulate response given `theta_true`
   - Update `theta_hat` using `estimate_theta_from_responses(...)`
   - Compute SE using `compute_se(...)`
   - Stop if `SE <= se_threshold` or `step >= max_items`
3. Returns:

```python
{
  "theta_true": theta_true,
  "theta_hat": float(theta_hat),
  "n_items": len(used_items),
  "final_se": se_path[-1] if se_path else float("inf"),
  "theta_path": theta_path,
  "se_path": se_path,
  "avg_info": float(avg_info),
}
```

---

### 3. `baselines.py`

Non-adaptive baselines.

- `run_baseline1(theta_true, items)`

Baseline 1: original full survey, no adaptivity.

- Administer all items in the bank
- Simulate Likert responses from `theta_true`
- Estimate θ using all responses
- Compute SE at θ-hat and total score

Returns:

```python
{
  "theta_true": theta_true,
  "theta_hat": theta_hat,
  "n_items": len(items),
  "final_se": se,
  "responses": responses,
  "total_score": total_score,
}
```

Used as the “fixed test” reference condition.

---

### 4. `run_experiment.py`

Orchestrates all experiments:

- Loads item banks
- Samples true θ values
- Defines experimental conditions
- Runs each condition for each virtual subject
- Aggregates metrics and produces plots

**Main entry point**

```python
if __name__ == "__main__":
    evaluate_all()
```

**`evaluate_all(...)` signature**

```python
def evaluate_all(
    n_subjects: int = 500,
    base_bank_path: str = "mental_health_gen/data/MAS/Baseline2_before_cali.json",
    extended_bank_path: str = "mental_health_gen/data/MAS/Generated_depression2_before_cali.json",
    se_threshold: float = 0.45,
    max_items: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
```

**Experiment configurations (editable in code)**

```python
experiments = [
    {
        "name": "Baseline1_fixed",
        "type": "fixed",       # uses run_baseline1
        "bank": "base",
    },
    {
        "name": "Base_MFI",
        "type": "adaptive",    # uses run_cat
        "bank": "base",
        "strategy": "MFI",
        "strategy_kwargs": {},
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
```

For each subject × experiment:

- `type == "fixed"` → `run_baseline1`
- `type == "adaptive"` → `run_cat(...)`

All results are stored in a long-form DataFrame `df_results` with columns:

- `experiment`
- `type` (`"fixed"` or `"adaptive"`)
- `bank` (`"base"` or `"ext"`)
- `strategy` (e.g., `"MFI"`, `"RANDOMESQUE"`, `"ASTRAT_MFI"`, `"FIXED"`)
- `theta_true`
- `theta_hat`
- `n_items`
- `final_se`
- `avg_info` (NaN for fixed tests)

**Summary metrics**

`compute_summary_metrics(df_results, baseline_name="Baseline1_fixed")` computes per-experiment:

- `Avg_Items`
- `RMSE`
- `Corr` (correlation between `theta_true` and `theta_hat`)
- `Avg_Fisher_Info`
- `Delta_RMSE_vs_Baseline1` (if baseline is present)

The summary is saved as `summary_metrics.csv` in the output directory (see below).

**Plots**

`make_plots(...)` generates:

1. `theta_true_vs_hat.png` – scatter plot of true vs estimated θ (per experiment)
2. `hist_n_items.png` – histogram of number of items administered
3. `theta_trajectory_example.png` – θ trajectory for a single example subject (one adaptive condition)
4. `se_trajectory_example.png` – SE trajectory for the same subject
5. `final_se_boxplot.png` – boxplot of final SE across experiments
6. `heatmap_theta_<exp_name>.png` – θ trajectory heatmap for each adaptive experiment
7. `heatmap_se_<exp_name>.png` – SE trajectory heatmap for each adaptive experiment

All plots are written to the configured output directory.

---

## How to run

### 0. Dependencies

You need:

- Python 3.x
- `numpy`
- `pandas`
- `matplotlib`

Install via:

```bash
pip install numpy pandas matplotlib
```

### 1. From repo root

Assuming the repo root is:

```text
/.../Mental-Health/
```

Run:

```bash
cd /path/to/Mental-Health
python mental_health_gen/evaluation/CAT/run_experiment.py
```

This will:

- Load the default base and extended item banks
- Simulate `n_subjects` virtual participants
- Print a summary table to stdout
- Save `summary_metrics.csv` and plots under the configured output directory.

### 2. Run with different banks / settings

In Python (e.g., a notebook or REPL):

```python
from mental_health_gen.evaluation.CAT.run_experiment import evaluate_all

df_results, summary = evaluate_all(
    n_subjects=1000,
    base_bank_path="mental_health_gen/data/MAS/calibrated_original_bank.json",
    extended_bank_path="mental_health_gen/data/MAS/calibrated_generated_bank.json",
    se_threshold=0.40,
    max_items=40,
)
```

Or modify the `if __name__ == "__main__":` section at the bottom of `run_experiment.py` to pass custom arguments.

---

## Extending the framework

To add a new selection strategy:

1. Implement it in `cat_core.py`:

   - Add a new helper (e.g., `select_item_pwfi(...)`)
   - Extend `select_next_item(...)` to handle a new strategy name (e.g., `"PWFI"`)

2. Add an experiment config in `run_experiment.py`:

```python
experiments.append(
    {
        "name": "Ext_PWFI",
        "type": "adaptive",
        "bank": "ext",
        "strategy": "PWFI",
        "strategy_kwargs": {...},
    }
)
```

Then re-run `run_experiment.py` to compare performance with existing strategies.
