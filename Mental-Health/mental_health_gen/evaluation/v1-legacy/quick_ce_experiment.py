# quick_se_sweep.py
from run_experiment import evaluate_all

SE_LIST = [0.55, 0.50, 0.45, 0.40, 0.35]

for th in SE_LIST:
    print(f"\n=== SE threshold = {th} ===")
    _, summary = evaluate_all(
        n_subjects=500,
        base_bank_path="data/samples/CESD_with_a_b.json",
        extended_bank_path="data/refined_items/Generated_depression/Depression-Generated-GRM.json",
        # base_bank_path="data/MAS/Baseline2_before_cali.json",
        # extended_bank_path="data/MAS/Generated_depression2_before_cali.json",
        se_threshold=th,
        max_items=20,
    )
