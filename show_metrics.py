"""Print the key numbers from the newest training run.

Run from the elt-rl-env folder:
    uv run show_metrics.py
"""

import glob
import json

paths = sorted(glob.glob("runs/toy_elt/*/metrics.jsonl"))
if not paths:
    raise SystemExit("No runs found under runs/toy_elt/. Run 'uv run elt_rl.py train' first.")

path = paths[-1]  # folder names are timestamps, so the last one is the newest
print("Reading", path)

for line in open(path):
    metrics = json.loads(line)
    if "env/all/reward/total" not in metrics:
        continue  # the final line only holds cost totals
    print(
        "step", metrics["step"],
        "| avg reward", metrics["env/all/reward/total"],
        "| load_ok", metrics.get("env/all/load_ok"),
        "| transform_ok", metrics.get("env/all/transform_ok"),
        "| turns", metrics.get("env/all/turns_per_episode"),
        "| cost", metrics.get("cost/cumulative_usd"),
    )