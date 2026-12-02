"""GitHub Actions summary for the two completed runs."""
import json
from pathlib import Path

fusion, prices = [json.loads((Path("runs") / run / "test.json").read_text()) for run in ["fusion", "prices"]]
exp = json.loads(Path("runs/fusion/experiment.json").read_text())
print("## Held-out directional forecasts\n")
print(f"Each horizon has {exp['splits']['test']['origins']:,} ticker and date pairs. "
      f"Test origins span {exp['splits']['test']['first_origin']} to {exp['splits']['test']['last_origin']}.\n")
print("| Sessions | Model | Accuracy | Balanced accuracy | AUROC | Brier |")
print("|---:|---|---:|---:|---:|---:|")
for h in ["1", "5", "10"]:
    for label, values in [("Chronos + FinBERT", fusion["model"]), ("Price only", prices["model"]),
                          ("Training up rate", fusion["train_prior"])]:
        m = values[h]
        print(f"| {h} | {label} | {m['accuracy']:.1%} | {m['balanced_accuracy']:.1%} | "
              f"{m['auroc']:.3f} | {m['brier']:.4f} |")
