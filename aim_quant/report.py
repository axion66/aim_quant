"""Build an offline, interactive view of both finished training runs."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/report.html"))
    a = p.parse_args()
    runs = {}
    for folder in sorted(a.runs.iterdir()):
        if not folder.is_dir() or not (folder / "test.json").is_file():
            continue
        data = {n: json.loads((folder / (n + ".json")).read_text()) for n in ("experiment", "history", "test")}
        frame = pd.read_csv(folder / "test_predictions.csv")
        data["predictions"] = frame[["ticker", "origin", "horizon", "p_up", "actual_up"]].round(5).values.tolist()
        runs[folder.name] = data
    if not runs:
        p.error("No finished run directories with test.json")
    html = Path(__file__).with_name("report.html").read_text()
    payload = json.dumps(runs, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html.replace("__EXPERIMENT_DATA__", payload))
    print(a.out)


if __name__ == "__main__":
    main()
