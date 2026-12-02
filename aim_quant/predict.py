"""Score the last 100 complete market sessions, including a new bar and optional news."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model

from .model import Forecaster
from .panel import TEXT_SPEC, Panel, align, embed, load_panels, read_bars, read_news, sessions
from .settings import HISTORY, HORIZONS, device_for
from .windows import window


def last_sessions(date):
    end = pd.Timestamp(date).normalize()
    if end.tz is not None:
        raise ValueError("Use an exchange session date, such as 2020-03-31")
    closes, _ = sessions(end - pd.Timedelta(days=200), end)
    completed = closes[closes <= pd.Timestamp.now(tz="UTC")]
    if completed.empty:
        raise ValueError("No completed market close near the requested date")
    return completed.index[-HISTORY:]


def load_forecaster(run, device):
    config = json.loads((run / "model.json").read_text())
    if (config["format"], config["history"], tuple(config["horizons"]), config["text_spec"]) != (1, HISTORY, HORIZONS, TEXT_SPEC):
        raise ValueError("Checkpoint and preprocessing specifications differ")
    model = Forecaster.from_config(config["encoder_config"], config["price_only"])
    load_model(model, str(run / "best.safetensors"))
    return model.eval().to(device), config


def get_context(args, device, price_only):
    ticker = args.ticker.upper()
    if args.prices:
        bars = read_bars(args.prices)
        bars = bars.loc[bars.ticker.eq(ticker)]
        if bars.empty:
            raise ValueError(f"No price bars for {ticker}")
        days = last_sessions(args.as_of or bars.date.max())
        news = read_news(None if price_only else args.news)
        frame = align(bars, news[news.ticker.eq(ticker)], start=days[0], end=days[-1])
        if frame.close.isna().any():
            raise ValueError("Supply valid OHLCV for every one of the last 100 completed sessions")
        bundled = args.run / "finbert"
        embeddings, _ = embed(frame.digest, device, args.batch_size, bundled if bundled.is_dir() else None)
        return Panel.from_frame(frame, embeddings), len(frame) - 1
    if args.news:
        raise ValueError("--news goes with --prices. Prepared panels already include their news.")
    panels, _ = load_panels(args.prepared or Path("data/prepared"))
    if ticker not in panels:
        raise ValueError(f"Ticker {ticker} is missing from the prepared panel")
    panel = panels[ticker]
    end = last_sessions(args.as_of or panel.dates[-1])[-1].to_numpy().astype("datetime64[D]")
    pos = int(panel.dates.searchsorted(end))
    if pos >= len(panel.dates) or panel.dates[pos] != end:
        raise ValueError(f"Prepared dataset has no bar for the requested forecast close {end}")
    return panel, pos


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--ticker", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepared", type=Path)
    group.add_argument("--prices", type=Path)
    parser.add_argument("--news", type=Path)
    parser.add_argument("--as-of", help="Exchange date at close; weekends resolve to the preceding session")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    device = device_for(a.device)
    model, config = load_forecaster(a.run, device)
    panel, i = get_context(a, device, config["price_only"])
    xx = window(panel, i)
    probs = model(*(x.unsqueeze(0).to(device) for x in xx)).float().sigmoid().cpu().numpy()[0]
    close = pd.Timestamp(panel.dates[i])
    future, _ = sessions(close + pd.Timedelta(days=1), close + pd.Timedelta(days=40))
    output = {"ticker": a.ticker.upper(), "as_of_close": str(panel.dates[i]), "history_start": str(panel.dates[i-HISTORY+1]),
              "news_days_in_window": int(np.count_nonzero(panel.counts[i-HISTORY+1:i+1])),
              "forecast": [{"trading_sessions": h, "target_session": str(future.index[h-1].date()),
                            "p_up": float(v), "direction": "up" if v >= 0.5 else "flat_or_down"}
                           for h, v in zip(HORIZONS, probs)]}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
