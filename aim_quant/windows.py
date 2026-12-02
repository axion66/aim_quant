"""Construct strict 100-session contexts and label-contained chronological splits."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .settings import HISTORY, HORIZONS


@dataclass(frozen=True)
class Origin:
    ticker: str
    i: int


def window(panel, i):
    if i < HISTORY - 1:
        raise ValueError(f"Need {HISTORY} consecutive trading sessions through the forecast close")
    sl = slice(i - HISTORY + 1, i + 1)
    bars = panel.bars[sl]
    if not np.isfinite(bars).all():
        raise ValueError("Missing or invalid OHLCV in the 100-session history")
    op, hi, lo, close, adjusted, vol = bars.T
    log_price = np.log(adjusted)
    returns = np.diff(log_price, prepend=log_price[0])
    log_volume = np.log1p(vol)
    price = np.stack((returns * 100, np.log(close / op) * 100, np.log(hi / lo) * 100,
                      (log_volume - log_volume.mean()) / max(log_volume.std(), 1e-5)), axis=1)
    counts = panel.counts[sl]
    timing = np.stack((np.log1p(counts), np.log1p(panel.ages[sl]) / 5), axis=1)
    return tuple(torch.from_numpy(np.asarray(x, dtype=np.float32)) for x in
                 (returns, price, panel.news[sl], timing))


def labels(panel, i):
    px = panel.bars[:, 4]
    r = px[i + np.array(HORIZONS)] / px[i] - 1
    return (r > 0).astype(np.float32), r


def split_origins(panels, train_end, val_end):
    train_end, val_end = np.datetime64(train_end, "D"), np.datetime64(val_end, "D")
    if train_end >= val_end:
        raise ValueError("train_end must precede val_end")
    splits = {s: [] for s in ("train", "val", "test")}
    discarded = {"boundary": 0, "bad_bars": 0}
    for ticker, panel in sorted(panels.items()):
        invalid = np.concatenate(([0], (~np.isfinite(panel.bars).all(axis=1)).cumsum()))
        for i in range(HISTORY - 1, len(panel.dates) - max(HORIZONS)):
            last = i + max(HORIZONS)
            if invalid[last + 1] != invalid[i - HISTORY + 1]:
                discarded["bad_bars"] += 1
                continue
            origin, maturity = panel.dates[i], panel.dates[last]
            if maturity <= train_end:
                split = "train"
            elif origin > train_end and maturity <= val_end:
                split = "val"
            elif origin > val_end:
                split = "test"
            else:
                discarded["boundary"] += 1
                continue
            splits[split].append(Origin(ticker, i))
    if any(not refs for refs in splits.values()):
        raise ValueError("An empty chronological split remains after requiring 100 inputs and 10 future sessions")
    for refs in splits.values():
        refs.sort(key=lambda ref: (panels[ref.ticker].dates[ref.i], ref.ticker))
    return splits, discarded


class Windows(Dataset):
    def __init__(self, panels, origins):
        self.panels, self.origins = panels, origins

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        ref = self.origins[index]
        panel = self.panels[ref.ticker]
        y, _ = labels(panel, ref.i)
        return (*window(panel, ref.i), torch.from_numpy(y))
