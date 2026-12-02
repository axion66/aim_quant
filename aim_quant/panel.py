"""Build one row per official US equity session and compute frozen daily text embeddings."""
import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import torch
from tqdm import trange
from transformers import AutoModel, AutoTokenizer

from .settings import CAP, TEXT_ID, TEXT_REV, TOKENS, WIDTH, atomic_json, device_for, model_source

BAR = ["open", "high", "low", "close", "adj_close", "volume"]
TEXT_SPEC = {"id": TEXT_ID, "revision": TEXT_REV, "headlines_per_day": CAP, "tokens_per_day": TOKENS,
             "pooling": "CLS of newest-first headlines joined by SEP", "width": WIDTH}


def sessions(start, end):
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    cal = xcals.get_calendar("XNYS", start=start - pd.Timedelta(days=20), end=end + pd.Timedelta(days=10))
    return cal.schedule.loc[start:end, "close"], cal.schedule.loc[:start - pd.Timedelta(days=1), "close"].iloc[-1]


def timestamp_utc(col):
    s = col.astype(str).str.strip()
    if not s.str.contains(r"(?:Z|UTC|[+-]\d{2}:?\d{2})$", case=False).all():
        raise ValueError("News timestamps need an explicit UTC offset. Supply available_at for delayed feeds.")
    return pd.to_datetime(s, utc=True, format="mixed", errors="raise")


def news_days(news, closes, previous_close):
    out = pd.DataFrame({"digest": "", "count": 0, "age_hours": 0.0}, index=closes.index)
    if news.empty:
        return out
    df = news.loc[news.headline.notna(), :].copy()
    df["headline"] = df.headline.astype(str).str.split().str.join(" ")
    df["published"] = timestamp_utc(df.published_at)
    df["known"] = timestamp_utc(df.available_at) if "available_at" in df else df.published
    if (df.known < df.published).any():
        raise ValueError("available_at precedes published_at")
    df = df.loc[(df.known > previous_close) & (df.known <= closes.iloc[-1]) & df.headline.ne("")].copy()
    if df.empty:
        return out
    idx = pd.DatetimeIndex(closes).searchsorted(pd.DatetimeIndex(df.known), side="left")
    df["session"] = out.index[idx]
    df["key"] = df.headline.str.casefold()
    df = df.sort_values(["known", "key"], ascending=[False, True]).drop_duplicates(["session", "key"])
    for session, group in df.groupby("session", sort=False):
        out.loc[session] = [" [SEP] ".join(group.headline.head(CAP)), len(group),
                            (closes.loc[session] - group.known.iloc[0]).total_seconds() / 3600]
    return out


def read_bars(path):
    raw = pd.read_csv(path, dtype={"ticker": str})
    raw["ticker"] = raw.ticker.str.upper()
    raw["date"] = pd.to_datetime(raw.date, format="%Y-%m-%d", errors="raise")
    if raw.empty or raw.duplicated(["ticker", "date"]).any():
        raise ValueError("Expected one bar per ticker and session")
    return raw


def read_news(path):
    if path is None:
        return pd.DataFrame(columns=["ticker", "published_at", "headline"])
    raw = pd.read_csv(path, dtype=str)
    raw["ticker"] = raw.ticker.str.upper()
    return raw


def align(bars, news, start=None, end=None):
    if bars.empty:
        raise ValueError("No price bars found")
    bars = bars.sort_values("date").set_index("date")
    closes, previous = sessions(start or bars.index.min(), end or bars.index.max())
    if closes.empty:
        raise ValueError("No market closes in the selected period")
    inside = bars.loc[closes.index[0]:closes.index[-1]]
    if not inside.index.difference(closes.index).empty:
        raise ValueError("A price row is dated on a non-trading session")
    frame = bars[BAR].apply(pd.to_numeric, errors="raise").reindex(closes.index)
    bad = (~np.isfinite(frame)).any(axis=1) | (frame[BAR[:-1]] <= 0).any(axis=1) | (frame.volume < 0)
    bad |= (frame.high < frame[["open", "close", "low"]].max(axis=1)) | (frame.low > frame[["open", "close"]].min(axis=1))
    frame.loc[bad, :] = np.nan
    return frame.join(news_days(news, closes, previous))


@torch.inference_mode()
def embed(digests, device, batch_size, snapshot=None):
    labels = sorted({s for s in digests if s})
    if not labels:
        return {}, 0
    name, opts = (str(snapshot), {"local_files_only": True}) if snapshot else model_source("finbert")
    tokenizer = AutoTokenizer.from_pretrained(name, **opts)
    model = AutoModel.from_pretrained(name, add_pooling_layer=False, use_safetensors=True, **opts).eval().to(device)
    result = {}
    for i in trange(0, len(labels), batch_size, desc="FinBERT daily headlines", unit="batch"):
        batch = labels[i:i + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=TOKENS).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            features = model(**tokens).last_hidden_state[:, 0]
        result.update(zip(batch, features.float().cpu().numpy().astype(np.float16)))
    return result, sum(p.numel() for p in model.parameters())


@dataclass
class Panel:
    dates: np.ndarray
    bars: np.ndarray
    news: np.ndarray
    counts: np.ndarray
    ages: np.ndarray

    @classmethod
    def from_frame(cls, frame, embeddings):
        zero = np.zeros(WIDTH, dtype=np.float16)
        return cls(frame.index.to_numpy(dtype="datetime64[D]"), frame[BAR].to_numpy(np.float64),
                   np.stack([embeddings.get(digest, zero) for digest in frame.digest]),
                   frame["count"].to_numpy(np.int32), frame.age_hours.to_numpy(np.float32))


def save_panels(out, panels, metadata):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as f:
        np.savez_compressed(f, **{f"{ticker}/{key}": arr for ticker, panel in panels.items() for key, arr in vars(panel).items()})
    temp = Path(f.name)
    with temp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    name = f"panels-{digest[:16]}.npz"
    os.replace(temp, out / name)
    atomic_json(out / "manifest.json", {**metadata, "file": name, "sha256": digest, "text": TEXT_SPEC})


def load_panels(folder):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["text"] != TEXT_SPEC:
        raise ValueError("Prepared text encoder or digest settings differ from this model")
    with np.load(folder / meta["file"], allow_pickle=False) as data:
        panels = {t: Panel(**{k: data[f"{t}/{k}"] for k in Panel.__dataclass_fields__}) for t in meta["tickers"]}
    return panels, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, default=Path("data/raw/prices.csv"))
    p.add_argument("--news", type=Path, default=Path("data/raw/news.csv"))
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if min(a.batch_size, a.threads) < 1:
        p.error("batch size and threads must be positive")
    torch.set_num_threads(a.threads)
    bars, news = read_bars(a.prices), read_news(a.news)
    frames = {t: align(g, news.loc[news.ticker.eq(t)]) for t, g in bars.groupby("ticker")}
    embeddings, parameters = embed((s for frame in frames.values() for s in frame.digest), device_for(a.device), a.batch_size)
    panels = {t: Panel.from_frame(frame, embeddings) for t, frame in frames.items()}
    coverage = {t: {"sessions": len(f), "valid_bars": int(f.close.notna().sum()), "news_days": int(f["count"].gt(0).sum()),
                    "headlines": int(f["count"].sum()), "start": str(f.index[0].date()), "end": str(f.index[-1].date())}
                for t, f in frames.items()}
    inputs = {}
    for name, path in [("prices", a.prices), ("news", a.news)]:
        with path.open("rb") as f:
            inputs[name] = hashlib.file_digest(f, "sha256").hexdigest()
    save_panels(a.out, panels, {"tickers": sorted(panels), "coverage": coverage, "input_sha256": inputs,
                                "unique_digests": len(embeddings), "frozen_text_parameters": parameters})
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
