"""Download FNSPID price bars and the original Benzinga headline archive in bounded memory."""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

from .settings import DATA_ID, DATA_REV, END, START, TICKERS, atomic_json

NEWS_ID = "miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests"
NEWS_URL = f"https://api.kaggle.com/v1/datasets/download/{NEWS_ID}?datasetVersionNumber=2"
NEWS_FILE = "raw_analyst_ratings.csv"
PRICE_FILE = "Stock_price/full_history.zip"
SYMBOL = r"[A-Z0-9][A-Z0-9.\-]{0,14}"


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_headlines(cache):
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "benzinga-v2.zip"
    if out.is_file() and zipfile.is_zipfile(out):
        return out
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as f:
        tmp = Path(f.name)
    try:
        with requests.get(NEWS_URL, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for block in response.iter_content(2**20):
                    f.write(block)
        with zipfile.ZipFile(tmp) as archive:
            archive.getinfo(NEWS_FILE)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def available_times(raw, lag_hours):
    """Keep supplied offsets. Interpret naive source clocks in New York and midnight as date-only."""
    dates = raw.str.strip()
    explicit = dates.str.contains(r"(?:Z|UTC|[+-]\d{2}:?\d{2})$", case=False, na=False)
    stamp = pd.to_datetime(dates.where(explicit), format="mixed", utc=True, errors="coerce")
    naive = pd.to_datetime(dates.where(~explicit), format="mixed", errors="coerce")
    local = naive.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    stamp = stamp.where(explicit, local.dt.tz_convert("UTC"))
    coarse = dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}") | dates.str.contains(
        r"[ T]00:00(?::00)?(?:\.0+)?(?:\s*UTC|Z|[+-]\d{2}:?\d{2})?$", regex=True, na=False
    )
    day_end = (pd.to_datetime(dates.str[:10], errors="coerce") + pd.Timedelta(days=1))
    day_end = day_end.dt.tz_localize("America/New_York").dt.tz_convert("UTC") - pd.Timedelta(nanoseconds=1)
    return stamp, stamp.where(~coarse, day_end) + pd.Timedelta(hours=lag_hours), coarse


def extract_prices(path, tickers, start, end):
    frames = []
    with zipfile.ZipFile(path) as archive:
        for ticker in tickers:
            with archive.open(f"full_history/{ticker}.csv") as f:
                frame = pd.read_csv(f).rename(columns={"adj close": "adj_close"})
            frame = frame[frame.date.between(start, end)].copy()
            if frame.empty:
                raise ValueError(f"No prices for {ticker} in the requested period")
            frame["ticker"] = ticker
            frames.append(frame)
    return pd.concat(frames).sort_values(["ticker", "date"])


def extract_news(file, tickers, start, end, lag_hours):
    # Include the weekend/holiday preceding the first closing bell.
    earliest = (pd.Timestamp(start) - pd.Timedelta(days=14 + lag_hours / 24)).strftime("%Y-%m-%d")
    columns = ["date", "headline", "stock", "url"]
    frames = []
    for chunk in pd.read_csv(file, usecols=columns, dtype=str, chunksize=90_000, keep_default_na=False):
        rows = chunk.loc[chunk.stock.isin(tickers) & chunk.date.str[:10].between(earliest, end)].copy()
        if rows.empty:
            continue
        rows = rows.rename(columns={"stock": "ticker"})
        rows["published_at"], rows["available_at"], rows["date_only"] = available_times(rows.date, lag_hours)
        rows["headline"] = rows.headline.str.strip()
        frames.append(rows.loc[rows.available_at.notna() & rows.headline.ne(""),
                               ["ticker", "published_at", "available_at", "date_only", "headline", "url"]])
    if not frames:
        raise ValueError("The selected period and tickers have no news in the Benzinga archive")
    result = pd.concat(frames).sort_values(["ticker", "available_at", "headline", "url"])
    # Reprints on later days are valid observations. Remove duplicate records for the same event.
    return result.drop_duplicates(["ticker", "available_at", "headline"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers", nargs="+", default=TICKERS)
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--price-zip", type=Path)
    p.add_argument("--news-file", type=Path, help="Local version-2 ZIP or its raw_analyst_ratings.csv")
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--source-lag-hours", type=int, default=0, help="Extra embargo after the availability policy")
    args = p.parse_args()
    s = pd.Series(args.tickers, dtype=str).str.upper().drop_duplicates()
    if not s.str.fullmatch(SYMBOL).all() or args.source_lag_hours < 0:
        p.error("Invalid ticker or negative source lag")
    start, end = (pd.Timestamp(d).date().isoformat() for d in [args.start, args.end])
    if start > end:
        p.error("--end must follow --start")
    news_path = args.news_file or fetch_headlines(args.cache)
    price_path = args.price_zip or Path(hf_hub_download(DATA_ID, PRICE_FILE, revision=DATA_REV, repo_type="dataset"))
    prices = extract_prices(price_path, s, start, end)
    if zipfile.is_zipfile(news_path):
        with zipfile.ZipFile(news_path) as archive, archive.open(NEWS_FILE) as f:
            news = extract_news(f, s, start, end, args.source_lag_hours)
    else:
        news = extract_news(news_path, s, start, end, args.source_lag_hours)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        for name, frame in [("prices", prices), ("news", news)]:
            file = Path(tmp) / f"{name}.csv"
            frame.to_csv(file, index=False)
            os.replace(file, args.out / file.name)
    manifest = {"prices_dataset": DATA_ID, "prices_revision": DATA_REV, "news_dataset": NEWS_ID, "news_version": 2,
                "source_lag_hours": args.source_lag_hours,
                "start": start, "end": end, "tickers": s.tolist(), "rows": {"prices": len(prices), "news": len(news)},
                "inputs": {"price_archive_sha256": checksum(price_path), "news_input_sha256": checksum(news_path)},
                "outputs": {x: checksum(args.out / x) for x in ["prices.csv", "news.csv"]}}
    atomic_json(args.out / "source.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
