# Stock direction from prices and company news

At the regular US equity close, predict whether adjusted close will be higher in 1, 5 and 10 trading sessions. Every forecast consumes exactly 100 consecutive completed sessions. An unchanged price belongs to the flat-or-down class.

## Completed cloud experiment

The hosted CPU run fitted both models on **NFLX, QCOM, PFE and CAT**. There were 1,572 training windows, 456 validation windows and 916 held-out windows per horizon. Holdout forecast closes ranged from July 1, 2019 to May 27, 2020, with labels through June 10. Both models selected epoch 1 of 3. [Cloud run](https://github.com/axion66/aim_quant/actions/runs/46933440262) · [Weights and interactive report](https://github.com/axion66/aim_quant/releases/tag/pilot-2020-v1)

| Sessions | News + prices AUROC | Price-only AUROC | News + prices Brier | Price-only Brier | Training-prior Brier |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.477 | 0.504 | 0.2574 | 0.2560 | 0.2521 |
| 5 | 0.470 | 0.487 | 0.2542 | 0.2515 | 0.2518 |
| 10 | 0.471 | 0.517 | 0.2524 | 0.2521 | 0.2511 |

The model with news scored worse than the retrained price-only model at all three horizons on both measures. AUROC rewards higher values and Brier rewards lower values. A time-constant prior has AUROC 0.500 at each horizon.

Each stock has 865 valid bars. After session alignment and within-day deduplication there are 2,732 NFLX headlines on 735 sessions, 1,493 QCOM headlines on 536 sessions, 1,293 PFE headlines on 589 sessions and 974 CAT headlines on 394 sessions. Of 6,532 extracted records, 6,495 had only a date or a midnight stamp, including all training-period records. This is primarily a test of **daily** alignment. An initial coverage check showed little or no training text for AAPL, MSFT and JPM, partial coverage for XOM, and no NVDA file in the price archive.

The multimodal model contains **113,171,332 parameters**, including 108,891,648 frozen FinBERT parameters and 4,279,684 forecaster parameters. AdamW updates 870,148 parameters. Together the model parameters occupy about 432 MiB at FP32. The supervised training process loads only the forecaster and precomputed embeddings. The hosted run did not measure A100 peak memory.

After unzipping the release's `forecast-model.zip`, use `--run model` for raw-price inference. It includes the trained forecaster, the original pinned FinBERT snapshot, tokenizer and notices. The raw-data path can run fully offline once Python dependencies are installed.

## Run the experiment

Use Python 3.11. On an A100, install the CUDA build of PyTorch appropriate for the driver first. The same experiment runs on CPU. From the repository root:

On an allocated A100 with dependencies installed, `bash scripts/train_a100.sh` runs the full three-epoch experiment and ablation, records device name and peak CUDA memory, and generates the interactive report.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m aim_quant.download
python -m aim_quant.panel
python -m aim_quant.train --run runs/fusion --epochs 3
python -m aim_quant.train --run runs/prices --price-only --epochs 3
python -m aim_quant.predict --run runs/fusion --ticker QCOM
```

To run on GitHub's hosted CPU, open **Actions → Stock and news experiment → Run workflow**. The run log shows each epoch. The summary compares holdout results. The downloadable artifact contains both fitted checkpoints, per-ticker forecasts, the prepared panel and TensorBoard logs. Artifacts are retained for 30 days. To retrieve a run into a fresh directory:

```bash
gh run download RUN_ID -n stock-forecast-experiment -D experiment
tensorboard --logdir experiment/runs
python -m aim_quant.predict --run experiment/runs/fusion --prepared experiment/data/prepared --ticker QCOM
```

For a local live visualizer, run `tensorboard --logdir runs` in a second terminal and open the URL it prints. Follow step-level training loss, epoch training and validation loss, and validation AUROC, Brier score and balanced accuracy at each horizon.

For an offline visualizer after training, run `python -m aim_quant.report --runs experiment/runs --out forecast-report.html` on the downloaded artifact, then open the HTML file in a browser. Select the model, ticker and horizon to inspect training curves, held-out probabilities and per-stock scores.

## Data and timestamps

The default universe is QCOM, NFLX, PFE and CAT. These names have company-tagged news in the training years and span semiconductors, entertainment, pharmaceuticals and industrials. The price archive supplies raw OHLCV and adjusted closes. The original Benzinga news archive preserves the publisher's timezone offset when present. The two archives total about 810 MB. Data and base-model downloads are cached. News text stays in the local extraction. Source IDs, revisions, file hashes and selection parameters are written to `data/raw/source.json`.

The downloader reads the selected ticker CSVs from the price ZIP and streams the headline CSV in chunks. To reuse the original archives, pass `--price-zip PATH --news-file PATH`. Set `--tickers`, `--start`, and `--end` to change the scope. The default bar period is 2017-01-03 through 2020-06-10. Review the original data terms for reuse. FNSPID publishes under CC BY-NC 4.0 and the headline archive identifies Benzinga as the rights holder. [Price archive](https://huggingface.co/datasets/Zihan1004/FNSPID) · [Headline archive](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests)

Each news item joins the first official XNYS close at or after its availability time. A Friday after-close item goes to the next trading session. The exchange calendar includes holidays, daylight saving and early closes. Date-only or midnight source stamps become available at the end of their New York date. An optional `--source-lag-hours` adds a further embargo. Publisher timestamps approximate availability in the absence of vendor arrival logs. Within each ticker/session, the pipeline removes duplicate titles, orders them newest first and encodes up to three in a 64-token digest. Empty news days carry a zero vector and a mask.

## Model and training

The pretrained Chronos-T5 Tiny encoder tokenizes the 100 in-window adjusted-close log returns with its original mean-scale bins and EOS. The first return is zero so the model needs exactly 100 bars. A price projection also sees close/open return, high/low range, daily return and within-window normalized log volume. FinBERT provides a frozen 768-wide daily CLS embedding. A learned gate combines it with the matching Chronos session state, headline count and hours since the latest available item. A learned weighted mean plus the final session state feed three sigmoid outputs.

Fine-tuning updates the final Chronos encoder block, final normalization and fusion head. AdamW uses 2e-5 for the encoder and 3e-4 for the head. The loss is mean binary cross-entropy across horizons. The default batch size is 32. The GPU path uses BF16 autocast when supported. FinBERT runs separately during preprocessing. The experiment logs exact parameter counts and peak CUDA allocation when run on CUDA. Pretrained revisions are pinned. To use offline snapshots of those revisions set `AIM_CHRONOS_DIR` and `AIM_FINBERT_DIR`. [Chronos](https://huggingface.co/amazon/chronos-t5-tiny) · [FinBERT](https://huggingface.co/ProsusAI/finbert)

Training labels mature by 2018-12-31. Validation origins start after that date and their labels mature by 2019-06-28. Test origins follow the validation boundary. A window crossing a boundary with any future label is purged. Past context can cross a boundary. Missing bars invalidate affected windows. Windows for all tickers follow the same dates. The lowest validation mean log loss selects the checkpoint. A separately fitted price-only model and the training up rate for each horizon are baselines. The test output includes accuracy at 0.5, balanced accuracy, AUROC, Brier score, log loss and every prediction. Overlapping forward returns and common market days make the rows dependent. The historical period predates Chronos's release, so it cannot establish fully prospective performance of the pretrained model. No trading simulation or execution costs enter these scores.

## Forecast with fresh data

```bash
python -m aim_quant.predict --run runs/fusion --ticker QCOM --prices new_prices.csv --news new_news.csv
python -m aim_quant.predict --run runs/fusion --ticker QCOM --prices new_prices.csv
```

Use one row per completed session with columns `ticker,date,open,high,low,close,adj_close,volume`. Supply the most recent 100 consecutive sessions or more. A new closing bar advances the window by one session. Both the price features and label use split-consistent inputs. Optional news CSV columns are `ticker,published_at,headline` and optionally `available_at`. Supply timezone-aware timestamps, including the actual arrival time when known. For date-only custom news, supply a conservative end-of-day availability timestamp. Omit `--news` for a price-only input to the multimodal model. To exclude only the latest day's news, keep earlier news rows in the CSV. Use `--as-of YYYY-MM-DD` for historical replay. The result gives the forecast close, three target dates, up probabilities and thresholded directions.

Use `python -m unittest discover -s tests -v` to check holiday and early-close alignment, date precision, purged chronological splits, missing sessions and checkpoint reload.

## Research

The price tokenizer and encoder follow [Chronos](https://arxiv.org/abs/2403.07815). The frozen text representation uses [FinBERT](https://arxiv.org/abs/1908.10063). [FNSPID](https://arxiv.org/abs/2402.06698) documents the historical price archive and the broader multimodal dataset. The gated fusion and direction labels are specific to this experiment.
