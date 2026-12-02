"""Fine-tune the last Chronos encoder block and a multi-horizon direction head."""
import argparse
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model, save_model
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .metrics import scores
from .model import Forecaster
from .panel import load_panels
from .settings import HISTORY, HORIZONS, TIME_ID, TIME_REV, TRAIN_END, VAL_END, atomic_json, device_for
from .windows import Windows, labels, split_origins


def precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    observed, predicted = [], []
    for *x, y in batches:
        with precision(device):
            logits = model(*(v.to(device) for v in x))
        observed.append(y.numpy())
        predicted.append(logits.float().sigmoid().cpu().numpy())
    y, p = np.concatenate(observed), np.concatenate(predicted)
    return scores(y, p), y, p


def log_scores(writer, name, values, step):
    for horizon, row in values.items():
        for metric in ("accuracy", "balanced_accuracy", "auroc", "brier", "log_loss"):
            if row[metric] is not None:
                writer.add_scalar(f"{name}/{metric}_{horizon}d", row[metric], step)


def describe_split(panels, refs):
    counts = {}
    days_with_news = {}
    for ref in refs:
        counts[ref.ticker] = counts.get(ref.ticker, 0) + 1
        days_with_news[ref.ticker] = days_with_news.get(ref.ticker, 0) + int(panels[ref.ticker].counts[ref.i] > 0)
    return {"origins": len(refs), "by_ticker": counts, "origins_with_news": days_with_news,
            "first_origin": str(min(panels[r.ticker].dates[r.i] for r in refs)),
            "last_origin": str(max(panels[r.ticker].dates[r.i] for r in refs)),
            "last_label": str(max(panels[r.ticker].dates[r.i + max(HORIZONS)] for r in refs))}


def test_report(run, model, loader, device, refs, panels, rates, writer, epoch):
    metrics, y, p = evaluate(model, loader, device)
    prior = np.broadcast_to(rates, p.shape)
    records = []
    for ref, probs, yy in zip(refs, p, y):
        panel = panels[ref.ticker]
        _, returns = labels(panel, ref.i)
        for j, h in enumerate(HORIZONS):
            records.append((ref.ticker, str(panel.dates[ref.i]), h, str(panel.dates[ref.i + h]),
                            float(probs[j]), int(yy[j]), float(returns[j]), float(rates[j])))
    frame = pd.DataFrame.from_records(records, columns=["ticker", "origin", "horizon", "target_date", "p_up",
                                                        "actual_up", "realized_return", "train_prior"])
    frame.to_csv(run / "test_predictions.csv", index=False)
    symbols = np.array([r.ticker for r in refs])
    by_ticker = {t: scores(y[symbols == t], p[symbols == t]) for t in sorted(set(symbols))}
    report = {"model": metrics, "train_prior": scores(y, prior), "by_ticker": by_ticker}
    atomic_json(run / "test.json", report)
    log_scores(writer, "test", metrics, epoch)
    log_scores(writer, "test_train_prior", report["train_prior"], epoch)
    print("Holdout", json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--val-end", default=VAL_END)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--price-only", action="store_true", help="Retrain an ablation without news content or timing")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    a = parser.parse_args()
    if min(a.epochs, a.batch_size, a.threads, a.encoder_lr, a.head_lr) <= 0:
        parser.error("Training counts and learning rates must be positive")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = device_for(a.device)
    panels, meta = load_panels(a.prepared)
    splits, discarded = split_origins(panels, a.train_end, a.val_end)
    loaders = {s: DataLoader(Windows(panels, refs), batch_size=a.batch_size, shuffle=s == "train",
                             generator=torch.Generator().manual_seed(a.seed))
               for s, refs in splits.items()}
    rates = np.stack([labels(panels[r.ticker], r.i)[0] for r in splits["train"]]).mean(axis=0, dtype=np.float64)
    model = Forecaster.pretrained(a.price_only).to(device)
    encoder, head = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (encoder if name.startswith("encoder.") else head).append(param)
    opt = torch.optim.AdamW([{"params": encoder, "lr": a.encoder_lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.01)
    kind = "price-only" if a.price_only else "multimodal"
    run = a.run or Path("runs") / (kind + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True, exist_ok=False)
    text_params = 0 if a.price_only else int(meta["frozen_text_parameters"])
    size = {"forecaster": sum(p.numel() for p in model.parameters()), "frozen_finbert": text_params,
            "trainable": sum(p.numel() for p in encoder + head)}
    size["total"] = size["forecaster"] + text_params
    config = {"format": 1, "history": HISTORY, "horizons": HORIZONS, "price_only": a.price_only,
              "chronos": TIME_ID, "revision": TIME_REV, "encoder_config": model.encoder.config.to_dict(),
              "text_spec": meta["text"], "parameters": size}
    atomic_json(run / "model.json", config)
    experiment = {"variant": kind, "seed": a.seed, "train_end": a.train_end, "val_end": a.val_end,
                  "epochs": a.epochs, "batch_size": a.batch_size, "encoder_lr": a.encoder_lr, "head_lr": a.head_lr,
                  "device": str(device), "hardware": torch.cuda.get_device_name() if device.type == "cuda" else platform.machine(),
                  "torch": str(torch.__version__), "bf16": device.type == "cuda" and torch.cuda.is_bf16_supported(),
                  "data_sha256": meta["sha256"], "splits": {s: describe_split(panels, refs) for s, refs in splits.items()},
                  "discarded": discarded, "train_prior": rates.tolist(), "parameters": size}
    atomic_json(run / "experiment.json", experiment)
    print(json.dumps(experiment, indent=2), flush=True)
    history, best, best_epoch, step = [], float("inf"), None, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with SummaryWriter(log_dir=str(run), flush_secs=5) as writer:
        for epoch in range(1, a.epochs + 1):
            model.train()
            total_loss, count = 0.0, 0
            for *inputs, y in loaders["train"]:
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                with precision(device):
                    logits = model(*(v.to(device) for v in inputs))
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder + head, 1.0)
                opt.step()
                step += 1
                scalar = loss.item()
                total_loss += scalar * len(y)
                count += len(y)
                writer.add_scalar("batch/train_bce", scalar, step)
            val, _, _ = evaluate(model, loaders["val"], device)
            val_loss = float(np.mean([row["log_loss"] for row in val.values()]))
            train_loss = total_loss / count
            log_scores(writer, "val", val, epoch)
            writer.add_scalars("epoch/bce", {"train": train_loss, "val": val_loss}, epoch)
            if val_loss < best:
                save_model(model, str(run / "best.tmp.safetensors"))
                os.replace(run / "best.tmp.safetensors", run / "best.safetensors")
                best, best_epoch = val_loss, epoch
            history.append({"epoch": epoch, "step": step, "train_bce": train_loss, "val_bce": val_loss, "val": val})
            atomic_json(run / "history.json", history)
            writer.flush()
            print(f"Epoch {epoch}/{a.epochs}  train BCE {train_loss:.4f}  val BCE {val_loss:.4f}  best {best_epoch}", flush=True)
        load_model(model, str(run / "best.safetensors"))
        test_report(run, model, loaders["test"], device, splits["test"], panels, rates, writer, best_epoch)
    experiment.update(best_epoch=best_epoch, best_val_bce=best,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    atomic_json(run / "experiment.json", experiment)


if __name__ == "__main__":
    main()
