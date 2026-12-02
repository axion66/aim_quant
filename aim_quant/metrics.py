import numpy as np
from sklearn.metrics import roc_auc_score

from .settings import HORIZONS


def scores(y, p):
    results = {}
    for j, horizon in enumerate(HORIZONS):
        target, prob = y[:, j], np.clip(p[:, j].astype(np.float64), 1e-7, 1 - 1e-7)
        up = target.astype(bool)
        correct = ((prob >= 0.5) == up)
        both = up.any() and (~up).any()
        results[str(horizon)] = {
            "n": len(up), "up_rate": float(up.mean()), "accuracy": float(correct.mean()),
            "balanced_accuracy": float((correct[up].mean() + correct[~up].mean()) / 2) if both else None,
            "auroc": float(roc_auc_score(up, prob)) if both else None,
            "brier": float(np.square(prob - target).mean()),
            "log_loss": float(-np.mean(target * np.log(prob) + (1 - target) * np.log1p(-prob))),
        }
    return results
