
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss


def top15_mask(p, ids):
    k = int(np.floor(0.15 * len(p) + 1e-9))
    order = np.lexsort((np.asarray(ids), -np.asarray(p, float)))
    m = np.zeros(len(p), bool)
    m[order[:k]] = True
    return m


def recall_at_15(y, p, ids):
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")         
    return float(y[top15_mask(p, ids)].sum() / y.sum())


def cost(y, p, t=0.2):

    y = np.asarray(y)
    f = np.asarray(p) >= t
    return float((4 * ((y == 1) & ~f).sum() + ((y == 0) & f).sum()) / len(y))


def evaluate(y, p, ids):
    return {"auc": float(roc_auc_score(y, p)), "recall_at_15": recall_at_15(y, p, ids),
            "brier": float(brier_score_loss(y, p)), "cost": cost(y, p)}


def bootstrap(stat, n, B=200, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
