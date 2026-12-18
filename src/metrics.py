import numpy as np


def roc_auc(y, p):
    """AUC via the rank-sum (Mann-Whitney) formula, with average ranks for ties."""
    y, p = np.asarray(y), np.asarray(p)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    ranks = (cum - (counts - 1) / 2.0)[inv]          # average rank of each tie group (1-based)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def confusion_matrix(y, p, thr):
    y = np.asarray(y); pred = (np.asarray(p) >= thr).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0))); fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0))); tp = int(np.sum((y == 1) & (pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def best_f1_threshold(y, p):
    """Return (threshold, F1) maximizing F1. Use on VALIDATION data."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[ps[1:] != ps[:-1], True]            # evaluate only at distinct thresholds
    tp, fp, ths = tp[last], fp[last], ps[last]
    f1 = 2 * tp / (tp + fp + (y.sum()))              # = 2TP / (2TP + FP + FN)
    i = int(np.argmax(f1))
    return float(ths[i]), float(f1[i])


def evaluate(y, p, thr):
    (tn, fp), (fn, tp) = confusion_matrix(y, p, thr)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"auc": roc_auc(y, p), "accuracy": (tp + tn) / len(y), "precision": prec,
            "recall": rec, "f1": f1, "threshold": thr, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}