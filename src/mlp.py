"""
MLP for binary classification (our "manual" model).

Architecture: configurable list of layer sizes, ReLU hidden layers, sigmoid output
Loss: binary cross-entropy (computed from logits for numerical stability), optional positive-class weight and L2 penalty
Optimizers: mini-batch SGD with momentum, or Adam. Both written by hand
Extras: early stopping on validation loss, gradient check, metrics (confusion matrix, precision/recall/F1, ROC curve, ROC-AUC)
"""

import numpy as np


def sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_with_logits(z, y, pos_weight=1.0):
    """
    per-sample weighted BCE from logits z, labels y in {0,1}.
    loss = w * [max(z,0) - z*y + log(1 + exp(-|z|))],  w = pos_weight if y==1 else 1
    Returns (per_sample_loss, per_sample_weight).
    """
    w = 1.0 + (pos_weight - 1.0) * y
    loss = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return w * loss, w


class MLP:
    def __init__(self, layer_sizes, l2=0.0, seed=0):
        """
        layer_sizes: e.g. [21, 64, 32, 1] -> input 21, hidden 64 and 32, one output logit.
        l2: L2 penalty strength (applied to weights, not biases).
        """
        if layer_sizes[-1] != 1:
            raise ValueError("Last layer size must be 1 for binary classification")
        self.layer_sizes = list(layer_sizes)
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        # weights and bias arrays
        self.W, self.b = [], []
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization for weights
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self._reset_optimizer()



    def _forward(self, X):
        """returns logits (N,) and cache of layer inputs needed for backprop"""
        a = X
        cache = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            cache.append((a, z))
            a = np.maximum(z, 0) if i < len(self.W) - 1 else z
        return a.ravel(), cache

    def predict_proba(self, X):
        z, _ = self._forward(X)
        return sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold)

    def loss(self, X, y, pos_weight=1.0):
        z, _ = self._forward(X)
        per, w = bce_with_logits(z, y, pos_weight)
        data_loss = per.sum() / w.sum()
        return data_loss + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W)

    def loss_and_grads(self, X, y, pos_weight=1.0):
        """full forward + backward pass. Returns (loss, dW list, db list)"""
        z, cache = self._forward(X)
        per, w = bce_with_logits(z, y, pos_weight)
        norm = w.sum()
        loss = per.sum() / norm + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W)

        # d loss / d logit = w * (sigmoid(z) - y) / sum(w)
        delta = (w * (sigmoid(z) - y) / norm).reshape(-1, 1)
        dW, db = [None] * len(self.W), [None] * len(self.W)
        # backprop from output layer to input layer
        for i in reversed(range(len(self.W))):
            a_in, _ = cache[i]
            dW[i] = a_in.T @ delta + self.l2 * self.W[i]
            db[i] = delta.sum(axis=0)
            # push delta through weights and ReLU mask of previous layer
            if i > 0:
                delta = (delta @ self.W[i].T) * (cache[i - 1][1] > 0)
        return loss, dW, db



    def _reset_optimizer(self):
        self.t = 0
        self.mW = [np.zeros_like(W) for W in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vW = [np.zeros_like(W) for W in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    def _step(self, dW, db, lr, optimizer, momentum=0.9, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i in range(len(self.W)):
            if optimizer == "sgd":
                # velocity update, then move params by velocity
                self.mW[i] = momentum * self.mW[i] - lr * dW[i]
                self.mb[i] = momentum * self.mb[i] - lr * db[i]
                self.W[i] += self.mW[i]
                self.b[i] += self.mb[i]
            elif optimizer == "adam":
                # same update for weights and biases: moment estimates, bias correction, step
                for p, g, m, v in ((self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g[i]
                    v[i] = beta2 * v[i] + (1 - beta2) * g[i] ** 2
                    m_hat = m[i] / (1 - beta1 ** self.t)
                    v_hat = v[i] / (1 - beta2 ** self.t)
                    p[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            else:
                raise ValueError("optimizer must be 'sgd' or 'adam'")



    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=256,
            lr=1e-3, optimizer="adam", pos_weight=1.0, patience=5, verbose=True, seed=0):
        """
        mini-batch training. If validation data is given, tracks val loss and restores the
        best weights (early stopping after `patience` epochs without improvement).
        Returns a history dict with per-epoch train_loss / val_loss.
        """
        rng = np.random.default_rng(seed)
        self._reset_optimizer()
        n = X_train.shape[0]
        history = {"train_loss": [], "val_loss": []}
        best_val, best_params, wait = np.inf, None, 0

        for epoch in range(1, epochs + 1):
            # shuffle, then take optimizer step per mini-batch
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                _, dW, db = self.loss_and_grads(X_train[idx], y_train[idx], pos_weight)
                self._step(dW, db, lr, optimizer)

            # full-pass train loss at end of epoch
            tr = self.loss(X_train, y_train, pos_weight)
            history["train_loss"].append(tr)
            msg = f"epoch {epoch:3d}  train_loss={tr:.4f}"
            if X_val is not None:
                va = self.loss(X_val, y_val, pos_weight)
                history["val_loss"].append(va)
                msg += f"  val_loss={va:.4f}"
                # snapshot weights on improvement, otherwise count toward patience
                if va < best_val - 1e-6:
                    best_val, wait = va, 0
                    best_params = self.get_params()
                else:
                    wait += 1
            if verbose:
                print(msg)
            # early stopping
            if X_val is not None and wait >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}; restoring best weights.")
                break
        # restore best weights seen on validation
        if best_params is not None:
            self.set_params(best_params)
        return history

    def get_params(self):
        return [W.copy() for W in self.W], [b.copy() for b in self.b]

    def set_params(self, params):
        self.W = [W.copy() for W in params[0]]
        self.b = [b.copy() for b in params[1]]

    def save(self, path):
        np.savez(path, layer_sizes=self.layer_sizes,
                 **{f"W{i}": W for i, W in enumerate(self.W)},
                 **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        d = np.load(path)
        model = cls(list(d["layer_sizes"]))
        model.W = [d[f"W{i}"] for i in range(len(model.W))]
        model.b = [d[f"b{i}"] for i in range(len(model.b))]
        return model



def gradient_check(model, X, y, pos_weight=1.0, eps=1e-5, n_per_param=5, seed=0):
    """
    compare analytic gradients with centered finite differences on randomly chosen entries.
    Use small batch (20-50 rows). Returns max relative error.
    """
    rng = np.random.default_rng(seed)
    # analytic gradients from backprop
    _, dW, db = model.loss_and_grads(X, y, pos_weight)
    worst = 0.0
    for params, grads in ((model.W, dW), (model.b, db)):
        for p, g in zip(params, grads):
            # flat views so perturbing flat_p edits model params in place
            flat_p, flat_g = p.reshape(-1), g.reshape(-1)
            for j in rng.choice(flat_p.size, size=min(n_per_param, flat_p.size), replace=False):
                # nudge entry up and down, then restore original value
                orig = flat_p[j]
                flat_p[j] = orig + eps
                lp = model.loss(X, y, pos_weight)
                flat_p[j] = orig - eps
                lm = model.loss(X, y, pos_weight)
                flat_p[j] = orig
                # centered difference vs analytic, as relative error
                num = (lp - lm) / (2 * eps)
                rel = abs(num - flat_g[j]) / max(1e-8, abs(num) + abs(flat_g[j]))
                worst = max(worst, rel)
    return worst


def confusion_matrix(y_true, y_pred):
    """returns [[TN, FP], [FN, TP]]"""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return np.array([[tn, fp], [fn, tp]])


def precision_recall_f1(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def roc_auc(y_true, scores):
    """auc via rank-sum formula, with average ranks for ties"""
    y_true = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y_true.sum()), int((1 - y_true).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both classes to compute AUC.")
    # tied scores share average of ranks they span
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = avg_rank[inv]
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve(y_true, scores):
    """returns (fpr, tpr) arrays for plotting, starting at (0, 0)"""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y_true[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    # keep only last index per tied-score group so ties collapse to single point
    last_of_group = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tpr = np.r_[0.0, tps[last_of_group] / tps[-1]]
    fpr = np.r_[0.0, fps[last_of_group] / fps[-1]]
    return fpr, tpr


def best_f1_threshold(y_true, scores, grid=None):
    """pick threshold that maximizes f1, tune this on validation set"""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    f1s = [precision_recall_f1(y_true, (scores >= t).astype(int))[2] for t in grid]
    k = int(np.argmax(f1s))
    return float(grid[k]), float(f1s[k])


def evaluate(y_true, scores, threshold=0.5):
    """dict of headline metrics at given threshold"""
    y_pred = (scores >= threshold).astype(int)
    p, r, f1 = precision_recall_f1(y_true, y_pred)
    return {
        "threshold": threshold,
        "accuracy": float((y_pred == y_true).mean()),
        "precision": p, "recall": r, "f1": f1,
        "auc": roc_auc(y_true, scores),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
