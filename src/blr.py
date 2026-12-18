import numpy as np


def sigmod(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class BayesianLogisticRegression:
    def __init__(self, alpha=1.0, intercept_alpha=1e-2, max_iter=100, tol=1e-8, seed=0):
        """alpha: prior precision on feature weights (larger = stronger shrinkage).
        intercept_alpha: prior precision on the intercept (kept small, so it is barely penalized)."""
        self.alpha, self.intercept_alpha = alpha, intercept_alpha
        self.max_iter, self.tol = max_iter, tol
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _design(X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def _prior_precision(self, d):
        a = np.full(d, float(self.alpha))
        a[0] = self.intercept_alpha
        return a

    def neg_log_post(self, Phi, y, w, a0):
        z = Phi @ w
        nll = np.sum(np.logaddexp(0.0, z) - y * z)
        return nll + 0.5 * np.sum(a0 * w * w)

    def fit(self, X, y):
        Phi, y = self._design(X), np.asarray(y, dtype=np.float64)
        d = Phi.shape[1]
        a0 = self._prior_precision(d)
        w = np.zeros(d)
        f = self.neg_log_post(Phi, y, w, a0)
        for it in range(self.max_iter):
            p = sigmod(Phi @ w)
            grad = Phi.T @ (p - y) + a0 * w
            H = (Phi * (p * (1 - p))[:, None]).T @ Phi + np.diag(a0)
            step = np.linalg.solve(H, grad)
            t = 1.0                                   # backtracking line search
            while True:
                w_new = w - t * step
                f_new = self.neg_log_post(Phi, y, w_new, a0)
                if f_new <= f or t < 1e-10:
                    break
                t *= 0.5
            converged = np.max(np.abs(w_new - w)) < self.tol
            w, f = w_new, f_new
            if converged:
                break
        p = sigmod(Phi @ w)
        H = (Phi * (p * (1 - p))[:, None]).T @ Phi + np.diag(a0)
        self.m = w                                    # posterior mean (MAP)
        self.S = np.linalg.inv(H)                     # posterior covariance
        self._H, self._a0, self.n_iter_ = H, a0, it + 1
        self._map_nlp = f
        self.n_features_ = d - 1
        return self

    def decision_function(self, X, return_var=False):
        Phi = self._design(X)
        mu = Phi @ self.m
        if not return_var:
            return mu
        return mu, np.einsum("ij,jk,ik->i", Phi, self.S, Phi)

    def predict_proba(self, X):
        """Posterior predictive P(y=1|x) using MacKay's probit approximation:
        sigmoid(mu / sqrt(1 + pi*var/8)). Uncertain inputs get pulled toward 0.5."""
        mu, var = self.decision_function(X, return_var=True)
        return sigmod(mu / np.sqrt(1.0 + np.pi * var / 8.0))

    def predict_proba_mc(self, X, n_samples=500):
        """Monte Carlo posterior predictive, for checking the probit approximation."""
        W = self.rng.multivariate_normal(self.m, self.S, size=n_samples)
        return sigmod(self._design(X) @ W.T).mean(axis=1)

    def sample_weights(self, n=2000):
        return self.rng.multivariate_normal(self.m, self.S, size=n)

    def log_evidence(self):
        """Laplace approximation to log p(y | alpha). Use to compare alpha values without touching test data."""
        d = len(self.m)
        _, logdet_H = np.linalg.slogdet(self._H)
        log_prior_norm = 0.5 * np.sum(np.log(self._a0)) - 0.5 * d * np.log(2 * np.pi)
        return -self._map_nlp + log_prior_norm + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdet_H

    def summary(self, feature_names, z=1.96):
        """Per-feature posterior mean, sd, 95% credible interval, odds ratio (+CI), P(weight > 0)."""
        from math import erf, sqrt
        names = ["Intercept"] + list(feature_names)
        sd = np.sqrt(np.diag(self.S))
        rows = []
        for n, mu, s in zip(names, self.m, sd):
            lo, hi = mu - z * s, mu + z * s
            p_pos = 0.5 * (1 + erf(mu / (s * sqrt(2))))
            rows.append((n, mu, s, lo, hi, np.exp(mu), np.exp(lo), np.exp(hi), p_pos))
        return rows


def print_summary(rows):
    print(f"{'feature':24s}{'mean':>8s}{'sd':>8s}{'lo95':>8s}{'hi95':>8s}{'OR':>7s}{'OR lo':>7s}{'OR hi':>7s}{'P(w>0)':>8s}")
    for r in sorted(rows[1:], key=lambda r: -abs(r[1])):
        print(f"{r[0]:24s}" + "".join(f"{v:8.3f}" for v in r[1:5]) + "".join(f"{v:7.2f}" for v in r[5:8]) + f"{r[8]:8.3f}")