"""Bootstrap confidence intervals and paired significance tests over queries."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x, n: int = 10000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_ci_clustered(x, groups, n: int = 10000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Mean of x with a cluster bootstrap over groups (e.g. queries): resample whole groups, keep the row-level mean.
    Used for per-explanation metrics, where the ~3 explanations of one query are correlated (code review C7)."""
    x = np.asarray(x, float)
    groups = np.asarray(groups)
    keys, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=x, minlength=len(keys))
    cnts = np.bincount(inv, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_test(a, b, n: int = 10000, seed: int = 42) -> dict:
    """Paired bootstrap on the mean difference (b - a) plus Wilcoxon signed-rank p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    mean, lo, hi = bootstrap_ci(d, n=n, seed=seed)
    try:
        p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"diff": mean, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p}


def mcnemar(a, b) -> dict:
    """Exact (binomial) McNemar test on paired binary outcomes, e.g. per-request field correctness of two readers."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    b_only, a_only = int((~a & b).sum()), int((a & ~b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(a_only, b_only), n, 0.5)))
    return {"a_only": a_only, "b_only": b_only, "p": p}


def holm(pvals) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1), in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return [float(v) for v in adj]


def holm_alphas(pvals, alpha: float = 0.05) -> list[float]:
    """Per-test significance levels of Holm's step-down procedure, in the input order: the test with the k-th smallest
    p-value (k = 0, 1, ...) is judged at alpha / (m - k); a CI at that level matches the corrected test."""
    p = np.asarray(pvals, float)
    m = len(p)
    out = np.empty(m)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        out[i] = alpha / (m - rank)
    return [float(v) for v in out]
