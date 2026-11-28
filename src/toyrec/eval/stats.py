"""Bootstrap confidence intervals and paired significance tests over queries."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x, n: int = 10000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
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
