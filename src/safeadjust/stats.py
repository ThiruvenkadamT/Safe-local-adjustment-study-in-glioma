"""Bootstrap intervals and scores used by all analyses."""

import numpy as np
from scipy.stats import norm, rankdata

PERCENTILES = [2.5, 97.5]


def auc(y, score):
    ranks, positive = rankdata(score), y.sum()
    return (ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * (len(y) - positive))


def both_classes(y):
    return 0 < y.sum() < len(y)


def auc_or_nan(y, score):
    return auc(y, score) if both_classes(y) else np.nan


def interval(values):
    return np.nanpercentile(values, PERCENTILES)


def net_benefit(p, y, threshold):
    """Mean net benefit over the rows of p (one row for each adjusted model)."""
    act = p >= threshold
    weight = threshold / (1 - threshold)
    return ((act & (y == 1)).mean(-1) - (act & (y == 0)).mean(-1) * weight).mean()


def compare(first, second, samples, error_from_interval=False):
    """Difference in a per-patient score, averaged over hospital groups.

    first, second: {site: values for each patient}; samples: {site: bootstrap rows of patients}.
    The P value uses a normal approximation. The bootstrap standard error is the standard deviation
    of the bootstrap values, or the width of the 95% interval divided by 3.92.
    """
    each, boot = [], []
    for site, rows in samples.items():
        d = first[site] - second[site]
        each.append(np.nanmean(d))
        boot.append(np.nanmean(d[rows], 1))
    total, average = np.mean(boot, 0), np.mean(each)
    low, high = np.percentile(total, PERCENTILES)
    error = (high - low) / 3.92 if error_from_interval else total.std()
    out = dict(difference=average, low=low, high=high, p=2 * norm.sf(abs(average) / error))
    return out | dict(zip(samples, each))


def patient_samples(rng, sizes, draws=4000):
    return {site: rng.integers(0, n, (draws, n)) for site, n in sizes.items()}


def holm(p):
    p = np.asarray(p, float)
    order, out, largest = np.argsort(p), np.zeros(len(p)), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - rank) * p[i]))
        out[i] = largest
    return out
