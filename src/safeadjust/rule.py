"""Safe-step adjustment of a shared model with a few local patients.

All scores are moved by one shift on the log-odds scale. The shift is limited so that, for every
local rate inside the interval allowed by the local records, neither the error in the average
prediction nor the mean log loss can increase.
"""

import numpy as np
from scipy.stats import beta


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def logit(p):
    return float(np.log(p / (1 - p)))


def mean_log_partition(z):
    """Mean of log(1 + exp(z)). The log loss changes by its difference minus shift times rate."""
    return np.logaddexp(0, z).mean()


def _bisect(f, low, high, steps=60):
    """Root of an increasing crossing: f(low) < 0 <= f(high)."""
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) < 0 else (low, middle)
    return (low + high) / 2


def rate_interval(positive, unknown, n, alpha=0.10):
    """Interval of the local rate when the unknown results can be positive or negative.

    The lower limit counts every unknown result as negative and the upper limit counts every
    unknown result as positive (exact binomial limits at alpha / 2 each).
    """
    low = 0.0 if positive == 0 else beta.ppf(alpha / 2, positive, n - positive + 1)
    most = positive + unknown
    high = 1.0 if most >= n else beta.ppf(1 - alpha / 2, most + 1, n - most)
    return low, high


def shift_to_rate(z, rate):
    """Shift that gives the scores z the average prediction `rate`."""
    return _bisect(lambda d: sigmoid(z + d).mean() - rate, -40.0, 40.0)


def log_loss_limit(z, bound):
    """Largest shift towards `bound` that cannot increase the mean log loss at this rate."""
    start, average = mean_log_partition(z), sigmoid(z).mean()

    def change(d):
        return mean_log_partition(z + d) - start - bound * d

    best = shift_to_rate(z, bound)
    if average > bound:
        return _bisect(lambda d: -change(d), 2 * best - 40, best) if bound > 0 else -40.0
    return _bisect(change, best, 2 * best + 40) if bound < 1 else 40.0


def safe_step(z, positive, unknown, n, alpha=0.10):
    """Shift for the scores z of the local patients.

    positive: local patients with a known positive result
    unknown:  local patients without a result and without a reason that proves a negative result
    n:        all consecutive local patients in the sample
    """
    low, high = rate_interval(positive, unknown, n, alpha)
    average = sigmoid(z).mean()
    if low <= average <= high:
        return 0.0
    if average > high:
        mirror = shift_to_rate(z, 2 * high - average) if 2 * high > average else -40.0
        return max(shift_to_rate(z, (positive + unknown + 0.5) / (n + 1)), mirror, log_loss_limit(z, high))
    mirror = shift_to_rate(z, 2 * low - average) if 2 * low - average < 1 else 40.0
    return min(shift_to_rate(z, (positive + 0.5) / (n + 1)), mirror, log_loss_limit(z, low))


def break_even_share(average, rate, loss_positive, loss_negative):
    """Share of patients with the excluding marker that may stay untested before leaving them
    out is worse than no adjustment. Returns infinity when it never becomes worse."""
    target = rate + abs(average - rate)
    if target >= 1:
        return np.inf
    ratio = (target / (1 - target)) / (rate / (1 - rate))
    if ratio * loss_negative <= loss_positive:
        return np.inf
    return (ratio - 1) / (ratio * loss_negative - loss_positive)
