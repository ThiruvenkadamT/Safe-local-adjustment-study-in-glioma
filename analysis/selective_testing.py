"""Bias of the local rate when testing depends on known facts, planning values, chance of a worse average
prediction, and coverage of intervals. Uses patient facts only; no model is needed."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from safeadjust.config import ATRX_LOSS, SITES, results_file
from safeadjust.shared_models import patients
from safeadjust.stats import PERCENTILES

Q1, Q0 = ATRX_LOSS[1], ATRX_LOSS[0]
REASONS = ["ATRX loss", "Grade 4", "Younger than 40", "Clinical suspicion", "ATRX loss, grade 4 or younger than 40"]


def rate_among_tested(rate):
    return rate * (1 - Q1) / (rate * (1 - Q1) + (1 - rate) * (1 - Q0))


def expected_error(rate, n):
    """Exact mean error (points) of the local rate when every patient is counted."""
    c = np.arange(n + 1)
    return 100 * (binom.pmf(c, n, rate * (1 - Q1)) * np.abs((c + 0.5) / (n + 1) - rate)).sum()


def error_percentile(rate, n, share):
    c = np.arange(n + 1)
    weight, error = binom.pmf(c, n, rate * (1 - Q1)), 100 * abs((c + 0.5) / (n + 1) - rate)
    order = error.argsort()
    return error[order][np.searchsorted(weight[order].cumsum(), share)]


def bias_by_reason(rng, draws=20000, n=20):
    info, rows = patients(), []
    for site in SITES:
        d = info[info.site == site]
        y, age, grade = d.y.values, d.age.values, d.grade.fillna(3).astype(int).values
        real = (d.atrx_lost == 1).to_numpy(bool, na_value=False) if site == "TCGA" else None
        for reason in REASONS:
            values = []
            for _ in range(draws):
                i = rng.permutation(len(y))[:n]
                yi, rate = y[i], y.mean()
                lost = real[i] if real is not None else rng.random(n) < np.where(yi == 1, Q1, Q0)
                u = rng.random(n)
                young = (age[i] < 40) & (u < 0.5)
                untested = {
                    "ATRX loss": lost,
                    "Grade 4": grade[i] == 4,
                    "Younger than 40": young,
                    "Clinical suspicion": u < np.where(yi == 1, 0.2, 0.6),
                    "ATRX loss, grade 4 or younger than 40": lost | (grade[i] == 4) | young,
                }[reason]
                known = (untested & (lost | (grade[i] == 4))).sum()
                c, m = (yi * ~untested).sum(), (~untested).sum()
                values.append(
                    (
                        untested.mean(),
                        (c + 0.5) / (m + 1) - rate,
                        (c + 0.5) / (n + 1) - rate,
                        (c + 0.5) / (m + known + 1) - rate,
                    )
                )
            v = 100 * np.array(values)
            rows.append(
                dict(
                    reason=reason,
                    site=site,
                    untested=v[:, 0].mean(),
                    bias_left_out=v[:, 1].mean(),
                    bias_counted=v[:, 2].mean(),
                    bias_reasons=v[:, 3].mean(),
                    error_left_out=abs(v[:, 1]).mean(),
                    error_counted=abs(v[:, 2]).mean(),
                    error_reasons=abs(v[:, 3]).mean(),
                )
            )
    return pd.DataFrame(rows)


def interval_coverage(rng, hospitals=4000):
    rates = {"UCSF": 13 / 97, "UTSW": 0.45, "TCGA": 13 / 53}
    methods = [
        "tested only",
        "corrected, fixed rates",
        "corrected, uncertain rates",
        "corrected, wide rates",
        "every patient counted",
    ]
    rows = []
    for truth in ("published", "varied"):
        for n in (20, 50):
            found = []
            for _ in range(hospitals):
                rate = list(rates.values())[rng.integers(3)]
                a1, a0 = (Q1, Q0) if truth == "published" else (rng.uniform(0, 0.10), rng.uniform(0.55, 0.85))
                y = rng.random(n) < rate
                lost = rng.random(n) < np.where(y, a1, a0)
                c, m = (y & ~lost).sum(), (~lost).sum()
                tested = rng.beta(c + 0.5, m - c + 0.5, 800)

                def corrected(x1, x0, tested=tested):
                    return tested / (tested + (1 - tested) * np.exp(np.log((1 - x1) / (1 - x0))))

                options = [
                    tested,
                    corrected(Q1, Q0),
                    corrected(rng.beta(3.5, 166.5, 800), rng.beta(191.5, 77.5, 800)),
                    corrected(rng.uniform(0, 0.10, 800), rng.uniform(0.55, 0.85, 800)),
                ]
                options.append(rng.beta(c + 0.5, n - c + 0.5, 800))
                limits = [np.percentile(o, PERCENTILES) for o in options]
                found.append([v for a, b in limits for v in (a <= rate <= b, 100 * (b - a))])
            mean = np.mean(found, 0)
            rows += [
                dict(ATRX_rates=truth, n=n, method=k, coverage=mean[2 * j], width=mean[2 * j + 1])
                for j, k in enumerate(methods)
            ]
    return pd.DataFrame(rows)


def planning():
    rows = []
    for rate in (0.15, 0.25, 0.35, 0.45):
        row = dict(rate=rate, error_20=expected_error(rate, 20), error_50=expected_error(rate, 50))
        for target in (7.5, 5, 3):
            row[f"patients_for_{target}"] = next(
                n for n in range(1, 3000) if all(expected_error(rate, k) <= target for k in (n, n + 1, n + 2))
            )
        row |= dict(
            error_1_in_10_hospitals_20=error_percentile(rate, 20, 0.9),
            error_1_in_10_hospitals_50=error_percentile(rate, 50, 0.9),
            patients_for_10_in_9_of_10=next(
                n for n in range(5, 2000) if all(error_percentile(rate, k, 0.9) <= 10 for k in range(n, n + 8))
            ),
            bias_if_untested_left_out=100 * (rate_among_tested(rate) - rate),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def chance_of_worse_average():
    """Chance (%) that the local rate is further from the truth than a prediction with the given gap."""
    rows = []
    for n in (20, 30, 50, 75, 100):
        c = np.arange(n + 1)
        for rate in (0.15, 0.25, 0.35, 0.45):
            weight, error = binom.pmf(c, n, rate * (1 - Q1)), abs((c + 0.5) / (n + 1) - rate)
            rows += [
                dict(n=n, rate=rate, gap=100 * gap, chance=100 * weight[error > gap].sum())
                for gap in (0.05, 0.10, 0.15, 0.20)
            ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    bias = bias_by_reason(rng)
    bias.to_csv(results_file("bias_by_reason.csv"), index=False)
    interval_coverage(rng).to_csv(results_file("interval_coverage.csv"), index=False)
    planning().to_csv(results_file("planning.csv"), index=False)
    chance_of_worse_average().to_csv(results_file("chance_of_worse_average.csv"), index=False)
    print(bias.round(1).to_string(index=False))
