"""Primary analysis of adjustment: local patients are drawn without replacement and every method is scored
on the other patients of the same hospital group."""

import numpy as np
import pandas as pd

from safeadjust.config import ATRX_LOSS, SITES, results_file
from safeadjust.rule import sigmoid
from safeadjust.shared_models import MAIN_MODELS, group_sizes, shared_models
from safeadjust.stats import compare, patient_samples

DRAWS = 60
Q1, Q0 = ATRX_LOSS[1], ATRX_LOSS[0]
COMPARISONS = [
    ("counted 1.0", "none"),
    ("left out 1.0", "counted 1.0"),
    ("counted 1.0", "rate only"),
    ("left out 0.25", "none"),
    ("left out 0.5", "none"),
    ("left out 0.75", "none"),
    ("left out 1.0", "none"),
    ("left out 0.25", "counted 1.0"),
    ("left out 0.5", "counted 1.0"),
    ("left out 0.75", "counted 1.0"),
    ("shrinkage", "counted 1.0"),
    ("two parameters", "counted 1.0"),
    ("temperature", "counted 1.0"),
    ("imputation 1.0", "counted 1.0"),
    ("testing-rule correction 1.0", "counted 1.0"),
    ("inverse probability 0.5", "counted 1.0"),
    ("inverse probability 0.75", "counted 1.0"),
    ("rate only", "none"),
]


def recalibrate(z, y, kind):
    """Penalized intercept and slope by Newton steps."""
    slope, intercept = 1.0, 0.0
    for _ in range(25):
        p = sigmoid(intercept + slope * z)
        w = np.maximum(p * (1 - p), 1e-6)
        g_intercept, g_slope = (y - p).sum(), ((y - p) * z).sum()
        if kind == "shrinkage":
            intercept += (g_intercept - intercept) / (w.sum() + 1)
        elif kind == "temperature":
            slope += np.clip((g_slope - (slope - 1)) / ((w * z * z).sum() + 1), -1, 1)
        else:
            hessian = np.array([[w.sum() + 1 / 6.25, (w * z).sum()], [(w * z).sum(), (w * z * z).sum() + 1]])
            step = np.linalg.solve(hessian, [g_intercept - intercept / 6.25, g_slope - (slope - 1)])
            intercept += np.clip(step[0], -2, 2)
            slope += np.clip(step[1], -1, 1)
    return intercept, slope


def adjusted_predictions(m, chosen, lost, u):
    """Predictions for all patients of the group under each method.

    The number in a method name is the share of patients with ATRX loss who stay untested.
    """
    n, y = len(chosen), m.y[chosen]
    out = {"none": sigmoid(m.raw)}
    for share in (0.25, 0.5, 0.75, 1.0):
        untested = lost & (u < share)
        c, tested = (y * ~untested).sum(), (~untested).sum()
        rate_tested = (c + 0.5) / (tested + 1)
        out[f"left out {share}"] = m.adjusted(rate_tested)
        out[f"counted {share}"] = m.adjusted((c + 0.5) / (n + 1))
        odds = (1 - share * Q1) / (1 - share * Q0)
        out[f"testing-rule correction {share}"] = m.adjusted(rate_tested / (rate_tested + (1 - rate_tested) * odds))
        if share < 1:
            w = np.where(lost, 1 / (1 - share), 1.0) * ~untested
            out[f"inverse probability {share}"] = m.adjusted(((w * y).sum() + 0.5) / (w.sum() + 1))
        rate = 0.3
        for _ in range(50):
            positive = rate * share * Q1 / (rate * share * Q1 + (1 - rate) * share * Q0)
            rate = (c + 0.5 + untested.sum() * positive) / (n + 1)
        out[f"imputation {share}"] = m.adjusted(rate)
    out["rate only"] = np.full(len(m.y), (c + 0.5) / (n + 1))
    labels = (y * ~untested).astype(float)
    for kind in ("shrinkage", "temperature", "two parameters"):
        intercept, slope = recalibrate(m.raw[chosen], labels, kind)
        out[kind] = sigmoid(intercept + slope * m.raw)
    return out


def run(models):
    rows, squared = [], {}
    for m in models:
        size = len(m.y)
        for n in (20, 40):
            rng = np.random.default_rng([77, m.seed, m.fold, SITES.index(m.site), n])
            for _ in range(DRAWS):
                chosen = rng.permutation(size)[:n]
                others = np.ones(size, bool)
                others[chosen] = False
                lost = m.atrx_loss(chosen, rng)
                predictions = adjusted_predictions(m, chosen, lost, rng.random(n))
                start = error_start = None
                for method, p in predictions.items():
                    error = 100 * abs(p[others].mean() - m.y[others].mean())
                    q = (p - m.y) ** 2
                    if method == "none":
                        error_start, start = error, q[others].mean()
                    rows.append(
                        (
                            m.model,
                            m.site,
                            n,
                            method,
                            error,
                            q[others].mean(),
                            error > error_start + 1e-9,
                            q[others].mean() > start + 1e-12,
                        )
                    )
                    total = squared.setdefault((m.model, m.site, n, method), np.zeros((2, size)))
                    total += np.where(others, [q, np.ones(size)], 0)
    table = pd.DataFrame(
        rows, columns=["model", "site", "n", "method", "error", "Brier", "error_larger", "Brier_larger"]
    )
    return table, {k: v[0] / v[1] for k, v in squared.items()}


if __name__ == "__main__":
    models = shared_models()
    table, brier = run(models)
    summary = table.groupby(["n", "method", "site"])[["error", "Brier", "error_larger", "Brier_larger"]].mean()
    summary.reset_index().to_csv(results_file("adjust_glioma.csv"), index=False)
    table.groupby(["model", "site", "n", "method"])[["error", "Brier"]].mean().reset_index().to_csv(
        results_file("adjust_glioma_by_model.csv"), index=False
    )
    samples, rows = patient_samples(np.random.default_rng(11), group_sizes(models)), []
    for n in (20, 40):
        for first, second in COMPARISONS:
            values = [{s: np.mean([brier[m, s, n, k] for m in MAIN_MODELS], 0) for s in SITES} for k in (first, second)]
            rows.append(dict(n=n, first=first, second=second, **compare(*values, samples)))
    pd.DataFrame(rows).to_csv(results_file("adjust_glioma_comparisons.csv"), index=False)
    print(summary.loc[20].error.unstack()[SITES].round(1))
