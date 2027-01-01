"""Secondary analysis: local patients are drawn from the whole hospital group and the adjusted models are
scored on the whole group. Includes the Bayesian methods, methods without patient status, net benefit,
incomplete testing, and the value of the images beyond the local rate."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import beta

from safeadjust.config import ATRX_LOSS, SITES, results_file
from safeadjust.rule import sigmoid
from safeadjust.shared_models import (
    FINE_SHIFTS,
    MAIN_MODELS,
    SHIFTS,
    fast_shift,
    log_sigmoid,
    normal_density,
    shared_models,
    softmax,
)
from safeadjust.stats import interval, net_benefit

DRAWS = 200
Q1, Q0 = ATRX_LOSS[1], ATRX_LOSS[0]
WEAK_PRIOR = np.log(normal_density(SHIFTS, 0, 2.5) / normal_density(SHIFTS, 0, 2.5).sum())
THRESHOLDS = np.round(np.arange(0.10, 0.501, 0.05), 2)
SHARES = (0, 0.25, 0.5, 0.75, 1.0)
OTHER_ATRX_RATES = {"published": None, "55% and 10%": {1: 0.10, 0: 0.55}, "85% and 1%": {1: 0.01, 0: 0.85}}


def error_and_brier(p, y):
    """Mean error of the average prediction (points) and mean Brier score over draws."""
    return dict(error=np.abs(100 * (p.mean(-1) - y.mean())).mean(), Brier=((p - y) ** 2).mean())


def em_rate(z, start, steps=500):
    """Local rate from scores without status (expectation maximization)."""
    rate, base = start, np.log(start / (1 - start))
    for _ in range(steps):
        rate = np.clip(sigmoid(z - base + np.log(rate / (1 - rate))).mean(), 1e-3, 1 - 1e-3)
    return rate


def confusion_matrix_rate(m, raw):
    """Local rate from the sensitivity and false-positive rate at the training hospitals."""
    t, p = m.training, sigmoid(m.training.logit)
    cut = t.y.mean()
    sensitivity, false_positive = (p[t.y == 1] > cut).mean(), (p[t.y == 0] > cut).mean()
    return np.clip(((raw > cut).mean() - false_positive) / max(sensitivity - false_positive, 1e-6), 0.01, 0.99)


def bayesian_methods(m):
    """Shift estimated from the scores and status of the local patients, by number of patients."""
    y, z = m.y, m.z
    grid = z[:, None] + SHIFTS[None]
    codeleted, intact, p = log_sigmoid(grid), log_sigmoid(-grid), sigmoid(grid)
    known = np.where(y[:, None] == 1, codeleted, intact)
    mixed = np.logaddexp(codeleted + np.log(Q1), intact + np.log(Q0))  # untested after ATRX loss
    rng, rows = np.random.default_rng([m.seed, m.fold, SITES.index(m.site)]), []
    start = em_rate(z + m.training_shift, m.training_rate)
    fixed = {
        "none": sigmoid(m.raw),
        "pooled prior only": sigmoid(grid) @ np.exp(m.prior),
        "EM estimate": sigmoid(z + fast_shift(z, start)),
    }
    for name, q in fixed.items():
        rows.append(dict(method=name, n=0, **error_and_brier(q[None], y)))
    numbers = (10, 20, 30, 50)
    for n in numbers:  # the same random numbers also gave results with complete testing, which are not used
        rng.integers(0, len(y), (DRAWS, n))
    for n in numbers:
        i = rng.integers(0, len(y), (DRAWS, n))
        lost = m.atrx_loss(i, rng)
        o, c, tested = lost[..., None], (y[i] * ~lost).sum(1), (~lost).sum(1)
        modeled = np.where(o, mixed[i], known[i]).sum(1)
        left_out, as_intact = np.where(o, 0, known[i]).sum(1), np.where(o, intact[i], known[i]).sum(1)
        options = {
            "local rate": m.adjusted((c + 0.5) / (n + 1)),
            "local rate, untested left out": m.adjusted((c + 0.5) / (tested + 1)),
        }
        for name, log_density in {
            "Bayesian, selection modeled": WEAK_PRIOR + modeled,
            "Bayesian, untested left out": WEAK_PRIOR + left_out,
            "pooled, selection modeled": m.prior + modeled,
            "pooled, untested as intact": m.prior + as_intact,
            "pooled, untested left out": m.prior + left_out,
        }.items():
            options[name] = softmax(log_density) @ p.T
        rows += [dict(method=name, n=n, **error_and_brier(q, y)) for name, q in options.items()]
    return [dict(model=m.model, site=m.site, **r) for r in rows]


def platt(raw, chosen, labels):
    """Two-parameter recalibration with smoothed targets, by grid search."""
    slopes, intercepts = np.linspace(0.05, 3, 40), np.linspace(-8, 8, 81)
    grid = slopes[:, None, None] * raw[None, :, None] + intercepts[None, None]
    positive, negative, n = log_sigmoid(grid), log_sigmoid(-grid), len(chosen[0])
    out = []
    for i, y in zip(chosen, labels):
        k = y.sum()
        target = np.where(y == 1, (k + 1) / (k + 2), 1 / (n - k + 2))[None, :, None]
        fit = (target * positive[:, i] + (1 - target) * negative[:, i]).sum(1)
        a, b = np.unravel_index(fit.argmax(), fit.shape)
        out.append(sigmoid(slopes[a] * raw + intercepts[b]))
    return np.array(out)


def further_methods(m):
    """Methods without patient status, recalibration, conditional shift, and net benefit."""
    y, raw = m.y, sigmoid(m.raw)
    rng, rows, benefit = np.random.default_rng([21, m.seed, m.fold, SITES.index(m.site)]), [], []

    def add(name, n, p):
        rows.append(dict(model=m.model, site=m.site, method=name, n=n, **error_and_brier(p, y)))

    def add_benefit(name, p):
        benefit.extend(
            dict(model=m.model, site=m.site, method=name, threshold=t, net_benefit=net_benefit(p, y, t))
            for t in THRESHOLDS
        )

    add("none", 0, raw[None])
    add("confusion-matrix estimate", 0, m.adjusted(np.array([confusion_matrix_rate(m, raw)])))
    add_benefit("none", raw[None])
    add_benefit("treat all as codeleted", np.ones((1, len(y))))
    for n in (20, 50):
        i = rng.integers(0, len(y), (DRAWS, n))
        lost = m.atrx_loss(i, rng)
        labels = y[i] * ~lost
        c, tested = labels.sum(1), (~lost).sum(1)
        shifted, left_out = m.adjusted((c + 0.5) / (n + 1)), m.adjusted((c + 0.5) / (tested + 1))
        low, high = beta.ppf(0.05, c + 0.5, n - c + 0.5), beta.ppf(0.95, c + 0.5, n - c + 0.5)
        outside = (raw.mean() < low) | (raw.mean() > high)
        add("local rate", n, shifted)
        add("local rate, untested left out", n, left_out)
        add("conditional shift", n, np.where(outside[:, None], shifted, raw[None]))
        add("two-parameter recalibration", n, platt(m.raw, i, labels))
        if n == 20:
            add_benefit("local rate", shifted)
            add_benefit("local rate, untested left out", left_out)
    return rows, benefit


def incomplete_testing(m):
    """Part of the patients with ATRX loss is tested, and other patients are untested for unrelated reasons."""
    y, rows = m.y, []
    for n in (20, 50):
        rng = np.random.default_rng([31, m.seed, m.fold, SITES.index(m.site), n])
        i = rng.integers(0, len(y), (DRAWS, n))
        lost = m.atrx_loss(i, rng)
        u, w = rng.random(lost.shape), rng.random(lost.shape)

        def add(name, share, missing, total, n=n, i=i):
            p = m.adjusted(((y[i] * ~missing).sum(1) + 0.5) / (total + 1))
            rows.append(dict(model=m.model, site=m.site, n=n, method=name, share=share, **error_and_brier(p, y)))

        for share in SHARES:
            missing = lost & (u < share)
            add("untested left out", share, missing, (~missing).sum(1))
        for share in (0, 0.1, 0.2, 0.3):
            missing, unrelated = lost | (w < share), (~lost & (w < share)).sum(1)
            add("unrelated missing, all counted", share, missing, n)
            add("unrelated missing, those left out", share, missing, n - unrelated)
    return rows


def testing_rule_correction(m):
    """The rate among tested patients is corrected with the published ATRX rates, also when these are wrong."""
    rng, rows = np.random.default_rng([11, m.seed, m.fold, SITES.index(m.site)]), []
    for label, rates in OTHER_ATRX_RATES.items():
        for n in (10, 20, 30, 50) if rates is None else (20,):
            i = rng.integers(0, len(m.y), (DRAWS, n))
            lost = m.atrx_loss(i, rng, rates)
            c, tested = (m.y[i] * ~lost).sum(1), (~lost).sum(1)
            among_tested = (c + 0.5) / (tested + 1)
            corrected = among_tested / (among_tested + (1 - among_tested) * (1 - Q1) / (1 - Q0))
            for name, rate in (
                ("local rate", (c + 0.5) / (n + 1)),
                ("untested left out", among_tested),
                ("testing-rule correction", corrected),
            ):
                rows.append(
                    dict(
                        model=m.model,
                        site=m.site,
                        ATRX_rates=label,
                        n=n,
                        method=name,
                        **error_and_brier(m.adjusted(rate), m.y),
                    )
                )
    return rows


def gain_from_images(models, name, draws=300, repeats=5, n=20):
    """Brier score of the shifted model minus the score of the local rate for every patient."""
    rng, boot, points = np.random.default_rng(4), np.zeros((draws, 3)), {}

    def difference(m, population, size):
        y, z = m.y[population], m.z[population]
        i = rng.integers(0, len(y), (size, n))
        lost = m.lost[population][i] if m.lost is not None else rng.random((size, n)) < np.where(y[i] == 1, Q1, Q0)
        rate = ((y[i] * ~lost).sum(1) + 0.5) / (n + 1)
        by_shift = sigmoid(z[:, None] + FINE_SHIFTS[None]).mean(0)
        p = sigmoid(z[None] + np.interp(rate, by_shift, FINE_SHIFTS)[:, None])
        return (((p - y) ** 2).mean(1) - ((rate[:, None] - y) ** 2).mean(1)).mean()

    for j, site in enumerate(SITES):
        same = [m for m in models if (m.model, m.site) == (name, site)]
        size = len(same[0].y)
        points[site] = np.mean([difference(m, np.arange(size), 200) for m in same])
        for b in range(draws):
            population = rng.integers(0, size, size)
            boot[b, j] = np.mean([difference(m, population, repeats) for m in same])
    low, high = interval(boot.mean(1))
    return dict(model=name, difference=np.mean(list(points.values())), low=low, high=high, **points)


def write(rows, name, keys):
    table = pd.DataFrame(rows).groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    table.to_csv(results_file(f"secondary_{name}.csv"), index=False)
    return table


if __name__ == "__main__":
    models = shared_models()
    bayes = [r for rows in Parallel(-1)(delayed(bayesian_methods)(m) for m in models) for r in rows]
    table = write(bayes, "by_number_of_patients", ["model", "site", "method", "n"])
    further = Parallel(-1)(delayed(further_methods)(m) for m in models)
    write([r for a, _ in further for r in a], "further_methods", ["model", "site", "method", "n"])
    write([r for _, b in further for r in b], "net_benefit", ["model", "site", "method", "threshold"])
    incomplete = [r for rows in Parallel(-1)(delayed(incomplete_testing)(m) for m in models) for r in rows]
    write(incomplete, "incomplete_testing", ["model", "site", "method", "n", "share"])
    correction = [r for rows in Parallel(-1)(delayed(testing_rule_correction)(m) for m in models) for r in rows]
    write(correction, "testing_rule_correction", ["model", "site", "ATRX_rates", "method", "n"])
    gain = Parallel(-1)(delayed(gain_from_images)(models, name) for name in MAIN_MODELS)
    pd.DataFrame(gain).to_csv(results_file("secondary_gain_from_images.csv"), index=False)
    print("Typical error (points), mean over models and hospital groups")
    print(table.pivot_table(index="method", columns="n", values="error", sort=False).round(1).to_string())
