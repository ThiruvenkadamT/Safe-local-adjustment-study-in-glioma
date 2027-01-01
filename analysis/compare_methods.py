"""Safe step and other ways of adjustment on the same samples, when testing depends on several overlapping facts."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2

from safeadjust.config import SITES, results_file
from safeadjust.rule import safe_step, shift_to_rate, sigmoid
from safeadjust.shared_models import patients, shared_models

RULES = [
    "Strict ATRX",
    "Overlapping reasons",
    "ATRX less specific",
    "Wrongly recorded reasons",
    "Hospital-specific mix",
    "Unrecorded impression",
]
DRAWS = 10
FITTED = ("logistic", "Bayes", "shrinkage", "closed test", "inverse probability", "multiple imputation")


def negative_log_likelihood(intercept, slope, z, y):
    score = intercept + slope * z
    return (np.logaddexp(0, score) - y * score).sum()


def recalibrate(z, y, slope_too=False, penalty_intercept=0.0, penalty_slope=0.0):
    intercept, slope = 0.0, 1.0
    for _ in range(20):
        p = sigmoid(intercept + slope * z)
        w = np.maximum(p * (1 - p), 1e-6)
        g = (y - p).sum() - penalty_intercept * intercept
        if not slope_too:
            intercept += np.clip(g / (w.sum() + penalty_intercept), -2, 2)
            continue
        g_slope = ((y - p) * z).sum() - penalty_slope * (slope - 1)
        cross = (w * z).sum()
        hessian = np.array([[w.sum() + penalty_intercept, cross], [cross, (w * z * z).sum() + penalty_slope]])
        step = np.linalg.solve(hessian + 1e-9 * np.eye(2), [g, g_slope])
        intercept += np.clip(step[0], -2, 2)
        slope += np.clip(step[1], -1, 1)
    return intercept, slope


def add_constant(x):
    return np.c_[np.ones(len(x)), x]


def ridge_logistic(x, y, weight=None):
    x = add_constant(x)
    b, penalty = np.zeros(x.shape[1]), np.eye(x.shape[1])
    penalty[0, 0] = 1e-2
    weight = np.ones(len(y)) if weight is None else weight
    for _ in range(12):
        p = sigmoid(x @ b)
        w = weight * p * (1 - p)
        b += np.linalg.solve((x * w[:, None]).T @ x + penalty, x.T @ (weight * (y - p)) - penalty @ b)
    return b


def choose_untested(rule, rng, y, lost, grade4, young, small):
    """Untested patients, and those whose recorded reason is taken as proof of an intact tumor."""
    n = len(y)
    share = dict(atrx=0.8, grade=0.5, age=0.3, volume=0.2, intact=0.2, codeleted=0.05)
    if rule == "Hospital-specific mix":
        share = dict(zip(share, rng.random(6) * [1, 1, 0.6, 0.5, 0.6, 0.3]))
    if rule == "Strict ATRX":
        return lost.copy(), lost.copy()
    if rule == "Unrecorded impression":
        untested = rng.random(n) < np.where(y == 1, 0.1, 0.9)
        return untested, untested & (lost | grade4)
    untested = lost & (rng.random(n) < share["atrx"])
    untested |= grade4 & (rng.random(n) < share["grade"])
    untested |= young & (rng.random(n) < share["age"])
    untested |= small & (rng.random(n) < share["volume"])
    untested |= rng.random(n) < np.where(y == 1, share["codeleted"], share["intact"])
    known = untested & (lost | grade4)
    if rule == "Wrongly recorded reasons":
        known = known | (untested & (rng.random(n) < 0.2))
    return untested, known


def run_model(m, info):
    y, size, raw = m.y.astype(float), len(m.y), sigmoid(m.raw)
    rate, average, rows, shifts, steps = y.mean(), raw.mean(), [], {}, {}
    grade4, age, volume = info.grade.fillna(3).values == 4, info.age.values, info.log_volume.values
    young, small = age < 40, volume < np.median(volume)
    facts = np.c_[(age - 45) / 12, (volume - volume.mean()) / volume.std()]

    def at_rate(r):
        r = round(float(r), 5)
        if r not in shifts:
            shifts[r] = shift_to_rate(m.raw, r)
        return sigmoid(m.raw + shifts[r])

    def safe(c, u, n):
        if (c, u, n) not in steps:
            steps[c, u, n] = safe_step(m.raw, c, u, n)
        return sigmoid(m.raw + steps[c, u, n])

    def fitted_methods(i, lost, tested, known, c, rng):
        """Methods that need at least two patients with a known status."""
        n, observed = len(i), tested | known
        z, labels = m.raw[i], np.where(tested, y[i], 0.0)
        seen, status = z[observed], labels[observed]
        k = len(seen)
        if k < 2:
            return {name: raw for name in FITTED}
        smooth, out = status * (k - 1) / k + 0.5 / k, {}
        a, b = recalibrate(seen, smooth, True, 1 / 6.25, 1.0)
        out["logistic"] = sigmoid(a + b * m.raw)
        out["Bayes"] = sigmoid(recalibrate(seen, status, penalty_intercept=1.0)[0] + m.raw)
        a, _ = recalibrate(seen, smooth)
        start = negative_log_likelihood(0, 1, seen, status)
        gain = 2 * (start - negative_log_likelihood(a, 1, seen, status))
        out["shrinkage"] = sigmoid(max(0, 1 - 1 / max(gain, 1e-9)) * a + m.raw)
        a2, b2 = recalibrate(seen, smooth, True)
        gain2 = 2 * (start - negative_log_likelihood(a2, b2, seen, status))
        if gain2 < chi2.ppf(0.9, 2):
            out["closed test"] = raw
        elif gain2 - gain > chi2.ppf(0.9, 1):
            out["closed test"] = sigmoid(a2 + b2 * m.raw)
        else:
            out["closed test"] = sigmoid(a + m.raw)
        x = np.c_[lost, grade4[i], facts[i]].astype(float)
        chance = sigmoid(add_constant(x) @ ridge_logistic(x, tested.astype(float)))
        w = np.clip(1 / chance, 1, 20) * tested
        out["inverse probability"] = at_rate(((w * y[i]).sum() + 0.5) / (w.sum() + 1))
        x, rates = np.c_[z, lost, grade4[i]].astype(float), []
        for _ in range(10):
            b = ridge_logistic(x[observed], status, rng.multinomial(k, np.ones(k) / k))
            drawn = (rng.random(n) < sigmoid(add_constant(x) @ b))[~observed].sum()
            rates.append((status.sum() + drawn + 0.5) / (n + 1))
        out["multiple imputation"] = at_rate(np.mean(rates))
        return out

    for n in (20, 40):
        rng = np.random.default_rng([91, m.seed, m.fold, SITES.index(m.site), n])
        for _ in range(DRAWS):
            i = rng.permutation(size)[:n]
            others = np.ones(size, bool)
            others[i] = False
            real_loss = m.atrx_loss(i, rng)
            error_start, brier_start = 100 * abs(raw[others].mean() - y[others].mean()), ((raw - y)[others] ** 2).mean()
            for rule in RULES:
                lost = real_loss | ((y[i] == 1) & (rng.random(n) < 0.10)) if rule == "ATRX less specific" else real_loss
                untested, known = choose_untested(rule, rng, y[i], lost, grade4[i], young[i], small[i])
                tested = ~untested
                c, t, k = int(y[i][tested].sum()), int(tested.sum()), int(known.sum())
                options = {
                    "none": raw,
                    "shift, tested only": at_rate((c + 0.5) / (t + 1)),
                    "shift, all counted": at_rate((c + 0.5) / (n + 1)),
                    "shift, reasons counted": at_rate((c + 0.5) / (t + k + 1)),
                }
                options |= fitted_methods(i, lost, tested, known, c, rng)
                options |= {
                    "middle of the bounds": at_rate((c + (n - t - k) / 2 + 0.5) / (n + 1)),
                    "safe step, reasons": safe(c, n - t - k, n),
                    "safe step, no reasons": safe(c, n - t, n),
                }
                for name, p in options.items():
                    error, brier = 100 * abs(p[others].mean() - y[others].mean()), ((p - y)[others] ** 2).mean()
                    rows.append(
                        (
                            m.model,
                            m.site,
                            n,
                            rule,
                            name,
                            error,
                            brier,
                            error > error_start + 1e-9,
                            100 * abs(p.mean() - rate) > 100 * abs(average - rate) + 1e-4,
                            brier > brier_start + 1e-12,
                            error < error_start - 1,
                        )
                    )
    return rows


COLUMNS = [
    "model",
    "site",
    "n",
    "rule",
    "method",
    "error",
    "Brier",
    "error_larger",
    "error_larger_group",
    "Brier_larger",
    "error_smaller_by_1",
]

if __name__ == "__main__":
    info = patients()
    done = Parallel(-1)(delayed(run_model)(m, info[info.site == m.site]) for m in shared_models())
    table = pd.DataFrame([r for d in done for r in d], columns=COLUMNS)
    harm = ["error_larger", "error_larger_group", "Brier_larger"]
    cells = table.groupby(["n", "method", "rule", "site"])[COLUMNS[5:]].mean()
    cells.reset_index().to_csv(results_file("compare_methods_by_rule.csv"), index=False)
    summary = table.groupby(["n", "method"])[COLUMNS[5:]].mean()
    summary = summary.join(cells[harm].groupby(["n", "method"]).max().add_suffix("_worst_case"))
    summary.reset_index().to_csv(results_file("compare_methods.csv"), index=False)
    print(summary[["error", "Brier", "error_larger", "error_larger_worst_case"]].round(3).to_string())
