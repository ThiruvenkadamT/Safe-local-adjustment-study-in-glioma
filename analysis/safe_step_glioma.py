"""Safe step in glioma under six testing rules, with and without recorded reasons for a missing result."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from safeadjust.config import SITES, results_file
from safeadjust.rule import rate_interval, safe_step, sigmoid
from safeadjust.shared_models import MAIN_MODELS, group_sizes, patients, shared_models
from safeadjust.stats import compare, interval, patient_samples

RULES = ["ATRX loss", "Grade 4", "Younger than 40", "Clinical impression", "Joint rule", "Strong impression"]
DRAWS = 30
COMPARISONS = [
    ("safe step, reasons 0.9", "none"),
    ("safe step, reasons 0.9", "counted"),
    ("safe step, reasons 0.9", "left out"),
    ("safe step, reasons 0.9", "conditional, reasons"),
    ("safe step, no reasons 0.9", "none"),
    ("safe step, no reasons 0.9", "left out"),
    ("conditional, no reasons", "none"),
]


def log_loss(p, y):
    return -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1))


def untested_patients(rule, y, lost, grade4, young, u):
    """Who stays untested among the local patients."""
    return {
        "ATRX loss": lost,
        "Grade 4": grade4,
        "Younger than 40": young & (u < 0.5),
        "Clinical impression": u < np.where(y == 1, 0.2, 0.6),
        "Joint rule": lost | grade4 | (young & (u < 0.5)),
        "Strong impression": u < np.where(y == 1, 0.1, 0.9),
    }[rule]


def run_model(m, info):
    y, raw, size, rows, squared, steps = m.y, sigmoid(m.raw), len(m.y), [], {}, {}
    grade4, young, average = info.grade.fillna(3).values == 4, info.age.values < 40, raw.mean()
    loss_start = log_loss(raw, y)

    def safe(c, u, n, alpha):
        if (c, u, n, alpha) not in steps:
            steps[c, u, n, alpha] = safe_step(m.raw, c, u, n, alpha)
        d = steps[c, u, n, alpha]
        return raw if d == 0 else sigmoid(m.raw + d)

    for n in (20, 40, 60, 80):
        if n > size - 30 and n > 40:
            continue
        rng = np.random.default_rng([78, m.seed, m.fold, SITES.index(m.site), n])
        for _ in range(DRAWS):
            i = rng.permutation(size)[:n]
            others = np.ones(size, bool)
            others[i] = False
            lost, u = m.atrx_loss(i, rng), rng.random(n)
            error_start = 100 * abs(raw[others].mean() - y[others].mean())
            for rule in RULES:
                hidden = untested_patients(rule, y[i], lost, grade4[i], young[i], u)
                c, tested = int((y[i] * ~hidden).sum()), int((~hidden).sum())
                known = int((hidden & (lost | grade4[i])).sum())  # the reason proves an intact tumor
                options = {
                    "none": raw,
                    "left out": m.adjusted((c + 0.5) / (tested + 1)),
                    "counted": m.adjusted((c + 0.5) / (n + 1)),
                    "reasons counted": m.adjusted((c + 0.5) / (tested + known + 1)),
                }
                for name, total in (("conditional, reasons", tested + known), ("conditional, no reasons", tested)):
                    low, high = rate_interval(c, 0, total) if total else (0, 1)
                    options[name] = raw if low <= average <= high else m.adjusted((c + 0.5) / (total + 1))
                for level in (0.5, 0.8, 0.9, 0.95) if rule == "ATRX loss" else (0.9,):
                    alpha = round(1 - level, 2)
                    options[f"safe step, no reasons {level}"] = safe(c, n - tested, n, alpha)
                    options[f"safe step, reasons {level}"] = safe(c, n - tested - known, n, alpha)
                for name, p in options.items():
                    error, q, loss = 100 * abs(p[others].mean() - y[others].mean()), (p - y) ** 2, log_loss(p, y)
                    rows.append(
                        (
                            m.model,
                            m.site,
                            n,
                            rule,
                            name,
                            error,
                            q[others].mean(),
                            p is raw,
                            error > error_start + 1e-9,
                            100 * abs(p.mean() - y.mean()) > 100 * abs(average - y.mean()) + 1e-4,
                            loss[others].mean() > loss_start[others].mean() + 1e-9,
                            loss.mean() > loss_start.mean() + 1e-6,
                            q[others].mean() > ((raw - y)[others] ** 2).mean() + 1e-12,
                        )
                    )
                    if rule == "ATRX loss":
                        total = squared.setdefault((m.model, m.site, n, name), np.zeros((2, size)))
                        total += np.where(others, [q, np.ones(size)], 0)
    return rows, squared


COLUMNS = [
    "model",
    "site",
    "n",
    "rule",
    "method",
    "error",
    "Brier",
    "unchanged",
    "error_larger",
    "error_larger_group",
    "loss_larger",
    "loss_larger_group",
    "Brier_larger",
]


def subgroup_brier(brier, info):
    rng, rows = np.random.default_rng(3), []
    names = {
        "none": "none",
        "counted": "counted",
        "safe": "safe step, reasons 0.9",
        "safe_no_reasons": "safe step, no reasons 0.9",
    }
    for site in SITES:
        d = info[info.site == site]
        grade4, young = (d.grade.fillna(3) == 4).values, (d.age < 40).values
        groups = {
            "All": np.ones(len(d), bool),
            "Grade 2 or 3": ~grade4,
            "Grade 4": grade4,
            "Age below 40": young,
            "Age 40 or above": ~young,
        }
        for label, mask in groups.items():
            n = mask.sum()
            b = {k: np.nanmean([brier[m, site, 20, v] for m in MAIN_MODELS], 0)[mask] for k, v in names.items()}
            sample = rng.integers(0, n, (4000, n))
            row = dict(
                site=site, group=label, n=n, codeleted=d.y.values[mask].sum(), **{k: v.mean() for k, v in b.items()}
            )
            for k in ("safe", "counted"):
                change = b[k] - b["none"]
                low, high = interval(change[sample].mean(1))
                row |= {f"{k}_change": change.mean(), f"{k}_low": low, f"{k}_high": high}
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    info, models = patients(), shared_models()
    done = Parallel(-1)(delayed(run_model)(m, info[info.site == m.site]) for m in models)
    table = pd.DataFrame([r for d in done for r in d[0]], columns=COLUMNS)
    values = COLUMNS[5:]
    summary = table.groupby(["rule", "n", "method", "site"])[values].mean().reset_index()
    summary.to_csv(results_file("safe_step_glioma.csv"), index=False)
    sums = {}
    for _, squared in done:
        for k, v in squared.items():
            sums[k] = sums.get(k, 0) + v
    with np.errstate(invalid="ignore"):
        brier = {k: v[0] / v[1] for k, v in sums.items()}
    samples, rows = patient_samples(np.random.default_rng(12), group_sizes(models)), []
    for n in (20, 40):
        for first, second in COMPARISONS:
            pair = [
                {s: np.nanmean([brier[m, s, n, k] for m in MAIN_MODELS], 0) for s in SITES} for k in (first, second)
            ]
            rows.append(dict(n=n, first=first, second=second, **compare(*pair, samples)))
    pd.DataFrame(rows).to_csv(results_file("safe_step_glioma_comparisons.csv"), index=False)
    subgroup_brier(brier, info).to_csv(results_file("safe_step_glioma_subgroups.csv"), index=False)
    show = summary[
        (summary.n == 20)
        & summary.method.isin(["left out", "counted", "conditional, no reasons", "safe step, no reasons 0.9"])
    ]
    print("Share of samples with a larger error, 20 patients (largest over hospital groups)")
    print(show.groupby(["rule", "method"]).error_larger.max().unstack().loc[RULES].round(3).to_string())
