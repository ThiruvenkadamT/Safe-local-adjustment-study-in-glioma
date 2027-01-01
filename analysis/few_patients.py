"""Uses of the same 20 or 40 local patients: shift, fine-tuning, training on the local patients only.
Scored on the other patients of the hospital group."""

import numpy as np
import pandas as pd

from safeadjust.config import SITES, results_file
from safeadjust.rule import logit, sigmoid
from safeadjust.shared_models import fast_shift, read_predictions
from safeadjust.stats import compare, patient_samples

SAMPLE = ["new_hospital", "seed", "fold", "draw", "n"]
SHARED = ("ageloc", "simple", "simpleage", "onclin", "offset")
COMPARISONS = [
    ("shared FedAvg, shift", k)
    for k in (
        "fine-tuned 10",
        "fine-tuned 30",
        "fine-tuned 60",
        "fine-tuned 10, shift",
        "fine-tuned 30, shift",
        "fine-tuned 60, shift",
        "local ageloc",
        "local simple",
        "local simpleage",
        "local rate for all",
    )
]
COMPARISONS += [
    ("shared ageloc, shift", k)
    for k in ("shared FedAvg, shift", "local ageloc", "shared simple, shift", "local simple", "local rate for all")
]
COMPARISONS += [
    ("shared simpleage, shift", k)
    for k in ("shared ageloc, shift", "shared simple, shift", "local ageloc", "local simpleage")
]
COMPARISONS_FIRST_RUN = [
    ("shared FedAvg, shift", "fine-tuned, untested as intact"),
    ("shared FedAvg, shift", "trained on these patients only"),
    ("shared FedAvg, shift", "fixed features, these patients only"),
    ("shared simple, shift", "fixed features, these patients only"),
    ("shared simple, shift", "local rate for all"),
    ("fine-tuned, untested as intact", "fine-tuned, untested left out"),
]


def moved(z, rate):
    return z + fast_shift(z, rate)


def shared_scores(runs, names):
    """{(name, site, seed, fold): score of every patient of the hospital left out}"""
    out = {}
    for name in names:
        for site in SITES:
            d = runs[(runs.method == f"{name}_left_{site}") & (runs.site == site)]
            for (seed, fold), q in d.groupby(["seed", "fold"]):
                out[name, site, seed, fold] = q.set_index("pid").logit
    return out


def score_options(few, shared, names):
    """Error for each sample, and squared error of each patient that was not in the sample."""
    rows, squared = [], {}
    for key, q in few.groupby(SAMPLE):
        site, seed, fold, _, n = key
        planned = 20 if abs(n - 20) < abs(n - 40) else 40
        base = q[q.method == "shared model"]
        used, y, pid, rate = base.used.astype(bool).values, base.y.values, base.pid.values, base.rate_all.iloc[0]
        z = base.logit.values
        options = {
            "shared FedAvg, no adjustment": z,
            "shared FedAvg, shift": moved(z, rate),
            "local rate for all": np.full(len(z), logit(rate)),
        }
        rate_tested = base.rate_tested.iloc[0] if "rate_tested" in base else None
        if rate_tested is not None:
            options["shared FedAvg, shift, untested left out"] = moved(z, rate_tested)
        for name, d in q[q.method != "shared model"].groupby("method"):
            options[name] = d.logit.values
            if rate_tested is None and name.startswith("fine-tuned"):
                options[f"{name}, shift"] = moved(d.logit.values, rate)
        for name in names:
            s = shared[name, site, seed, fold].loc[pid].values
            options[f"shared {name}, no adjustment"], options[f"shared {name}, shift"] = s, moved(s, rate)
            if rate_tested is not None:
                options[f"shared {name}, shift, untested left out"] = moved(s, rate_tested)
        for name, s in options.items():
            p = sigmoid(s)
            rows.append(
                dict(
                    site=site,
                    n=planned,
                    method=name,
                    error=100 * abs(p[~used].mean() - y[~used].mean()),
                    Brier=((p - y)[~used] ** 2).mean(),
                )
            )
            squared.setdefault((planned, name, site), []).append(
                pd.Series(np.where(used, np.nan, (p - y) ** 2), index=pid)
            )
    squared = {k: pd.concat(v, axis=1).mean(axis=1).sort_index().values for k, v in squared.items()}
    return pd.DataFrame(rows), squared


def analyze(few_name, runs_name, names, comparisons, seed, out):
    rows, squared = score_options(read_predictions(few_name), shared_scores(read_predictions(runs_name), names), names)
    table = rows.groupby(["n", "method", "site"])[["error", "Brier"]].mean().reset_index()
    table.to_csv(results_file(f"{out}.csv"), index=False)
    sizes = {s: len(squared[20, "shared FedAvg, shift", s]) for s in SITES}
    samples = patient_samples(np.random.default_rng(seed), sizes)
    found = [
        dict(
            n=n,
            first=a,
            second=b,
            **compare({s: squared[n, a, s] for s in SITES}, {s: squared[n, b, s] for s in SITES}, samples, True),
        )
        for n in (20, 40)
        for a, b in comparisons
    ]
    pd.DataFrame(found).to_csv(results_file(f"{out}_comparisons.csv"), index=False)
    print(table.groupby(["method", "n"])[["error", "Brier"]].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    analyze("few_patients_comparisons", "comparisons", ("simple",), COMPARISONS_FIRST_RUN, 1, "few_patients_first_run")
    analyze("few_patients_clinical", "clinical", SHARED, COMPARISONS, 7, "few_patients")
