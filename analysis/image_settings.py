"""Results of 31 image settings at the hospital group left out of training, with age and location as reference."""

import numpy as np
import pandas as pd

from safeadjust.config import SITES, results_file
from safeadjust.rule import sigmoid
from safeadjust.shared_models import fast_shift, read_predictions
from safeadjust.stats import auc, auc_or_nan, compare, holm, interval, patient_samples

VERSIONS = ("crop96", "crop160", "tumor", "percentile")
PLANNED = {
    "sequences": [
        ("net-t2flair", "net-base"),
        ("fixed-t2flair", "fixed-all"),
        ("net-t1c", "net-base"),
        ("net-t2", "net-base"),
        ("net-flair", "net-base"),
        ("fixed-t1c", "fixed-all"),
        ("fixed-t2", "fixed-all"),
        ("fixed-flair", "fixed-all"),
    ],
    "hand-made features": [
        (k, "ageloc")
        for k in ("radiomicsage", "radiomics", "radiomicsforest", "mismatchageloc", "mismatch", "fixedradiomics")
    ],
    "image preparation": [(f"net-{k}", "net-base") for k in VERSIONS] + [(f"fixed-{k}", "fixed-all") for k in VERSIONS],
    "training settings": [
        (f"net-{k}", "net-base") for k in ("lr1e-5", "lr2e-4", "open2", "open6", "rounds30", "prox0.01", "prox1")
    ],
}

if __name__ == "__main__":
    runs = read_predictions("image_settings")
    runs = runs[runs.site == runs.left]
    y, p, squared, rows = {}, {}, {}, []
    for (method, site), d in runs.groupby(["method", "left"]):
        z = d.pivot(index="pid", columns="seed", values="logit").sort_index()
        status = y[site] = d.groupby("pid").y.first().sort_index().values
        p[method, site] = sigmoid(z.values).mean(1)
        squared[method, site] = np.mean(
            [(sigmoid(z[s].values + fast_shift(z[s].values, status.mean())) - status) ** 2 for s in z], 0
        )
    methods = sorted({k[0] for k in p})
    samples = patient_samples(np.random.default_rng(0), {s: len(y[s]) for s in SITES})
    areas = {k: np.array([auc_or_nan(y[k[1]][i], v[i]) for i in samples[k[1]][:2000]]) for k, v in p.items()}
    for method in methods:
        for site in SITES:
            error = 100 * (p[method, site] - y[site])
            low, high = interval(error[samples[site]].mean(1))
            a_low, a_high = interval(areas[method, site])
            rows.append(
                dict(
                    model=method,
                    site=site,
                    error=error.mean(),
                    low=low,
                    high=high,
                    AUC=auc(y[site], p[method, site]),
                    AUC_low=a_low,
                    AUC_high=a_high,
                    Brier_after_shift=squared[method, site].mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(results_file("image_settings.csv"), index=False)

    def comparison(part, a, b):
        brier = compare(*({s: squared[k, s] for s in SITES} for k in (a, b)), samples, True)
        area = np.mean([auc(y[s], p[a, s]) - auc(y[s], p[b, s]) for s in SITES])
        low, high = interval(np.nanmean([areas[a, s] - areas[b, s] for s in SITES], 0))
        return dict(part=part, first=a, second=b, **brier, AUC_difference=area, AUC_low=low, AUC_high=high)

    planned = pd.DataFrame(
        [comparison(part, a, b) for part, pairs in PLANNED.items() for a, b in pairs if {a, b} <= set(methods)]
    )
    planned["p_holm"] = holm(planned.p)
    against_age = pd.DataFrame([comparison("against age and location", m, "ageloc") for m in methods if m != "ageloc"])
    pd.concat([planned, against_age]).to_csv(results_file("image_settings_comparisons.csv"), index=False)
    print(table.pivot(index="model", columns="site", values="AUC")[SITES].round(2).to_string())
    print("Smallest Holm-adjusted P value of the planned comparisons:", round(planned.p_holm.min(), 3))
