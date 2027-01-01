"""Images against age, tumor location and the observed rate; a network on top of age and location; offset
training; and the predicted rate when the codeletion rate of the training patients is changed."""

import numpy as np
import pandas as pd

from safeadjust.config import SITES, results_file
from safeadjust.rule import sigmoid
from safeadjust.shared_models import fast_shift, read_predictions
from safeadjust.stats import auc, auc_or_nan, compare, interval, patient_samples

COMPARISONS = [
    ("simple", "ageloc"),
    ("simple", "age"),
    ("simpleage", "ageloc"),
    ("simpleage", "simple"),
    ("fedavg", "ageloc"),
    ("fedavg", "age"),
    ("ageloc", "rate"),
    ("age", "rate"),
    ("simple", "rate"),
    ("fedavg", "rate"),
    ("onclin", "ageloc"),
    ("onclin", "fedavg"),
    ("offset", "fedavg"),
    ("offset", "ageloc"),
]


def patient_scores(runs):
    """For each model and hospital group: status, mean probability, and the squared error before and after
    a shift to the observed rate (the shift is made for each seed)."""
    out = {}
    runs = runs[(runs.split == "test") & ~runs.method.str.endswith("_all")]
    for method, d in runs.groupby("method"):
        name, kind, site = method.split("_")
        z = d[d.site == site].pivot(index="pid", columns="seed", values="logit").sort_index()
        y = d[d.site == site].groupby("pid").y.first().sort_index().values
        p = sigmoid(z.values).mean(1)
        shifted = [(sigmoid(z[s].values + fast_shift(z[s].values, y.mean())) - y) ** 2 for s in z]
        out[name, kind, site] = dict(y=y, p=p, raw=(p - y) ** 2, shifted=np.mean(shifted, 0))
    for site in SITES:
        y = out["fedavg", "left", site]["y"]
        out["rate", "left", site] = dict(y=y, shifted=(y.mean() - y) ** 2)
    return out


def area_difference(scores, first, second, samples):
    points, boot = [], []
    for site in SITES:
        a, b = scores[first, "left", site], scores[second, "left", site]
        y = a["y"]
        points.append(auc(y, a["p"]) - auc(y, b["p"]))
        boot.append([auc_or_nan(y[i], a["p"][i]) - auc_or_nan(y[i], b["p"][i]) for i in samples[site][:2000]])
    low, high = interval(np.mean(boot, 0))
    return dict(difference=np.mean(points), low=low, high=high, **dict(zip(SITES, points)))


if __name__ == "__main__":
    runs, main = read_predictions("clinical"), read_predictions("main")
    others = [f"{a}_left_{h}" for h in SITES for a in ("fedprox", "fedbn", "scaffold")]
    scores = patient_scores(pd.concat([runs, main[main.method.isin(others)]]))
    sizes = {s: len(scores["rate", "left", s]["y"]) for s in SITES}
    samples, rows = patient_samples(np.random.default_rng(3), sizes), []
    for (name, kind, site), s in scores.items():
        if name == "rate":
            continue
        error, y, p = 100 * (s["p"] - s["y"]), s["y"], s["p"]
        low, high = interval(error[samples[site]].mean(1))
        area = interval([auc_or_nan(y[i], p[i]) for i in samples[site][:2000]])
        rows.append(
            dict(
                model=name,
                training=kind,
                site=site,
                predicted=100 * p.mean(),
                error=error.mean(),
                low=low,
                high=high,
                AUC=auc(y, p),
                AUC_low=area[0],
                AUC_high=area[1],
                Brier=s["raw"].mean(),
                Brier_after_shift=s["shifted"].mean(),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(results_file("clinical_references.csv"), index=False)
    found = []
    for a, b in COMPARISONS:
        measures = ["shifted"] if b == "rate" else ["shifted", "raw"]
        for m in measures:
            values = [{h: scores[k, "left", h][m] for h in SITES} for k in (a, b)]
            found.append(
                dict(
                    first=a,
                    second=b,
                    measure="Brier after shift" if m == "shifted" else "Brier",
                    **compare(*values, samples, True),
                )
            )
        if b != "rate":
            found.append(dict(first=a, second=b, measure="AUC", **area_difference(scores, a, b, samples)))
    pd.DataFrame(found).to_csv(results_file("clinical_references_comparisons.csv"), index=False)
    left = table[table.training == "left"]
    rates = left[left.model.str.contains("rate")]
    print("Predicted rate (%) at the new hospital for training rates of 15, 30 and 45%")
    print(rates.pivot(index="model", columns="site", values="predicted")[SITES].round(1).to_string())
    print("AUC and Brier score after a shift to the observed rate")
    print(left.groupby("model")[["AUC", "Brier_after_shift"]].mean().round(3).to_string())
