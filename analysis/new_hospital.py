"""Error, AUC and Brier score of the shared models at a hospital group left out of training, for groups
that took part, and for local training. Also calibration, subgroups and the error of an ideal model."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from safeadjust.config import ANALYSIS, DATA, SITES, results_file
from safeadjust.rule import shift_to_rate, sigmoid
from safeadjust.shared_models import (
    MAIN_MODELS,
    MODELS,
    group_sizes,
    mean_over_seeds,
    patients,
    read_predictions,
    shared_models,
)
from safeadjust.stats import auc, both_classes, interval, patient_samples


def summarize(d, draws=2000):
    y, p = d.y.values.astype(float), d.p.values
    rows = np.random.default_rng(0).integers(0, len(y), (draws, len(y)))
    error = 100 * (p[rows].mean(1) - y[rows].mean(1))
    area = [auc(y[i], p[i]) for i in rows if both_classes(y[i])]
    return dict(
        n=len(y),
        rate=100 * y.mean(),
        predicted=100 * p.mean(),
        error=100 * (p.mean() - y.mean()),
        low=interval(error)[0],
        high=interval(error)[1],
        AUC=auc(y, p),
        AUC_low=interval(area)[0],
        AUC_high=interval(area)[1],
        Brier=((p - y) ** 2).mean(),
    )


def wrong(r):
    return abs(r["error"]) >= ANALYSIS["wrong_by_points"] and (r["low"] > 0 or r["high"] < 0)


def predictions_by_setting():
    """{(setting, model, site): one probability for each patient}."""
    files = {k: read_predictions(k) for k in ("main", "brainiac", "comparisons")}
    out = {}
    for site in SITES:
        for name, (source, method) in MODELS.items():
            out["New hospital", name, site] = mean_over_seeds(files[source], f"{method}_left_{site}", site)
            out["Took part", name, site] = mean_over_seeds(files[source], f"{method}_all", site)
        out["New hospital", "Pooled ResNet-18", site] = mean_over_seeds(
            files["comparisons"], f"central_left_{site}", site
        )
        out["Took part", "Pooled ResNet-18", site] = mean_over_seeds(files["main"], "central_all", site)
        out["Local only", "ResNet-18, 30 passes", site] = mean_over_seeds(files["comparisons"], f"local30_{site}", site)
        out["Local only", "Fixed ResNet-18", site] = mean_over_seeds(files["main"], f"simple_local_{site}", site)
        out["Local only", "Fixed BrainIAC", site] = mean_over_seeds(files["brainiac"], f"simple_local_{site}", site)
        out["Local only", "Trained BrainIAC", site] = mean_over_seeds(files["brainiac"], f"tuned_local_{site}", site)
    return out


def error_at_training_hospitals():
    """A model that is wrong even on average at its own training hospitals is marked as unreliable."""
    rows = []
    for name, (source, method) in MODELS.items():
        runs = read_predictions(source)
        for left in SITES:
            d = runs[(runs.method == f"{method}_left_{left}") & (runs.site != left) & (runs.split == "test")]
            d = d.assign(p=sigmoid(d.logit)).groupby(["site", "pid"]).agg(y=("y", "first"), p=("p", "mean"))
            rows.append(dict(model=name, left_out=left, **summarize(d, 1000)))
    return pd.DataFrame(rows).assign(unreliable=lambda d: [wrong(r) for r in d.to_dict("records")])


def against_local_training(tables):
    local = {
        **{m: "ResNet-18, 30 passes" for m in ("FedAvg", "FedProx", "FedBN", "SCAFFOLD")},
        **{m: m for m in ("Fixed ResNet-18", "Fixed BrainIAC", "Trained BrainIAC")},
    }
    rng, rows = np.random.default_rng(1), []
    for model, reference in local.items():
        for setting in ("Took part", "New hospital"):
            points, boot = [], []
            for site in SITES:
                a, b = tables[setting, model, site], tables["Local only", reference, site]
                b = b.loc[a.index]
                d = ((a.p - a.y) ** 2 - (b.p - b.y) ** 2).values
                points.append(d.mean())
                boot.append(d[rng.integers(0, len(d), (4000, len(d)))].mean(1))
            low, high = interval(np.mean(boot, 0))
            rows.append(dict(model=model, setting=setting, Brier_difference=np.mean(points), low=low, high=high))
    return pd.DataFrame(rows)


def calibration():
    models, rows = shared_models(), []
    samples = patient_samples(np.random.default_rng(11), group_sizes(models))
    for name in MAIN_MODELS:
        for site in SITES:
            same = [m for m in models if (m.model, m.site) == (name, site)]
            y, p = same[0].y, np.mean([sigmoid(m.raw) for m in same], 0)
            z = np.log(p / (1 - p))

            def slope(i, z=z, y=y):
                return LogisticRegression(C=1e6, max_iter=2000).fit(z[i][:, None], y[i]).coef_[0, 0]

            boot = [slope(i) for i in samples[site][:500] if both_classes(y[i])]
            shift = shift_to_rate(z, y.mean())
            rows.append(
                dict(
                    model=name,
                    site=site,
                    shift=shift,
                    slope=slope(np.arange(len(y))),
                    slope_low=interval(boot)[0],
                    slope_high=interval(boot)[1],
                    Brier=((p - y) ** 2).mean(),
                    Brier_after_shift=((sigmoid(z + shift) - y) ** 2).mean(),
                    Brier_of_rate=y.mean() * (1 - y.mean()),
                )
            )
    return pd.DataFrame(rows)


def subgroups(tables):
    info, rows = patients(), []

    def add(model, site, group, d):
        rows.append(
            dict(
                model=model,
                site=site,
                group=group,
                n=len(d),
                codeleted=d.y.sum(),
                predicted=100 * d.p.mean(),
                error=100 * (d.p.mean() - d.y.mean()),
                AUC=auc(d.y.values, d.p.values) if both_classes(d.y) else np.nan,
            )
        )

    for model in ("FedAvg", "Fixed ResNet-18", "Fixed BrainIAC"):
        for site in SITES:
            d = tables["New hospital", model, site].join(info[info.site == site].set_index("pid")[["grade"]])
            for grade, q in d.groupby("grade"):
                add(model, site, f"grade {grade}", q)
            if site == "TCGA":
                for center in ("CS", "DU", "FG", "HT"):
                    add(model, site, f"without center {center}", d[~d.index.str.startswith(center)])
    return pd.DataFrame(rows)


def without_relative_codeletion(tables):
    """UCSF with and without the four tumors whose codeletion was recorded as relative."""
    info = patients()
    relative = info[(info.site == "UCSF") & (info.recorded_status == "relative codeletion")].pid
    rows = []
    for model in MAIN_MODELS:
        d = tables["New hospital", model, "UCSF"]
        for label, q in (("all", d), ("without relative codeletion", d[~d.index.isin(relative)])):
            rows.append(
                dict(
                    model=model,
                    patients=label,
                    n=len(q),
                    rate=100 * q.y.mean(),
                    error=100 * (q.p.mean() - q.y.mean()),
                    AUC=auc(q.y.values, q.p.values),
                )
            )
    return pd.DataFrame(rows)


def ideal_model():
    """Error of a model with normal scores that is perfectly calibrated at the rate of its training hospitals."""
    table = patients().groupby("site").y.agg(["sum", "size"])
    x, rows = norm.ppf((np.arange(20000) + 0.5) / 20000), []
    for area in np.round(np.arange(0.5, 0.996, 0.01), 2):
        d = np.sqrt(2) * norm.ppf(area)
        for site in SITES:
            others, here = table.drop(site).sum(), table.loc[site]
            start, rate = np.log(others["sum"] / (others["size"] - others["sum"])), here["sum"] / here["size"]
            positive = sigmoid(start + d * (x + d) - d * d / 2).mean()
            negative = sigmoid(start + d * x - d * d / 2).mean()
            rows.append(dict(AUC=area, site=site, error=100 * (rate * positive + (1 - rate) * negative - rate)))
    return pd.DataFrame(rows)


def by_scanner():
    scanners = pd.read_csv(DATA / "utsw_scanners.csv", dtype=str)
    runs = read_predictions("image_settings")
    d = runs[(runs.left == "UTSW") & (runs.site == "UTSW") & (runs.method == "net-base")]
    d = d.assign(p=sigmoid(d.logit)).groupby("pid").agg(y=("y", "first"), p=("p", "mean")).reset_index().merge(scanners)
    out = d.groupby("make").agg(n=("y", "size"), codeleted=("y", "sum"), predicted=("p", "mean"), rate=("y", "mean"))
    out[["predicted", "rate"]] *= 100
    return out.assign(error=out.predicted - out.rate).reset_index()


if __name__ == "__main__":
    tables = predictions_by_setting()
    results = pd.DataFrame([dict(setting=k[0], model=k[1], site=k[2], **summarize(d)) for k, d in tables.items()])
    own = error_at_training_hospitals()
    results["wrong"] = [wrong(r) for r in results.to_dict("records")]
    results.to_csv(results_file("new_hospital.csv"), index=False)
    own.to_csv(results_file("error_at_training_hospitals.csv"), index=False)
    against_local_training(tables).to_csv(results_file("against_local_training.csv"), index=False)
    calibration().to_csv(results_file("calibration.csv"), index=False)
    subgroups(tables).to_csv(results_file("subgroups.csv"), index=False)
    without_relative_codeletion(tables).to_csv(results_file("relative_codeletion.csv"), index=False)
    ideal_model().to_csv(results_file("ideal_model.csv"), index=False)
    by_scanner().to_csv(results_file("utsw_scanners.csv"), index=False)
    print("Error in the predicted rate at a new hospital (points)")
    print(
        results[results.setting == "New hospital"].pivot(index="model", columns="site", values="error")[SITES].round(1)
    )
