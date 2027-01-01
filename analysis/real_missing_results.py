"""Safe step with the real missing 1p/19q results of UTSW and UCSF. No testing is simulated. The local rate
is known only within bounds, so every rate inside the bounds is checked."""

import numpy as np
import pandas as pd

from safeadjust.config import results_file
from safeadjust.rule import mean_log_partition, safe_step, shift_to_rate, sigmoid
from safeadjust.shared_models import read_predictions, trained_runs

MODELS = {"FedAvg": "fedavg", "Fixed ResNet-18": "simple", "Pooled ResNet-18": "central"}


def one_model(d, seed, fold, reasons, n):
    """100 samples of n patients from all patients with an IDH mutation."""
    d = d[d.seed == seed]
    labeled = d[d.split != "untested"].groupby("pid").agg(y=("y", "first"), z=("logit", "mean"))
    untested = (
        d[(d.fold == fold) & (d.split == "untested")].groupby("pid").agg(z=("logit", "mean"), grade=("grade", "first"))
    )
    z = np.r_[labeled.z.values, untested.z.values]
    y = np.r_[labeled.y.values.astype(float), np.full(len(untested), np.nan)]
    grade = np.r_[np.zeros(len(labeled)), untested.grade.fillna(0).astype(float).values]
    size, missing, average = len(z), np.isnan(y), sigmoid(z).mean()
    known = missing & (grade == 4) & reasons  # grade 4 is taken as proof of an intact tumor
    low = np.nansum(y) / size
    high = (np.nansum(y) + (missing & ~known).sum()) / size
    rates, rng, rows = np.linspace(low, high, 21), np.random.default_rng([5, seed, fold, n]), []

    def error(p):
        return 100 * abs(p - rates)

    for _ in range(100):
        i = rng.permutation(size)[:n]
        c, u = int(np.nansum(y[i])), int((missing & ~known)[i].sum())
        d_safe = safe_step(z, c, u, n)
        after = error(sigmoid(z + d_safe).mean())
        left_out = error(sigmoid(z + shift_to_rate(z, (c + 0.5) / (n - missing[i].sum() + 1))).mean())
        loss = mean_log_partition(z + d_safe) - mean_log_partition(z) - d_safe * rates
        rows.append(
            dict(
                patients=size,
                untested=missing.sum(),
                lowest_rate=100 * low,
                highest_rate=100 * high,
                predicted=100 * average,
                changed=d_safe != 0,
                error_before_low=error(average).min(),
                error_before_high=error(average).max(),
                safe_error_low=after.min(),
                safe_error_high=after.max(),
                safe_error_larger=(after > error(average) + 1e-9).any(),
                safe_loss_larger=(loss > 1e-9).any(),
                left_out_error_low=left_out.min(),
                left_out_error_high=left_out.max(),
                left_out_error_larger=(left_out > error(average) + 1e-9).any(),
            )
        )
    return rows


if __name__ == "__main__":
    runs, rows = read_predictions("comparisons"), []
    for site in ("UTSW", "UCSF"):
        for name, method in MODELS.items():
            d = runs[(runs.method == f"{method}_left_{site}") & (runs.site == site)]
            for reasons in (False, True):
                for n in (20, 40):
                    found = [r for s, f in trained_runs(d) for r in one_model(d, s, f, reasons, n)]
                    rows.append(
                        dict(site=site, model=name, reasons=reasons, n=n, **pd.DataFrame(found).astype(float).mean())
                    )
    table = pd.DataFrame(rows)
    table.to_csv(results_file("real_missing_results.csv"), index=False)
    print(
        table[["site", "model", "reasons", "n", "predicted", "changed", "safe_error_larger", "left_out_error_larger"]]
        .round(3)
        .to_string(index=False)
    )
