"""Test of the unchanged safe step in 31 other patient groups (IMPACT: 15 studies, GUSTO-I: 16 regions).

The rule, the settings and the criterion in configs/analysis.json were fixed before the outcomes were analyzed.
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from safeadjust.config import ANALYSIS, ROOT, results_file
from safeadjust.rule import mean_log_partition, rate_interval, safe_step, shift_to_rate, sigmoid

PLAN = ANALYSIS["outside_groups"]
SOURCES = {
    "IMPACT": dict(
        file="impact.rda",
        group="name",
        outcome="mort",
        predictors=["age", "motor_score", "pupil", "ct", "hypox", "hypots", "tsah", "edh"],
    ),
    "GUSTO": dict(
        file="gusto.rda",
        group="regl",
        outcome="day30",
        predictors=["age", "sex", "Killip", "sysbp", "pulse", "miloc", "pmi", "dia"],
    ),
}


@dataclass
class Group:
    data: str
    site: str
    z: np.ndarray  # scores of a model fitted on all other groups of the same data
    y: np.ndarray
    number: int


def outside_groups(folder=None):
    """Each group is left out in turn and scored by a logistic regression without penalty."""
    folder, out = Path(folder or os.environ.get("OUTSIDE_DATA", ROOT / "data" / "outside")), []
    for name, source in SOURCES.items():
        path = folder / source["file"]
        if not path.exists():
            raise SystemExit(f"{path} is missing. See data/README.md.")
        d = next(iter(pyreadr.read_r(str(path)).values()))
        x = pd.get_dummies(d[source["predictors"]], drop_first=True).astype(float).values
        y, group = d[source["outcome"]].astype(float).values, d[source["group"]].astype(str).values
        for site in sorted(set(group)):
            here = group == site
            scaler = StandardScaler().fit(x[~here])
            model = LogisticRegression(C=1e8, max_iter=5000).fit(scaler.transform(x[~here]), y[~here])
            out.append(Group(name, site, model.decision_function(scaler.transform(x[here])), y[here], len(out)))
    return out


def planned_run(g):
    z, y, size, rate = g.z, g.y, len(g.y), g.y.mean()
    average, start, shifts, steps, rows = sigmoid(z).mean(), mean_log_partition(z), {}, {}, []

    def to_rate(r):
        r = round(float(r), 6)
        if r not in shifts:
            shifts[r] = shift_to_rate(z, r)
        return shifts[r]

    for n in PLAN["local_patients"]:
        if n > size:
            continue
        for j, (rule, (hide1, hide0)) in enumerate(PLAN["hidden_share"].items()):
            rng = np.random.default_rng([PLAN["seed"], g.number, n, j])
            for _ in range(PLAN["draws"]):
                yi = y[rng.permutation(size)[:n]]
                hidden = rng.random(n) < np.where(yi == 1, hide1, hide0)
                c, u = int((yi * ~hidden).sum()), int(hidden.sum())
                if (c, u, n) not in steps:
                    steps[c, u, n] = safe_step(z, c, u, n, ANALYSIS["alpha"])
                low, high = rate_interval(c, 0, n - u) if n > u else (0, 1)
                left_out = to_rate((c + 0.5) / (n - u + 1))
                shift = {
                    "left out": left_out,
                    "counted": to_rate((c + 0.5) / (n + 1)),
                    "conditional": 0.0 if low <= average <= high else left_out,
                    "safe step": steps[c, u, n],
                }
                for method, d in shift.items():
                    error = abs(sigmoid(z + d).mean() - rate) - abs(average - rate)
                    loss = mean_log_partition(z + d) - start - d * rate
                    rows.append((g.data, g.site, n, rule, method, error > 1e-9, loss > 1e-9, 100 * error, loss, d != 0))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="folder with impact.rda and gusto.rda")
    groups = outside_groups(parser.parse_args().data)
    about = pd.DataFrame(
        [
            dict(data=g.data, site=g.site, n=len(g.y), rate=100 * g.y.mean(), predicted=100 * sigmoid(g.z).mean())
            for g in groups
        ]
    )
    about.to_csv(results_file("outside_groups_description.csv"), index=False)
    done = Parallel(-1)(delayed(planned_run)(g) for g in groups)
    columns = [
        "data",
        "site",
        "n",
        "rule",
        "method",
        "error_larger",
        "loss_larger",
        "error_change",
        "loss_change",
        "changed",
    ]
    table = pd.DataFrame([r for d in done for r in d], columns=columns)
    cells = table.groupby(["method", "data", "site", "n", "rule"])[columns[5:]].mean().reset_index()
    cells.to_csv(results_file("outside_groups.csv"), index=False)
    print(len(cells) // cells.method.nunique(), "settings")
    for k in ("error_larger", "loss_larger"):
        print(
            k,
            "| settings above the criterion:",
            cells[cells[k] > PLAN["criterion"]].groupby("method").size().to_dict(),
            "| largest share:",
            cells.groupby("method")[k].max().round(3).to_dict(),
        )
