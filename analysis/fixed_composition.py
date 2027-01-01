"""Training rate changed while the number of patients from each training hospital stays fixed. Uses two models
that need no network: age with location, and hand-made image features."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safeadjust.config import PREDICTIONS, SITES, results_file
from safeadjust.shared_models import patients

RATES, DRAWS = (0.15, 0.30, 0.45), 50
LOCATION = ["age", "midline", "front_back", "height", "volume"]


def one_draw(table, image_columns, sizes, site, rate, draw):
    rng, chosen = np.random.default_rng([41, SITES.index(site), draw]), []
    for other in SITES:
        if other == site:
            continue
        d, n = table[table.site == other], sizes[other]
        k = int(round(rate * n))
        chosen += list(rng.permutation(d.index[d.y == 1])[:k]) + list(rng.permutation(d.index[d.y == 0])[: n - k])
    train, new, rows = table.loc[chosen], table[table.site == site], []
    for name, columns in (("Age and location", LOCATION), ("Hand-made image features", image_columns)):
        model = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            {"logisticregression__C": [0.001, 0.01, 0.1, 1]},
            scoring="neg_log_loss",
            cv=StratifiedKFold(4, shuffle=True, random_state=draw),
        )
        middle = train[columns].median()
        model.fit(train[columns].fillna(middle), train.y)
        predicted = 100 * model.predict_proba(new[columns].fillna(middle))[:, 1].mean()
        rows.append(dict(model=name, site=site, rate=rate, draw=draw, n=len(train), predicted=predicted))
    return rows


if __name__ == "__main__":
    features = pd.read_csv(PREDICTIONS / "image_features.csv", dtype={"pid": str})
    info = patients().rename(columns={"log_volume": "volume"})
    table = features.merge(info[["site", "pid", *LOCATION]], on=["site", "pid"])
    image_columns = [c for c in features if c not in ("site", "pid", "y")]
    count = table.groupby("site").y.agg(["sum", "size"])
    sizes = {s: int(min(count["sum"][s] / 0.45, (count["size"][s] - count["sum"][s]) / 0.85)) for s in SITES}
    jobs = [(s, r, d) for s in SITES for r in RATES for d in range(DRAWS)]
    done = Parallel(-1)(delayed(one_draw)(table, image_columns, sizes, *j) for j in jobs)
    draws = pd.DataFrame([r for d in done for r in d])
    summary = draws.groupby(["model", "site", "n", "rate"]).predicted.agg(["mean", "std"]).reset_index()
    summary.to_csv(results_file("fixed_composition.csv"), index=False)
    print("Patients from each training hospital:", sizes)
    print(summary.pivot(index=["model", "site"], columns="rate", values="mean").round(1).to_string())
