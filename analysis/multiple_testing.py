"""Holm correction of the three primary and the secondary comparisons with 20 local patients.
Run after adjust_glioma.py, safe_step_glioma.py, few_patients.py and clinical_references.py."""

import pandas as pd

from safeadjust.config import RESULTS, results_file
from safeadjust.stats import holm

PRIMARY = [
    ("adjust_glioma", "counted 1.0", "none"),
    ("adjust_glioma", "left out 1.0", "counted 1.0"),
    ("adjust_glioma", "counted 1.0", "rate only"),
]
SECONDARY = [("adjust_glioma", f"left out {s}", "none") for s in ("1.0", "0.75", "0.5")]
SECONDARY += [("adjust_glioma", k, "counted 1.0") for k in ("two parameters", "shrinkage", "temperature")]
SECONDARY += [
    ("few_patients", "shared FedAvg, shift", k)
    for k in ("fine-tuned 10", "fine-tuned 30", "fine-tuned 60", "local simple", "local ageloc")
]
SECONDARY += [
    ("clinical_references", *k)
    for k in (("simple", "ageloc"), ("fedavg", "ageloc"), ("simpleage", "ageloc"), ("offset", "fedavg"))
]
SECONDARY += [("safe_step_glioma", "safe step, reasons 0.9", k) for k in ("none", "counted")]


def collect(pairs, label):
    rows = []
    for source, first, second in pairs:
        d = pd.read_csv(RESULTS / f"{source}_comparisons.csv")
        d = d[(d["first"] == first) & (d["second"] == second)]
        d = d[d.measure == "Brier after shift"] if "measure" in d else d[d.n == 20]
        rows.append(dict(set=label, source=source, **d.iloc[0][["first", "second", "difference", "low", "high", "p"]]))
    table = pd.DataFrame(rows)
    return table.assign(p_holm=holm(table.p.astype(float)))


if __name__ == "__main__":
    table = pd.concat([collect(PRIMARY, "primary"), collect(SECONDARY, "secondary")])
    table.to_csv(results_file("multiple_testing.csv"), index=False)
    print(table.round(4).to_string(index=False))
