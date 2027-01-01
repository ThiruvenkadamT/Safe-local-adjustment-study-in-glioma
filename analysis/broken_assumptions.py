"""Exact chance of harm of the safe step when the local patients are clustered, when the rate has changed since
the sample was taken, and when events are wrongly recorded as known non-events."""

import argparse
from functools import reduce

import numpy as np
import pandas as pd
from exact_harm import ScoredGroup, all_shifts, chance_of_harm, sample_probabilities
from joblib import Parallel, delayed
from outside_groups import PLAN, outside_groups
from scipy.stats import betabinom, binom

from safeadjust.config import results_file
from safeadjust.rule import sigmoid

CLUSTER_SIZE = 10


def events_in_clusters(n, rate, correlation):
    """Number of events when patients come in clusters of ten with an intraclass correlation."""
    a, b = rate * (1 - correlation) / correlation, (1 - rate) * (1 - correlation) / correlation
    one = betabinom.pmf(np.arange(CLUSTER_SIZE + 1), CLUSTER_SIZE, a, b)
    return reduce(np.convolve, [one] * (n // CLUSTER_SIZE))


def event_distributions(rate, n, rule):
    """{case: distribution of the number of events in the sample}"""
    counts = np.arange(n + 1)
    log_odds = np.log(rate / (1 - rate))
    cases = {"none": binom.pmf(counts, n, rate)}
    cases |= {f"clusters, correlation {c}": events_in_clusters(n, rate, c) for c in (0.05, 0.10)}
    cases |= {
        f"rate changed by {d} log-odds": binom.pmf(counts, n, sigmoid(log_odds + d)) for d in (-0.5, -0.25, 0.25, 0.5)
    }
    if rule == "Complete":
        cases |= {
            f"{round(100 * w)}% of events recorded as non-events": binom.pmf(counts, n, rate * (1 - w))
            for w in (0.02, 0.05, 0.10, 0.20)
        }
    return cases


def run(group, moved):
    g, rows = ScoredGroup(group.z + moved, group.y), []
    for n in PLAN["local_patients"]:
        if n > g.size:
            continue
        shifts = {"safe step": all_shifts(g, n)["safe step"]}
        for rule in ("Complete", "Strong"):
            for case, events in event_distributions(g.rate, n, rule).items():
                p = sample_probabilities(g, n, *PLAN["hidden_share"][rule], events)
                r = chance_of_harm(g, shifts, p)["safe step"]
                rows.append(
                    dict(
                        data=group.data,
                        site=group.site,
                        moved=moved,
                        n=n,
                        rule=rule,
                        case=case,
                        error_larger=r["error_larger"],
                        loss_larger=r["loss_larger"],
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="folder with impact.rda and gusto.rda")
    groups = outside_groups(parser.parse_args().data)
    done = Parallel(-1)(delayed(run)(g, float(m)) for g in groups for m in PLAN["moved_log_odds"])
    table = pd.DataFrame([r for d in done for r in d])
    table["larger"] = table[["error_larger", "loss_larger"]].max(axis=1)
    table.to_csv(results_file("broken_assumptions.csv"), index=False)
    summary = table.groupby(["rule", "case"], sort=False).larger.agg(["mean", "max", "size"])
    summary["above_10_percent"] = (table.larger > 0.1).groupby([table.rule, table.case]).sum()
    print(summary.round(4).to_string())
