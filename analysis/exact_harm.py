"""Exact chance of harm in the 31 other patient groups. Every possible sample is covered by the hypergeometric
distribution of events and the binomial distribution of hidden results. Scores are also moved by 1 log-odds."""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from outside_groups import PLAN, outside_groups
from scipy.stats import beta, binom, hypergeom

from safeadjust.config import ANALYSIS, results_file
from safeadjust.rule import mean_log_partition, sigmoid

GRID = np.linspace(-15, 15, 12001)


class ScoredGroup:
    """Average prediction, log partition and Brier score of one group for every shift on a grid."""

    def __init__(self, z, y):
        self.size, self.events, self.rate = len(y), int(y.sum()), y.mean()
        self.average, self.partition, self.brier = np.zeros((3, len(GRID)))
        for i in range(0, len(GRID), 500):
            moved = z[None] + GRID[i : i + 500, None]
            p = sigmoid(moved)
            self.average[i : i + 500] = p.mean(1)
            self.partition[i : i + 500] = np.logaddexp(0, moved).mean(1)
            self.brier[i : i + 500] = ((p - y) ** 2).mean(1)
        self.start, self.start_partition = sigmoid(z).mean(), mean_log_partition(z)
        self.start_brier = ((sigmoid(z) - y) ** 2).mean()

    def to_rate(self, rate):
        return np.interp(rate, self.average, GRID)

    def loss_limit(self, bound):
        allowed = self.partition - self.start_partition - GRID * bound <= 1e-12
        if self.start > bound:
            if bound == 0:
                return -15.0
            down = np.where(allowed & (GRID < -1e-9))[0]
            return GRID[down[0]] if len(down) else 0.0
        if bound >= 1:
            return 15.0
        up = np.where(allowed & (GRID > 1e-9))[0]
        return GRID[up[-1]] if len(up) else 0.0


def all_shifts(g, n, alpha=ANALYSIS["alpha"]):
    """Shift of each method for every number of known events (rows) and hidden results (columns)."""
    c, u = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    known, ends = n - u, np.maximum(c, 1)
    with np.errstate(all="ignore"):
        low = np.where(c == 0, 0.0, beta.ppf(alpha / 2, ends, n - c + 1))
        high = np.where(c + u >= n, 1.0, beta.ppf(1 - alpha / 2, c + u + 1, np.maximum(n - c - u, 1e-9)))
        low_known = np.where((c == 0) | (known <= 0), 0.0, beta.ppf(alpha / 2, ends, np.maximum(known - c + 1, 1)))
        high_known = np.where(c >= known, 1.0, beta.ppf(1 - alpha / 2, c + 1, np.maximum(known - c, 1e-9)))
    possible = c + u <= n
    left_out = g.to_rate(np.where(possible, (c + 0.5) / (np.maximum(known, 0) + 1), 0.5))
    out = {
        "left out": left_out,
        "counted": g.to_rate((c + 0.5) / (n + 1)),
        "conditional": np.where((low_known <= g.start) & (g.start <= high_known), 0.0, left_out),
        "middle of the bounds": g.to_rate((c + u / 2 + 0.5) / (n + 1)),
    }
    upper, lower = (c + u + 0.5) / (n + 1), (c + 0.5) / (n + 1)
    out["bounds only"] = np.where(g.start > upper, g.to_rate(upper), np.where(g.start < lower, g.to_rate(lower), 0.0))
    safe = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        u_limit = high[k, 0] if k < n else 1.0  # depends on c + u only
        if g.start > u_limit:
            mirror = g.to_rate(2 * u_limit - g.start) if 2 * u_limit > g.start else -15.0
            safe[(c + u) == k] = max(g.to_rate((k + 0.5) / (n + 1)), mirror, g.loss_limit(u_limit))
        l_limit = low[k, 0]  # depends on c only
        if g.start < l_limit:
            mirror = g.to_rate(2 * l_limit - g.start) if 2 * l_limit - g.start < 1 else 15.0
            safe[k, :] = min(g.to_rate((k + 0.5) / (n + 1)), mirror, g.loss_limit(l_limit))
    out["safe step"] = safe
    return out


def sample_probabilities(g, n, hide1, hide0, events=None):
    """Probability of each number of known events and hidden results."""
    out = np.zeros((n + 1, n + 1))
    events = hypergeom.pmf(np.arange(n + 1), g.size, g.events, n) if events is None else events
    for k in range(n + 1):
        if events[k] < 1e-13:
            continue
        hidden1, hidden0 = binom.pmf(np.arange(k + 1), k, hide1), binom.pmf(np.arange(n - k + 1), n - k, hide0)
        for j in np.where(hidden1 > 1e-13)[0]:
            out[k - j, j : j + n - k + 1] += events[k] * hidden1[j] * hidden0
    return out


def chance_of_harm(g, shifts, probability):
    out = {}
    for method, d in shifts.items():
        average = np.where(d == 0, g.start, np.interp(d, GRID, g.average))
        error, before = abs(average - g.rate), abs(g.start - g.rate)
        loss = np.interp(d, GRID, g.partition) - g.start_partition - d * g.rate
        brier = np.interp(d, GRID, g.brier) - g.start_brier
        changed = d != 0

        def total(event, probability=probability):
            return (probability * event).sum()

        out[method] = dict(
            error_larger=total(changed & (error > before + 1e-7)),
            loss_larger=total(changed & (loss > 1e-7)),
            Brier_larger=total(changed & (brier > 1e-7)),
            error_after=100 * total(error),
            Brier_change=total(brier),
            changed=total(changed),
            error_smaller_by_1=total(error < before - 0.01),
        )
    return out


def exact_run(group, moved):
    g, rows, grid = ScoredGroup(group.z + moved, group.y), [], []
    about = dict(data=group.data, site=group.site, moved=moved)
    for n in PLAN["local_patients"]:
        if n > g.size:
            continue
        shifts = all_shifts(g, n)
        for rule, hide in PLAN["hidden_share"].items():
            for method, r in chance_of_harm(g, shifts, sample_probabilities(g, n, *hide)).items():
                rows.append(dict(**about, n=n, rule=rule, method=method, error_before=100 * abs(g.start - g.rate), **r))
        pair = {k: shifts[k] for k in ("safe step", "conditional")}
        for hide1 in np.arange(0, 1.01, 0.1 if n < 100 else 0.2):  # all pairs of hidden shares
            for hide0 in np.arange(0, 1.01, 0.1 if n < 100 else 0.2):
                for method, r in chance_of_harm(g, pair, sample_probabilities(g, n, hide1, hide0)).items():
                    grid.append(
                        dict(
                            **about,
                            n=n,
                            hide_events=hide1,
                            hide_others=hide0,
                            method=method,
                            error_larger=r["error_larger"],
                            loss_larger=r["loss_larger"],
                        )
                    )
    return rows, grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="folder with impact.rda and gusto.rda")
    groups = outside_groups(parser.parse_args().data)
    done = Parallel(-1)(delayed(exact_run)(g, float(m)) for g in groups for m in PLAN["moved_log_odds"])
    table, grid = [pd.DataFrame([r for d in done for r in d[j]]) for j in (0, 1)]
    table.to_csv(results_file("exact_harm.csv"), index=False)
    grid.to_csv(results_file("exact_harm_all_hidden_shares.csv.gz"), index=False)
    harm = ["error_larger", "loss_larger", "Brier_larger"]
    print("Largest chance of harm over all settings")
    print(table.groupby(["moved", "method"])[harm].max().round(4).to_string())
    print("Largest over all pairs of hidden shares")
    print(grid.groupby(["moved", "method"])[harm[:2]].max().round(4).to_string())
