"""Cross-validation splits, resumable runs and saved predictions."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import ATRX_LOSS, SITES


def arguments(description, config):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scans", required=True, help="folder that holds the scans of all three groups")
    parser.add_argument("--config", default=config, help="name in configs/ or path of a JSON file")
    parser.add_argument("--work", default="work", help="folder for prepared images and single runs")
    parser.add_argument("--out", default="new_predictions", help="folder for the joined predictions")
    return parser


def split(table, folds, seed, fold):
    """Training and test patients of one fold, stratified by hospital group and status."""
    strata = table.site + "_" + table.y.astype(str)
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(table, strata))[fold]


def training_sites(method):
    """'<name>_all', '<name>_left_<site>' or '<name>_local_<site>'."""
    if method.endswith("all"):
        return SITES
    site = method.split("_")[-1]
    return [site] if "local" in method else [s for s in SITES if s != site]


def save(table, path):
    """Write to a temporary file first, so that a stopped run leaves no partial file."""
    temporary = Path(f"{path}.tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


class RunFolder:
    """One CSV file for each run. Finished runs are kept when the script is started again."""

    def __init__(self, work, name, cfg):
        self.folder = Path(work) / name
        self.folder.mkdir(parents=True, exist_ok=True)
        settings, stamp = json.dumps(cfg, sort_keys=True), self.folder / "settings.json"
        if stamp.exists() and stamp.read_text() != settings:
            raise SystemExit(f"{self.folder} holds runs with other settings. Use another --work folder.")
        stamp.write_text(settings)
        self.start = time.time()

    def path(self, *parts):
        return self.folder / ("_".join(str(p) for p in parts) + ".csv")

    def report(self, done, total):
        left = (total - done) * (time.time() - self.start) / max(done, 1) / 60
        print(f"{done}/{total} runs, about {left:.0f} min left", flush=True)

    def join(self, prefix, out, name):
        paths = sorted(self.folder.glob(f"{prefix}*.csv"))
        joined = pd.concat([pd.read_csv(p, dtype={"pid": str}) for p in paths], ignore_index=True)
        Path(out).mkdir(parents=True, exist_ok=True)
        joined.to_csv(Path(out) / f"{name}.csv.gz", index=False)
        print(f"wrote {Path(out) / name}.csv.gz with {len(joined)} rows")
        return joined


def jobs(cfg, methods):
    return [(s, f, m) for s in cfg["seeds"] for f in range(cfg["folds"]) for m in methods]


def groups_by_site(patients, site, sites):
    return [g for g in (patients[site[patients] == s] for s in sites) if len(g)]


def test_parts(method, train, test, site):
    """Patients that were not used in training. For a hospital left out, this includes all its patients."""
    parts = [("test", test)]
    if "_left_" in method:
        parts.append(("new", train[site[train] == method.split("_")[-1]]))
    return parts


def local_samples(table, pool, site, cfg, seed, fold):
    """Samples of consecutive patients of the new hospital, tested for ATRX first.

    Yields draw, patients, and the ATRX loss of all patients. TCGA has real ATRX results;
    at the other groups they are drawn from the published rates.
    """
    for draw in range(cfg["draws"]):
        rng = np.random.default_rng([seed, fold, draw, SITES.index(site)])
        order = rng.permutation(pool)
        if site == "TCGA":
            lost = (table.atrx_lost == 1).to_numpy(bool, na_value=False)
        else:
            lost = rng.random(len(table)) < np.where(table.y == 1, ATRX_LOSS[1], ATRX_LOSS[0])
        for n in cfg["local_patients"]:
            yield draw, order[:n], lost
