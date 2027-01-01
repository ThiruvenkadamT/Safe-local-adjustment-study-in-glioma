"""Pooled network, local training with the same number of passes, other uses of a few local patients,
and predictions for patients without a 1p/19q result."""

import numpy as np
import pandas as pd
import torch

from safeadjust.config import SITES, load_config
from safeadjust.federated import Trainer
from safeadjust.imaging import prepare_all, prepare_slices
from safeadjust.networks import SliceNet, resnet18_weights
from safeadjust.rule import logit
from safeadjust.runs import (
    RunFolder,
    arguments,
    groups_by_site,
    jobs,
    local_samples,
    save,
    split,
    test_parts,
    training_sites,
)
from safeadjust.scans import find_scans, patient_table
from safeadjust.tabular import fit_logistic


def few_patients(trainer, score, table, blocks, train, site, cfg, seed, fold):
    """Every option is trained on the same local patients and scored on all patients of the hospital."""
    y = table.y.values
    own = np.where((table.site == site) & (y >= 0))[0]
    pool = train[table.site.values[train] == site]
    shared, start, rows = score(own), trainer.snapshot(score.net), []
    tested_table = table[y >= 0]
    for draw, patients, lost in local_samples(tested_table, pool, site, cfg, seed, fold):
        n, run_seed = len(patients), 1000 * seed + 10 * fold + draw
        untested, tested = patients[lost[patients]], patients[~lost[patients]]
        labels = trainer.y.clone()
        labels[torch.as_tensor(untested, device=labels.device)] = 0  # untested after ATRX loss: counted as intact
        positive = float(y[tested].sum())
        rate, rate_tested = (positive + 0.5) / (n + 1), (positive + 0.5) / (len(tested) + 1)
        tuning, epochs = cfg["fine_tuning_epochs"], cfg["local_training_epochs"]
        local = fit_logistic(blocks, labels.cpu().numpy(), patients, run_seed)
        options = {
            "shared model": shared,
            "fine-tuned, untested as intact": trainer.adapt(start, patients, labels, run_seed, tuning)(own),
            "trained on these patients only": trainer.adapt(None, patients, labels, run_seed, epochs, rate)(own),
            "fixed features, these patients only": local(own) if local else np.full(len(own), logit(rate)),
        }
        if len(tested) >= 4:
            options["fine-tuned, untested left out"] = trainer.adapt(start, tested, trainer.y, run_seed, tuning)(own)
        for name, z in options.items():
            rows.append(
                table.loc[own, ["site", "pid", "y"]].assign(
                    logit=z,
                    method=name,
                    used=np.isin(own, patients),
                    new_hospital=site,
                    seed=seed,
                    fold=fold,
                    draw=draw,
                    n=n,
                    rate_all=rate,
                    rate_tested=rate_tested,
                )
            )
    return pd.concat(rows)


def main():
    args = arguments(__doc__, "comparisons").parse_args()
    cfg = load_config(args.config)
    patients = pd.concat([patient_table(), patient_table("untested").assign(y=-1)], ignore_index=True)
    table, arrays = prepare_all(patients, find_scans(args.scans), prepare_slices, cfg, f"{args.work}/images")
    site, labeled = table.site.values, table[table.y >= 0]
    untested = np.where(table.y < 0)[0]
    weights = resnet18_weights(cfg["pretrained"])
    trainer = Trainer(cfg, arrays["base"], table.y.clip(0), site, lambda c, rate: SliceNet(c, weights, rate))
    blocks = [trainer.fixed_features(), arrays["simple"]]
    runs, few = RunFolder(args.work, "comparisons", cfg), RunFolder(args.work, "comparisons_few_patients", cfg)
    names = [f"{a}_{h}" for h in SITES for a in ("fedavg_left", "central_left", "simple_left", "local30")]
    remaining = [
        (s, f, m) for s, f, m in jobs(cfg, ["fedavg_all"] + names) if not runs.path(m, f"s{s}", f"f{f}").exists()
    ]
    for done, (seed, fold, method) in enumerate(remaining, 1):
        train, test = split(labeled, cfg["folds"], seed, fold)
        algorithm, run_seed = method.split("_")[0], 1000 * seed + fold
        sites = training_sites(method)
        groups = groups_by_site(train, site, sites)
        if algorithm != "fedavg":
            groups = [np.concatenate(groups)]
        if algorithm == "simple":
            score = fit_logistic(blocks, table.y.values, groups[0], run_seed)
        else:
            score = trainer.fit(groups, run_seed, "fedavg", sites, epochs=cfg["local_training_epochs"])
        parts = test_parts(method, train, test, site) + ([("untested", untested)] if len(untested) else [])
        rows = [
            table.loc[i, ["site", "pid", "y"]].assign(
                split=part, logit=score(i), grade=table.grade[i].where(table.y[i] < 0, 0)
            )
            for part, i in parts
        ]
        if method.startswith("fedavg_left"):
            h = method.split("_")[-1]
            save(
                few_patients(trainer, score, table, blocks, train, h, cfg, seed, fold),
                few.path(h, f"s{seed}", f"f{fold}"),
            )
        save(pd.concat(rows).assign(method=method, seed=seed, fold=fold), runs.path(method, f"s{seed}", f"f{fold}"))
        if done % 5 == 0 or done == len(remaining):
            runs.report(done, len(remaining))
    runs.join("", args.out, "comparisons")
    few.join("", args.out, "few_patients_comparisons")


if __name__ == "__main__":
    main()
