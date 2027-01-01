"""Main run: FedAvg, FedProx, FedBN, SCAFFOLD, pooled and local training of ResNet-18, and the
fixed ResNet-18 with logistic regression. Every model is trained on all groups and with each group left out."""

from functools import partial

import numpy as np
import pandas as pd

from safeadjust.config import SITES, load_config
from safeadjust.federated import Trainer
from safeadjust.imaging import prepare_all, prepare_slices
from safeadjust.networks import SliceNet, resnet18_weights
from safeadjust.runs import RunFolder, arguments, groups_by_site, jobs, save, split, test_parts, training_sites
from safeadjust.scans import find_scans, patient_table
from safeadjust.tabular import fit_logistic

ALGORITHMS = ["fedavg", "fedprox", "fedbn", "scaffold"]


def method_names(algorithms):
    names = [f"{a}_all" for a in algorithms]
    names += [f"{a}_left_{h}" for a in algorithms for h in SITES]
    names += ["central_all"] + [f"tuned_local_{h}" for h in SITES] + ["simple_all"]
    return names + [f"simple_{k}_{h}" for k in ("left", "local") for h in SITES]


def run(args, cfg, name, prepare, trainer_class, make_net, algorithms):
    table, arrays = prepare_all(patient_table(), find_scans(args.scans), prepare, cfg, f"{args.work}/images")
    site = table.site.values
    trainer = trainer_class(cfg, arrays["base"], table.y, site, make_net)
    blocks = [trainer.fixed_features(), arrays["simple"]]
    runs = RunFolder(args.work, name, cfg)
    remaining = [j for j in jobs(cfg, method_names(algorithms)) if not runs.path(j[2], f"s{j[0]}", f"f{j[1]}").exists()]
    for done, (seed, fold, method) in enumerate(remaining, 1):
        train, test = split(table, cfg["folds"], seed, fold)
        sites, run_seed = training_sites(method), 1000 * seed + fold
        groups = groups_by_site(train, site, sites)
        algorithm = method.split("_")[0]
        if algorithm in ("central", "simple"):
            groups = [np.concatenate(groups)]
        if algorithm == "simple":
            score = fit_logistic(blocks, table.y.values, groups[0], run_seed)
        else:
            score = trainer.fit(groups, run_seed, algorithm, sites)
        rows = [
            table.loc[i, ["site", "pid", "y"]].assign(split=part, logit=score(i))
            for part, i in test_parts(method, train, test, site)
        ]
        save(pd.concat(rows).assign(method=method, seed=seed, fold=fold), runs.path(method, f"s{seed}", f"f{fold}"))
        if done % 10 == 0 or done == len(remaining):
            runs.report(done, len(remaining))
    runs.join("", args.out, name)


if __name__ == "__main__":
    args = arguments(__doc__, "main").parse_args()
    cfg = load_config(args.config)
    make_net = partial(lambda weights, c, rate: SliceNet(c, weights, rate), resnet18_weights(cfg["pretrained"]))
    run(args, cfg, "main", prepare_slices, Trainer, make_net, ALGORITHMS)
