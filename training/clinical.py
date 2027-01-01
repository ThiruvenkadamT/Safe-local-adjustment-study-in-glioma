"""Age and tumor location, a network on top of them, changed training rate, offset training and
longer fine-tuning with a few local patients."""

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
from safeadjust.tabular import fill_age, fit_logistic

TABULAR = ("age", "ageloc", "simple", "simpleage")


def method_names(rates):
    left = [f"left_{h}" for h in SITES]
    names = [f"{b}_{k}" for b in TABULAR for k in ["all"] + left + [f"local_{h}" for h in SITES]]
    names += [f"{a}_{k}" for a in ("fedavg", "onclin", "offset") for k in left]
    names += [f"{a}{round(100 * r)}_{k}" for r in rates for a in ("simplerate", "fedrate") for k in left]
    return names + ["offset_all", "onclin_all"]


def sample_with_rate(train, y, rate, rates, seed):
    """The same number of training patients for all rates, drawn from both training hospitals together."""
    rng = np.random.default_rng([seed, int(1000 * rate)])
    positive, negative = train[y[train] == 1], train[y[train] == 0]
    n = int(min(len(positive) / max(rates), len(negative) / (1 - min(rates))))
    k = int(round(rate * n))
    return np.sort(np.concatenate([rng.choice(positive, k, replace=False), rng.choice(negative, n - k, replace=False)]))


class Study:
    def __init__(self, cfg, table, arrays):
        self.cfg, self.table, self.y, self.site = cfg, table, table.y.values, table.site.values
        weights = resnet18_weights(cfg["pretrained"])
        self.trainer = Trainer(cfg, arrays["base"], table.y, self.site, lambda c, rate: SliceNet(c, weights, rate))
        self.simple, self.location = arrays["simple"], arrays["simple"][:, :4]
        self.features = self.trainer.fixed_features()

    def fit_tabular(self, kind, train, seed, y=None):
        age = fill_age(self.table.age, train)
        blocks = {
            "age": [age],
            "ageloc": [np.hstack([age, self.location])],
            "simple": [self.features, self.simple],
            "simpleage": [self.features, self.simple, age],
        }[kind]
        return fit_logistic(blocks, self.y if y is None else y, train, seed)

    def few_patients(self, score, train, site, seed, fold):
        own, pool, rows = np.where(self.site == site)[0], train[self.site[train] == site], []
        start, shared = self.trainer.snapshot(score.net), score(own)
        for draw, patients, lost in local_samples(self.table, pool, site, self.cfg, seed, fold):
            n, run_seed = len(patients), 1000 * seed + 10 * fold + draw
            labels = self.trainer.y.clone()
            labels[torch.as_tensor(patients[lost[patients]], device=labels.device)] = 0
            rate = float((labels[patients].sum().item() + 0.5) / (n + 1))
            options = {"shared model": shared}
            for epochs in self.cfg["fine_tuning_epochs"]:
                options[f"fine-tuned {epochs}"] = self.trainer.adapt(start, patients, labels, run_seed, epochs)(own)
            for kind in ("ageloc", "simple", "simpleage"):
                local = self.fit_tabular(kind, patients, run_seed, labels.cpu().numpy())
                options[f"local {kind}"] = local(own) if local else np.full(len(own), logit(rate))
            for name, z in options.items():
                rows.append(
                    self.table.loc[own, ["site", "pid", "y"]].assign(
                        logit=z,
                        method=name,
                        used=np.isin(own, patients),
                        new_hospital=site,
                        seed=seed,
                        fold=fold,
                        draw=draw,
                        n=n,
                        rate_all=rate,
                    )
                )
        return pd.concat(rows)

    def fit(self, method, train, seed):
        """Scoring function, number added to each score, and the training patients."""
        algorithm, sites = method.split("_")[0], training_sites(method)
        train = train[np.isin(self.site[train], sites)]
        added = np.zeros(len(self.table))
        if "rate" in algorithm:
            train = sample_with_rate(train, self.y, int(algorithm[-2:]) / 100, self.cfg["training_rates"], seed)
        groups = groups_by_site(train, self.site, sites)
        if algorithm.startswith("simplerate"):
            return self.fit_tabular("simple", train, seed), added, train
        if algorithm in TABULAR:
            return self.fit_tabular(algorithm, train, seed), added, train
        offset = None
        if algorithm == "offset":  # the rate of each hospital is added to its scores during training
            offset = np.zeros(len(self.table))
            for g in groups:
                offset[g] = logit((self.y[g].sum() + 0.5) / (len(g) + 1))
            added[:] = logit(self.y[train].mean())
        elif algorithm == "onclin":  # the network learns what age and location do not explain
            offset = added = self.fit_tabular("ageloc", train, seed)(np.arange(len(self.table)))
        if offset is not None:
            offset = torch.tensor(offset, dtype=torch.float32, device=self.trainer.device)
        return self.trainer.fit(groups, seed, "fedavg", sites, offset=offset), added, train


def main():
    args = arguments(__doc__, "clinical").parse_args()
    cfg = load_config(args.config)
    table, arrays = prepare_all(patient_table(), find_scans(args.scans), prepare_slices, cfg, f"{args.work}/images")
    study = Study(cfg, table, arrays)
    runs, few = RunFolder(args.work, "clinical", cfg), RunFolder(args.work, "clinical_few_patients", cfg)
    names = method_names(cfg["training_rates"])
    remaining = [(s, f, m) for s, f, m in jobs(cfg, names) if not runs.path(m, f"s{s}", f"f{f}").exists()]
    for done, (seed, fold, method) in enumerate(remaining, 1):
        train, test = split(table, cfg["folds"], seed, fold)
        score, added, used = study.fit(method, train, 1000 * seed + fold)
        rows = [
            table.loc[i, ["site", "pid", "y"]].assign(logit=score(i) + added[i], split=part)
            for part, i in test_parts(method, train, test, study.site)
        ]
        if method.startswith("fedavg_left"):
            h = method.split("_")[-1]
            save(study.few_patients(score, train, h, seed, fold), few.path(h, f"s{seed}", f"f{fold}"))
        save(
            pd.concat(rows).assign(
                method=method, seed=seed, fold=fold, train_rate=study.y[used].mean(), train_n=len(used)
            ),
            runs.path(method, f"s{seed}", f"f{fold}"),
        )
        if done % 25 == 0 or done == len(remaining):
            runs.report(done, len(remaining))
    runs.join("", args.out, "clinical")
    few.join("", args.out, "few_patients_clinical")
    location = pd.DataFrame(study.location, columns=["midline", "front_back", "height", "log_volume"])
    pd.concat([table[["site", "pid", "y"]], location], axis=1).to_csv(f"{args.out}/tumor_location.csv", index=False)


if __name__ == "__main__":
    main()
