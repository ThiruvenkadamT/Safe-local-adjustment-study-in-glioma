"""Image experiments: MRI sequences, region and intensity scaling, hand-made image features,
training settings, and learning curves. All settings are listed in configs/image_settings.json."""

import numpy as np
import pandas as pd

from safeadjust.config import SITES, load_config
from safeadjust.federated import Trainer
from safeadjust.imaging import FEATURE_NAMES, VERSIONS, prepare_all, prepare_variants
from safeadjust.networks import SliceNet, resnet18_weights
from safeadjust.rule import sigmoid
from safeadjust.runs import RunFolder, arguments, groups_by_site, jobs, save, split
from safeadjust.scans import find_scans, patient_table
from safeadjust.stats import auc_or_nan
from safeadjust.tabular import fill_age, fit_forest, fit_logistic

# Columns of the ten simple features that belong to the sequences (the first four are location and size)
SIMPLE_COLUMNS = {
    "all": list(range(10)),
    "t1c": [0, 1, 2, 3, 4, 5],
    "t2": [0, 1, 2, 3, 6, 7],
    "flair": [0, 1, 2, 3, 8, 9],
    "t2flair": [0, 1, 2, 3, 6, 7, 8, 9],
}


def curve_point(y, z):
    p = sigmoid(z)
    loss = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-6, 1)).mean()
    return dict(loss=loss, Brier=((p - y) ** 2).mean(), AUC=auc_or_nan(y, z), mean_p=p.mean())


class Study:
    def __init__(self, cfg, table, arrays):
        self.cfg, self.table, self.arrays = cfg, table, arrays
        self.y, self.site = table.y.values, table.site.values
        self.weights, self.current, self.trainer = resnet18_weights(cfg["pretrained"]), None, None
        self.hand_made = np.nan_to_num(arrays["features"])
        keys = [(v, "all") for v in VERSIONS] + [("base", s) for s in cfg["sequences"] if s != "all"]
        self.fixed = {k: self.images(*k).fixed_features() for k in keys}

    def images(self, version, sequence):
        """Trainer that holds one version of the images. One sequence is repeated on three channels."""
        if self.current != (version, sequence):
            x = self.arrays[version]
            if sequence != "all":
                x = x[:, :, self.cfg["sequences"][sequence]]
            self.trainer = Trainer(self.cfg, x, self.y, self.site, lambda c, rate: SliceNet(c, self.weights, rate))
            self.current = version, sequence
        return self.trainer

    def fit_tabular(self, name, train, seed):
        simple, hand_made = self.arrays["simple"], self.hand_made
        location, mismatch = simple[:, :4], hand_made[:, -3:]
        with_age = np.hstack([fill_age(self.table.age, train), location])
        if name.startswith("fixed-"):
            key = name.removeprefix("fixed-")
            if key in SIMPLE_COLUMNS:
                blocks = [self.fixed["base", key], simple[:, SIMPLE_COLUMNS[key]]]
            else:
                blocks = [self.fixed[key, "all"], simple]
        else:
            blocks = {
                "ageloc": [with_age],
                "radiomics": [hand_made],
                "radiomicsage": [hand_made, with_age],
                "radiomicsforest": [hand_made, location],
                "mismatch": [mismatch],
                "mismatchageloc": [mismatch, with_age],
                "fixedradiomics": [self.fixed["base", "all"], hand_made, location],
            }[name]
        fit = fit_forest if name == "radiomicsforest" else fit_logistic
        return fit(blocks, self.y, train, seed)

    def fit_network(self, name, train, test, left, seed):
        change = dict(self.cfg["networks"][name])
        trainer = self.images(change.pop("version", "base"), change.pop("sequence", "all"))
        algorithm = change.pop("algorithm", "fedavg")
        trainer.cfg = {**self.cfg, **change}
        sites, curve = [h for h in SITES if h != left], []
        parts = {
            "training": train,
            "validation": test[self.site[test] != left],
            "new hospital": test[self.site[test] == left],
        }

        def record(net, r):
            for part, i in parts.items():
                z = trainer.predict(net, i)
                if part == "training":
                    curve.append(pd.DataFrame([dict(part=part, round=r + 1, **curve_point(self.y[i], z))]))
                else:  # one score for each patient, because the folds are joined before the AUC is calculated
                    curve.append(pd.DataFrame(dict(part=part, round=r + 1, y=self.y[i], logit=z)))

        score = trainer.fit(
            groups_by_site(train, self.site, sites),
            seed,
            algorithm,
            sites,
            on_round=record if name in self.cfg["record_curves"] else None,
        )
        return score, pd.concat(curve) if curve else None


def summarize_curves(points):
    """Mean over folds for the training patients; folds joined, then mean over seeds, for the others."""
    keys, scores = ["method", "part", "left", "round"], ["loss", "Brier", "AUC", "mean_p"]
    training = points[points.part == "training"].groupby(keys)[scores].mean().reset_index()
    rows = [
        dict(zip([*keys, "seed"], key), **curve_point(d.y.values, d.logit.values))
        for key, d in points[points.part != "training"].groupby([*keys, "seed"])
    ]
    return pd.concat([training, pd.DataFrame(rows).groupby(keys)[scores].mean().reset_index()])


def main():
    args = arguments(__doc__, "image_settings").parse_args()
    cfg = load_config(args.config)
    table, arrays = prepare_all(patient_table(), find_scans(args.scans), prepare_variants, cfg, f"{args.work}/images")
    study = Study(cfg, table, arrays)
    runs, curves = RunFolder(args.work, "image_settings", cfg), RunFolder(args.work, "image_settings_curves", cfg)
    fast = ["ageloc", "radiomics", "radiomicsage", "radiomicsforest", "mismatch", "mismatchageloc", "fixedradiomics"]
    fast += [f"fixed-{k}" for k in [*cfg["sequences"], *(v for v in VERSIONS if v != "base")]]
    remaining = [(s, f, m, k) for m in fast for k in SITES + ["all"] for s, f, _ in jobs(cfg, [0])]
    remaining += [(s, f, f"net-{m}", k) for m in cfg["networks"] for s, f, k in jobs(cfg, SITES)]
    remaining = [j for j in remaining if not runs.path(j[2], f"left-{j[3]}", f"s{j[0]}", f"f{j[1]}").exists()]
    for done, (seed, fold, method, left) in enumerate(remaining, 1):
        train, test = split(table, cfg["folds"], seed, fold)
        train, run_seed = train[study.site[train] != left], 1000 * seed + fold
        about = dict(method=method, left=left, seed=seed, fold=fold)
        name = method, f"left-{left}", f"s{seed}", f"f{fold}"
        if method.startswith("net-"):
            score, curve = study.fit_network(method.removeprefix("net-"), train, test, left, run_seed)
            if curve is not None:
                save(curve.assign(**about), curves.path(*name))
        else:
            score = study.fit_tabular(method, train, run_seed)
        save(table.loc[test, ["site", "pid", "y"]].assign(logit=score(test), **about), runs.path(*name))
        if done % 25 == 0 or done == len(remaining):
            runs.report(done, len(remaining))
    runs.join("", args.out, "image_settings")
    points = curves.join("", args.out, "training_curves_by_patient")
    summarize_curves(points).to_csv(f"{args.out}/training_curves.csv", index=False)
    features = pd.DataFrame(study.hand_made, columns=FEATURE_NAMES)
    pd.concat([table[["site", "pid", "y"]], features], axis=1).to_csv(f"{args.out}/image_features.csv", index=False)


if __name__ == "__main__":
    main()
