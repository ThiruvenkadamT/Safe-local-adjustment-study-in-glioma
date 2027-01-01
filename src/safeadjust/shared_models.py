"""Saved predictions of the shared models, as a new hospital receives them."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

from .config import ATRX_LOSS, DATA, PREDICTIONS, SITES
from .rule import sigmoid

# Name in the prediction files, file, and name in the result tables
MODELS = {
    "FedAvg": ("main", "fedavg"),
    "FedProx": ("main", "fedprox"),
    "FedBN": ("main", "fedbn"),
    "SCAFFOLD": ("main", "scaffold"),
    "Fixed ResNet-18": ("main", "simple"),
    "Fixed BrainIAC": ("brainiac", "simple"),
    "Trained BrainIAC": ("brainiac", "fedavg"),
}
MAIN_MODELS = [m for m in MODELS if m != "Trained BrainIAC"]
SHIFTS = np.linspace(-8, 8, 161)  # possible shifts of a hospital in the Bayesian methods
FINE_SHIFTS = np.linspace(-25, 25, 1001)  # grid for reading the shift that gives a wanted rate


def read_predictions(name):
    return pd.read_csv(PREDICTIONS / f"{name}.csv.gz", dtype={"pid": str}, low_memory=False)


def patients():
    """Labeled patients with grade, age, tumor location and volume, in the order of the predictions."""
    table = pd.read_csv(DATA / "patients.csv", dtype={"pid": str})
    table = table[table.role == "labeled"].assign(y=lambda d: d.codeleted.astype(int))
    location = pd.read_csv(PREDICTIONS / "tumor_location.csv", dtype={"pid": str}).drop(columns="y")
    return table.merge(location, on=["site", "pid"]).sort_values(["site", "pid"]).reset_index(drop=True)


def log_sigmoid(x):
    return -np.logaddexp(0, -x)


def softmax(x):
    return np.exp(x - logsumexp(x, axis=-1, keepdims=True))


def normal_density(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / sd


def prior_from_training_hospitals(log_likelihoods):
    """Log prior of the shift at a new hospital, given the shifts of the training hospitals."""
    means, spreads = np.linspace(-6, 6, 121), np.linspace(0.05, 4, 40)
    kernel = np.stack([normal_density(SHIFTS[None], means[:, None], s) for s in spreads])
    kernel /= kernel.sum(-1, keepdims=True)
    weight = normal_density(means, 0, 2.5)[None] * np.exp(-0.5 * spreads**2)[:, None]
    for log_likelihood in log_likelihoods:
        weight = weight * (kernel @ softmax(log_likelihood[None])[0])
    density = np.einsum("tm,tma->a", weight, kernel)
    return np.log(density / density.sum() + 1e-300)


def fast_shift(z, rate):
    low, high = -40.0, 40.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if sigmoid(z + middle).mean() < rate else (low, middle)
    return (low + high) / 2


@dataclass
class SharedModel:
    """One trained model at the hospital group that was left out of its training."""

    model: str
    site: str
    seed: int
    fold: int
    raw: np.ndarray  # scores as received
    z: np.ndarray  # scores after scaling learned at the training hospitals
    y: np.ndarray
    lost: np.ndarray | None  # real ATRX loss (TCGA only)
    prior: np.ndarray  # log prior of the shift from the training hospitals
    training_shift: float
    training_rate: float
    training: pd.DataFrame  # scores at the training hospitals

    def __post_init__(self):
        self.rate_by_shift = sigmoid(self.z[:, None] + FINE_SHIFTS[None]).mean(0)

    @property
    def key(self):
        return self.model, self.site, self.seed, self.fold

    def shift_for(self, rate):
        return np.interp(rate, self.rate_by_shift, FINE_SHIFTS)

    def adjusted(self, rate):
        """Probabilities after the shift to one rate, or one row for each of several rates."""
        if np.ndim(rate) == 0:
            return sigmoid(self.z + self.shift_for(rate))
        return sigmoid(self.z[None] + self.shift_for(rate)[:, None])

    def atrx_loss(self, chosen, rng, rates=None):
        """ATRX loss of the chosen patients: real results at TCGA, else drawn from the rates."""
        if self.lost is not None and rates is None:
            return self.lost[chosen]
        rates = rates or ATRX_LOSS
        return rng.random(chosen.shape) < np.where(self.y[chosen] == 1, rates[1], rates[0])


def _prepare(model, site, seed, fold, runs, atrx):
    training = runs[runs.site != site]
    new = runs[(runs.site == site) & (runs.fold == fold)].sort_values("pid")
    others = [s for s in SITES if s != site]
    design = np.column_stack([training.logit.clip(-30, 30)] + [(training.site == s).astype(float) for s in others])
    fit = LogisticRegression(C=1e4, fit_intercept=False, max_iter=5000).fit(design, training.y)
    scale = float(np.clip(fit.coef_[0, 0], 0.05, 3))
    likelihoods = []
    for s in others:
        q = training[training.site == s]
        z = scale * q.logit.clip(-30, 30).values[:, None] + SHIFTS[None]
        likelihoods.append(np.where(q.y.values[:, None] == 1, log_sigmoid(z), log_sigmoid(-z)).sum(0))
    rate = training.y.mean()
    return SharedModel(
        model,
        site,
        seed,
        fold,
        raw=new.logit.values,
        z=scale * new.logit.clip(-30, 30).values,
        y=new.y.values.astype(int),
        lost=new.pid.isin(atrx).values if site == "TCGA" else None,
        prior=prior_from_training_hospitals(likelihoods),
        training_shift=fast_shift(scale * training.logit.clip(-30, 30).values, rate),
        training_rate=rate,
        training=training,
    )


def shared_models(names=MAIN_MODELS):
    """All models (model, site, seed, fold) at the hospital group left out of training."""
    table = pd.read_csv(DATA / "patients.csv", dtype={"pid": str})
    atrx = set(table[(table.site == "TCGA") & (table.atrx_lost == 1)].pid)
    files = {f: read_predictions(f) for f in {MODELS[n][0] for n in names}}
    out = []
    for name in names:
        source, method = MODELS[name]
        for site in SITES:
            runs = files[source][files[source].method == f"{method}_left_{site}"]
            for seed, fold in trained_runs(runs):
                out.append(_prepare(name, site, seed, fold, runs[runs.seed == seed], atrx))
    return out


def trained_runs(runs):
    """All pairs of seed and fold in a prediction file."""
    return sorted({(int(s), int(f)) for s, f in zip(runs.seed, runs.fold)})


def group_sizes(models):
    """Number of patients in each hospital group."""
    sizes = {m.site: len(m.y) for m in models}
    return {s: sizes[s] for s in SITES}


def mean_over_seeds(runs, method, site):
    """Mean probability of each patient over the seeds, each from the run that tested this patient."""
    d = runs[(runs.method == method) & (runs.site == site) & (runs.split == "test")]
    return d.assign(p=sigmoid(d.logit)).groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
