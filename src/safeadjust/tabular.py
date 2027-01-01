"""Logistic regression on blocks of features, with the L2 penalty chosen by inner cross-validation."""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PENALTIES = np.logspace(-2, 2, 9)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def fill_age(age, train):
    """Missing ages get the median of the training patients."""
    age = np.array(age, float)
    age[np.isnan(age)] = np.nanmedian(age[train])
    return age[:, None]


def fit_logistic(blocks, y, train, seed):
    """Each block is standardized on the training patients and has the same total weight.
    Returns a scoring function, or None when a class has fewer than two patients."""
    y = np.asarray(y).astype(int)
    folds = min(5, int(y[train].sum()), int((1 - y[train]).sum()))
    if folds < 2:
        return None
    scalers = [StandardScaler().fit(b[train]) for b in blocks]

    def features(i):
        return np.hstack([s.transform(b[i]) / b.shape[1] ** 0.5 for s, b in zip(scalers, blocks)])

    inner = StratifiedKFold(folds, shuffle=True, random_state=seed)
    model = LogisticRegressionCV(Cs=PENALTIES, cv=inner, scoring="neg_log_loss", max_iter=5000)
    model.fit(features(train), y[train])
    return lambda i: model.decision_function(features(i))


def fit_forest(blocks, y, train, seed):
    x = np.hstack(blocks)
    model = RandomForestClassifier(500, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1).fit(
        x[train], y[train]
    )

    def score(i):
        p = np.clip(model.predict_proba(x[i])[:, 1], 0.002, 0.998)
        return np.log(p / (1 - p))

    return score
