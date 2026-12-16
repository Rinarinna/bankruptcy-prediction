"""Financial ratio benchmark adapted from bankruptcy_financial_ratios.ipynb."""
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate


def load():
    with (Path(__file__).parents[1] / 'data/ratios.csv').open() as f:
        rows = list(csv.reader(f))
    values = np.asarray(rows[1:], dtype=float)
    return values[:, 1:], values[:, 0].astype(int)


def winsorize(train, *others):
    low, high = np.quantile(train[:, :-1], [.01, .99], axis=0)
    return [np.column_stack((np.clip(x[:, :-1], low, high), x[:, -1]))
            for x in (train, *others)]


def threshold(y, score, target=.8):
    _, recall, cutoffs = precision_recall_curve(y, score)
    return float(cutoffs[np.flatnonzero(recall[:-1] >= target)[-1]])


def index(x):
    # Working capital, retained earnings, ROA, equity and asset turnover.
    return -(x[:, [6, 12, 0, 8, 10]] @ [1.2, 1.4, 3.3, .6, 1.])


def run():
    x, y = load()
    dev, test, yd, yt = train_test_split(x, y, test_size=.3, stratify=y, random_state=42)
    train, val, yr, yv = train_test_split(dev, yd, test_size=.25, stratify=yd, random_state=42)
    train, val, test = winsorize(train, val, test)
    models = {
        'Ratio index': None,
        'Logistic': make_pipeline(StandardScaler(), LogisticRegression(
            class_weight='balanced', C=.5, max_iter=2000)),
        'Boosting': HistGradientBoostingClassifier(max_iter=300, learning_rate=.05,
            max_depth=3, class_weight='balanced', random_state=42),
    }
    rows = []
    for name, model in models.items():
        if model is None:
            v, s = index(val), index(test)
        else:
            model.fit(train, yr)
            v, s = (model.predict_proba(a)[:, 1] for a in (val, test))
        cut = threshold(yv, v)
        rows.append(dict(model=name, **evaluate(yt, s, cut), cutoff=cut,
                         validation_recall=float((v[yv == 1] >= cut).mean())))
    return rows
