"""Nested grouped search. Fit normality on healthy data, calibrate with labels."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.svm import OneClassSVM

from .feature_selection import SETS
from .threshold_optimisation import midpoint

# Two forest designs and three SVM designs, crossed with each feature set.
DESIGNS = {
    "IF": [(100, "auto", 1., .05), (200, 64, .8, .01)],
    "SVM": [(.05, "scale", "rbf"), (.01, .01, "rbf"), (.05, .1, "sigmoid")]
}


def score(train, test, family, design, features):
    params = DESIGNS[family][design]
    if family == "IF":
        trees, samples, fraction, contamination = params
        estimator = IsolationForest(n_estimators=trees, max_samples=samples,
                                    max_features=fraction, contamination=contamination,
                                    random_state=42)
    else:
        nu, gamma, kernel = params
        estimator = OneClassSVM(nu=nu, gamma=gamma, kernel=kernel)
    scale = StandardScaler() if design == 0 else RobustScaler()
    model = make_pipeline(scale, estimator)
    cols = SETS[features]
    model.fit(train.loc[train.condition == "Healthy", cols])
    return -model.decision_function(test[cols])


def search(dev, test, family):
    trials = []
    for design in range(len(DESIGNS[family])):
        for features in SETS:
            scores = pd.Series(index=dev.index, dtype=float)
            for hp in sorted(dev.hp.unique()):
                val = dev.hp == hp
                scores.loc[val] = score(dev[~val], dev[val], family, design, features)
            normal = scores[dev.condition == "Healthy"]
            faults = scores[dev.condition != "Healthy"]
            cut = midpoint(normal, faults)
            trials.append(dict(family=family, design=design, features=features,
                               threshold=cut, fp=int((normal > cut).sum()),
                               fn=int((faults <= cut).sum())))
    best = min(trials, key=lambda t: (t["fn"], t["fp"]))
    best["selected"] = True
    values = score(dev, test, family, best["design"], best["features"])
    return values - best["threshold"], pd.DataFrame(trials).fillna({"selected": False})
