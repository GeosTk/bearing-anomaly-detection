import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .feature_extraction import FEATURES


def predict_folds(table):
    rows = []
    healthy = table.condition.eq("Healthy")
    for hp in range(4):
        train = table[healthy & table.hp.ne(hp)]
        test = table[table.hp.eq(hp)]
        assert set(train.id).isdisjoint(test.id)
        models = {
            "Isolation Forest": IsolationForest(n_estimators=300, contamination=.05,
                                                random_state=42),
            "One-Class SVM": OneClassSVM(nu=.05, gamma="scale"),
        }
        for name, estimator in models.items():
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(train[FEATURES])
            scores = -model.decision_function(test[FEATURES])
            out = test[["id", "window", "condition", "hp"]].copy()
            rows.append(out.assign(model=name, score=scores, alarm=scores > 0,
                                   fault=test.condition.ne("Healthy")))
    return pd.concat(rows, ignore_index=True)
