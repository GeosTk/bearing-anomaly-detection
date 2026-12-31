import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from .download_data import ROOT
from .preprocessing import load_windows
from .feature_extraction import feature_table
from .train_model import predict_folds

RESULTS = ROOT / "results"


def metrics(group):
    tn, fp, fn, tp = confusion_matrix(group.fault, group.alarm,
                                      labels=[False, True]).ravel()
    return pd.Series(dict(TN=tn, FP=fp, FN=fn, TP=tp,
                          accuracy=(tn + tp) / len(group),
                          precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                          F1=2 * tp / (2 * tp + fp + fn), FPR=fp / (fp + tn),
                          AUC=roc_auc_score(group.fault, group.score)))


def evaluate(pred):
    folds = pred.groupby(["model", "hp"]).apply(metrics)
    summary = pred.groupby("model").apply(metrics).drop(columns="AUC")
    summary["mean_fold_AUC"] = folds.AUC.groupby(level=0).mean()
    return folds, summary


def run():
    blocks, audit = load_windows()
    table = feature_table(blocks, audit)
    pred = predict_folds(table)
    folds, summary = evaluate(pred)
    RESULTS.mkdir(exist_ok=True)
    for name, df in dict(recordings=audit, features=table, predictions=pred,
                         by_load=folds, model_comparison=summary).items():
        df.to_csv(RESULTS / f"{name}.csv", index=name not in ("features", "predictions"))
    return blocks, audit, table, pred, folds, summary


if __name__ == "__main__":
    print(run()[-1].to_string())
