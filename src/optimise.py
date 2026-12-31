"""Run Phase 2 without changing the Phase 1 outputs."""
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .download_data import RAW, download
from .evaluate import RESULTS, evaluate
from .feature_selection import enrich
from .model_tuning import search
from .preprocessing import COUNT, N, load_windows
from .threshold_optimisation import midpoint, robust_z

OUT = RESULTS / "optimisation"
EXTRA = {
    14: {"Inner race": [None, None, 176, 177], "Ball": [189,190,191,192],
         "Outer race": [201,202,203,204]},
    21: {"Inner race": [213,214,215,217], "Ball": [226,227,228,229],
         "Outer race": [238,239,240,241]}
}


def extra_data():
    download("phase2_sha256.txt")
    blocks, rows = {}, []
    for size, conditions in EXTRA.items():
        for label, ids in conditions.items():
            for hp, rid in enumerate(ids):
                if rid is None:
                    continue
                key = f"X{rid}_DE_time"
                x = loadmat(RAW / f"{rid}.mat", variable_names=[key])[key].ravel()
                if len(x) < COUNT*N or not np.isfinite(x).all():
                    raise ValueError(key)
                blocks[rid] = x[:COUNT*N].reshape(COUNT, N)
                rows.append((rid, label, hp, size))
    audit = pd.DataFrame(rows, columns=["id","condition","hp","mil"]).set_index("id")
    return enrich(blocks, audit).join(audit.mil, on="id")


def predictions(frame, name, margin):
    data = frame[["id","hp","window","condition","mil"]].copy()
    return data.assign(model=name, score=np.asarray(margin), alarm=np.asarray(margin)>0,
                       fault=frame.condition.ne("Healthy"))


def split(base, hp):
    dev = base[base.hp != hp]
    test = base[base.hp == hp]
    assert set(dev.id).isdisjoint(test.id)
    return dev, test


def run():
    OUT.mkdir(exist_ok=True)
    base = enrich(*load_windows())
    base["mil"] = np.where(base.condition.eq("Healthy"), 0, 7)
    extra = extra_data()
    before = pd.read_csv(RESULTS / "predictions.csv")
    before["mil"] = np.where(before.fault, 7, 0)
    rows, tuning, known, limits, local_extra = [before], [], [], [], []
    for hp in range(4):
        dev, original = split(base, hp)
        test = pd.concat([original, extra[extra.hp == hp]], ignore_index=True)
        healthy = dev.loc[dev.condition == "Healthy", "rms"]
        faulty = dev.loc[dev.condition != "Healthy", "rms"]
        cut = midpoint(healthy, faulty)
        limits.append(dict(hp=hp, maximum=healthy.max(), minimum_fault=faulty.min(),
                           midpoint=cut, p99=healthy.quantile(.99)))
        margins = {"RMS midpoint": test.rms - cut,
                   "RMS maximum": test.rms - healthy.max(),
                   "RMS p99": test.rms - healthy.quantile(.99)}
        z = robust_z(healthy, test.rms)
        for k in [3, 5, 8, 12]:
            margins[f"MAD {k}"] = z - k
        for family in ["IF","SVM"]:
            margins[family], grid = search(dev, test, family)
            tuning.append(grid.assign(hp=hp))
        # Combine signs only. The two numerical scales are not comparable.
        for op, combine in [("AND", np.logical_and), ("OR", np.logical_or)]:
            alarm = combine(margins["IF"] > 0, margins["RMS midpoint"] > 0)
            margins[op] = np.where(alarm, 1., -1.)
        rows.extend(predictions(test, name, margin) for name, margin in margins.items())

        # Same-run demonstration with a 0.5 s gap after calibration.
        ref = original[(original.condition == "Healthy") & (original.window < 16)]
        new_faults = extra[extra.hp == hp]
        local_extra.append(predictions(new_faults, "Local MAD 5",
                                       robust_z(ref.rms, new_faults.rms)-5))
        late = original[original.window >= 20]
        known.append(predictions(late, "Local MAD 5", robust_z(ref.rms, late.rms)-5))
        known.append(predictions(late, "RMS midpoint", late.rms-cut))
        known.append(before[(before.hp == hp) & (before.window >= 20)])

    all_scores = pd.concat(rows, ignore_index=True)
    pooled = all_scores[all_scores.mil <= 7]
    folds, summary = evaluate(pooled)
    summary["FPR_0hp"] = folds.xs(0, level="hp").FPR
    local = pd.concat(known, ignore_index=True)
    external = pd.concat([all_scores[all_scores.mil > 7], *local_extra], ignore_index=True)
    stress = external.groupby(["model","mil","condition"]).alarm.agg(["sum","size","mean"])
    for name, df in {"performance_comparison":summary, "by_load":folds,
                     "stress_recall":stress, "known_load":evaluate(local)[1],
                     "known_by_load":evaluate(local)[0]}.items():
        df.to_csv(OUT / f"{name}.csv")
    for name, df in {"scores":all_scores, "local_stress":pd.concat(local_extra), "known_scores":local, "features":base,
                     "limits":pd.DataFrame(limits), "search":pd.concat(tuning)}.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    print(summary.round(4).to_string())
    print(external.groupby("model").alarm.sum())


if __name__ == "__main__":
    run()
