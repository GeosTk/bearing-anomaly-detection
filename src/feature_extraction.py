import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from scipy.signal import periodogram

from .preprocessing import FS, N

FEATURES = ["rms", "std", "kurtosis", "skew", "peak_to_peak", "crest",
            "dominant_hz", "power_low", "power_mid", "power_high"]


def spectrum(x):
    return periodogram(x, fs=FS, window="hann", detrend="constant", scaling="density")


def extract(x):
    f, psd = spectrum(x)
    rms = np.sqrt(np.mean(x**2, axis=1))
    if np.any(x.std(axis=1) == 0):
        raise ValueError("Constant window")
    bands = [psd[:, mask].sum(axis=1) * FS / N for mask in
             (f < 1000, (f >= 1000) & (f < 5000), f >= 5000)]
    values = [rms, x.std(axis=1), kurtosis(x, axis=1), skew(x, axis=1),
              np.ptp(x, axis=1), np.abs(x).max(axis=1) / rms,
              f[1:][psd[:, 1:].argmax(axis=1)], *bands]
    return pd.DataFrame(dict(zip(FEATURES, values)))


def feature_table(blocks, audit):
    table = pd.concat({rid: extract(x) for rid, x in blocks.items()},
                      names=["id", "window"]).reset_index()
    if not np.isfinite(table[FEATURES]).all().all():
        raise ValueError("Nonfinite features")
    return table.join(audit[["condition", "hp"]], on="id")
