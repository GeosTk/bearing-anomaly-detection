"""Add scale-independent spectral descriptors to the original feature table."""
import numpy as np
from scipy.special import entr

from .feature_extraction import FEATURES, feature_table, spectrum

SETS = {"full": FEATURES,
        "compact": ["rms", "kurtosis", "crest", "entropy", "mid_fraction"],
        "shape": ["kurtosis", "crest", "skew", "entropy", "mid_fraction"]}


def enrich(blocks, audit):
    table = feature_table(blocks, audit)
    entropy = []
    for x in blocks.values():
        _, p = spectrum(x)
        prob = p / p.sum(axis=1, keepdims=True)
        entropy.extend(entr(prob).sum(axis=1) / np.log(p.shape[1]))
    table["entropy"] = entropy
    table["mid_fraction"] = table.power_mid / table.filter(regex="^power_").sum(axis=1)
    return table
