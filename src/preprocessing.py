import numpy as np
import pandas as pd
from scipy.io import loadmat

from .download_data import RAW, STARTS, download

FS = 48000
N = 6000
COUNT = 40


def load_windows():
    download()
    blocks, audit = {}, []
    for condition, start in STARTS.items():
        for hp in range(4):
            rid = start + hp
            key = f"X{rid:03d}_DE_time"
            x = loadmat(RAW / f"{rid}.mat", variable_names=[key])[key].ravel()
            if len(x) < COUNT * N or not np.isfinite(x).all():
                raise ValueError(f"Invalid signal: {key}")
            blocks[rid] = x[:COUNT * N].reshape(COUNT, N)
            audit.append((rid, condition, hp, key, len(x), len(x) - COUNT * N))
    table = pd.DataFrame(audit, columns=["id", "condition", "hp", "channel",
                                         "samples", "unused"]).set_index("id")
    return blocks, table
