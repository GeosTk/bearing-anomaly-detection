"""Thresholds use development data only. Larger scores mean more abnormal."""
import numpy as np


def midpoint(healthy, faults):
    upper, lower = np.max(healthy), np.min(faults)
    if upper < lower:
        return (upper + lower) / 2
    return np.nextafter(float(lower), -np.inf)


def robust_z(reference, values):
    center = np.median(reference)
    scale = 1.4826 * np.median(np.abs(reference - center))
    if scale <= 0:
        raise ValueError("Zero MAD in calibration")
    return (values - center) / scale
