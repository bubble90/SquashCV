"""Measure a small dark candidate's separation from its surroundings."""

import numpy as np

Y, X = np.indices((24, 24))
RADII = (X - 11.5) ** 2 + (Y - 11.5) ** 2
CORE = RADII <= 3.4**2
RING = (RADII >= 6**2) & (RADII < 9**2)
OUTER = (RADII >= 8**2) & (RADII < 11**2)
OCTANT = np.floor((np.arctan2(Y - 11.5, X - 11.5) + np.pi) * 4 / np.pi).astype(int)
SECTORS = [(OCTANT == i) & RING for i in range(8)]


def appearance(patches):
    cur = patches[:, 1].astype(np.float32)
    diff = patches[:, 3].astype(np.float32) - cur
    center = np.percentile(cur[:, CORE], 30, axis=1)
    dark = np.median(cur[:, RING], axis=1) - center
    novelty = np.percentile(diff[:, CORE], 70, axis=1) - np.median(
        diff[:, RING], axis=1
    )
    guard = np.stack([np.median(cur[:, mask], axis=1) for mask in SECTORS])
    surrounding = np.min(guard, axis=0) - center
    activity = np.percentile(np.abs(diff[:, OUTER]), 75, axis=1)
    return np.round(np.column_stack([dark, novelty, surrounding, activity]), 2).tolist()
