"""FI-2010 data loading and windowing (DeepLOB paper, Section III).

FI-2010 file layout: a (149 x N) matrix of whitespace-separated floats.
  rows   0..39  : raw LOB, per level i=1..10 -> [ask price, ask vol, bid price, bid vol]
                  (exactly the paper's Eq. (6) ordering)
  rows  40..143 : hand-crafted features (NOT used by DeepLOB)
  rows 144..148 : labels for horizons k = 10, 20, 30, 50, 100 events; 1=up, 2=stationary, 3=down
Each file concatenates the 5 stocks of that day one after another.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

HORIZONS = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}   # horizon k -> label column
N_LOB = 40
T_WINDOW = 100
CLASS_NAMES = ["Up", "Stationary", "Down"]          # FI-2010 {1,2,3} -> {0,1,2}
TEST_DAYS = ["Day 8", "Day 9", "Day 10"]


def _load_txt(path: Path) -> np.ndarray:
    """Load one FI-2010 txt file, cached as .npy (float32, shape (149, N))."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / (path.stem + ".npy")
    if cache.exists():
        return np.load(cache)
    arr = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64).to_numpy(np.float32)
    np.save(cache, arr)
    return arr


def split_lob_labels(raw: np.ndarray):
    """LOB features (N, 40) and labels for all 5 horizons (N, 5) in {0,1,2}."""
    x = np.ascontiguousarray(raw[:N_LOB, :].T)
    y = raw[-5:, :].T.astype(np.int64) - 1
    assert set(np.unique(y)) <= {0, 1, 2}, "unexpected label values"
    return x, y


def load_fi2010(norm: str = "DecPre", zscore: bool = True, raw_prices: bool = False):
    """Setup 2: train = days 1-7, test = days 8, 9, 10 (one test file per day).

    norm:   "DecPre" (files shipped by the authors) or "ZScore" (if present in data/).
    zscore: standardise each of the 40 features with mean/std of the TRAINING file.
            DecPre is a per-feature linear rescaling of the raw LOB, so this equals z-scoring the
            raw data, i.e. the paper's Z-score input (Sec. III-C). No test information is used.
    raw_prices: return the un-standardised features (for the trading simulation's mid-prices).
    """
    train_raw = _load_txt(DATA_DIR / f"Train_Dst_NoAuction_{norm}_CF_7.txt")
    tests = [_load_txt(DATA_DIR / f"Test_Dst_NoAuction_{norm}_CF_{i}.txt") for i in (7, 8, 9)]
    train = split_lob_labels(train_raw)
    test_days = [split_lob_labels(t) for t in tests]
    # stock boundaries from the raw (un-standardised) prices
    segs = {"train": stock_segments(train[0]), "test": [stock_segments(x) for x, _ in test_days]}
    if raw_prices or not zscore or norm == "ZScore":
        return train, test_days, segs
    mu = train[0].mean(0, keepdims=True)
    sd = train[0].std(0, keepdims=True)
    f = lambda a: ((a - mu) / sd).astype(np.float32)
    return (f(train[0]), train[1]), [(f(x), y) for x, y in test_days], segs


def window_ends(start: int, stop: int, t: int = T_WINDOW) -> np.ndarray:
    """End indices (exclusive) of all full windows inside rows [start, stop).
    Sample uses rows [e-t, e); its label is the label at row e-1."""
    return np.arange(start + t, stop + 1, dtype=np.int64)


def mid_price(x: np.ndarray) -> np.ndarray:
    """Eq. (1): (best ask + best bid) / 2, using columns 0 (ask p1) and 2 (bid p1)."""
    return (x[:, 0] + x[:, 2]) / 2.0


def stock_segments(x: np.ndarray, rel_jump: float = 0.05) -> list[tuple[int, int]]:
    """Each FI-2010 file is 5 stocks concatenated. Detect the boundaries as large relative
    jumps in mid-price (a real tick-to-tick move of >5% does not happen in this data)."""
    mp = mid_price(x)
    jumps = np.where(np.abs(np.diff(mp)) / np.maximum(mp[:-1], 1e-12) > rel_jump)[0] + 1
    bounds = [0, *jumps.tolist(), len(x)]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 0]
