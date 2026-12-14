"""Small random histories, so the tests run in seconds and do not need the project data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eventflow.common import CAT_COLS, NUM_COLS  # noqa: E402
from eventflow.data import N_CLASSES, Seq  # noqa: E402

CAT_SIZES = [5, 4, 6, 5, 5]


def random_history(rng, length, sid="S"):
    nums = rng.normal(size=(length, len(NUM_COLS))).astype(np.float32)
    nums[rng.random(nums.shape) < 0.05] = np.nan
    cats = np.stack([rng.integers(1, n, length) for n in CAT_SIZES[:len(CAT_COLS)]], axis=1)
    return Seq(sid, rng.integers(0, N_CLASSES, length), np.cumsum(rng.exponential(1.0, length) + 0.05), cats, nums)


@pytest.fixture
def histories():
    rng = np.random.default_rng(0)
    return [random_history(rng, int(n), f"S{i}") for i, n in enumerate(rng.integers(120, 160, 12))]
