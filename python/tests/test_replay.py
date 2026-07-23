import numpy as np
from connectx.replay import ReplayBuffer, flip_sample


def make_sample(rows=6, cols=7, marker_col=0):
    state = np.zeros((3, rows, cols), dtype=np.float32)
    state[0, 0, marker_col] = 1.0  # a piece at row 0, marker_col in channel 0
    pi = np.zeros(cols, dtype=np.float32)
    pi[marker_col] = 1.0
    z = 1.0
    return state, pi, z


def test_flip_is_horizontal_mirror():
    state, pi, _ = make_sample(cols=7, marker_col=0)
    fs, fpi = flip_sample(state, pi)
    assert fs[0, 0, 6] == 1.0 and fs[0, 0, 0] == 0.0  # moved to the mirror column
    assert fpi[6] == 1.0 and fpi[0] == 0.0


def test_double_flip_is_identity():
    state, pi, _ = make_sample(cols=7, marker_col=2)
    fs, fpi = flip_sample(*flip_sample(state, pi))
    assert np.array_equal(fs, state) and np.array_equal(fpi, pi)


def test_fifo_eviction():
    buf = ReplayBuffer(capacity=3)
    for i in range(5):
        buf.add(*make_sample(marker_col=i % 7))
    assert len(buf) == 3


def test_sample_shapes():
    buf = ReplayBuffer(capacity=100)
    for i in range(20):
        buf.add(*make_sample(marker_col=i % 7))
    rng = np.random.default_rng(0)
    states, pis, zs = buf.sample(8, rng, augment=True)
    assert states.shape == (8, 3, 6, 7)
    assert pis.shape == (8, 7)
    assert zs.shape == (8,)
    assert states.dtype == np.float32
