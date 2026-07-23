from collections import deque

import numpy as np


def flip_sample(state: np.ndarray, pi: np.ndarray):
    """Horizontal mirror: reverse the width (column) axis of the state and pi."""
    return np.ascontiguousarray(state[:, :, ::-1]), np.ascontiguousarray(pi[::-1])


class ReplayBuffer:
    """FIFO buffer of (state, pi, z) with optional horizontal-flip augmentation."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buf = deque(maxlen=capacity)

    def add(self, state: np.ndarray, pi: np.ndarray, z: float):
        self._buf.append(
            (state.astype(np.float32), pi.astype(np.float32), np.float32(z))
        )

    def __len__(self):
        return len(self._buf)

    def sample(self, batch_size: int, rng: np.random.Generator, augment: bool = True):
        idx = rng.integers(0, len(self._buf), size=batch_size)
        states, pis, zs = [], [], []
        for i in idx:
            s, p, z = self._buf[int(i)]
            if augment and rng.random() < 0.5:
                s, p = flip_sample(s, p)
            states.append(s)
            pis.append(p)
            zs.append(z)
        return (
            np.stack(states).astype(np.float32),
            np.stack(pis).astype(np.float32),
            np.asarray(zs, dtype=np.float32),
        )
