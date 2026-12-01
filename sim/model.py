"""Tiny reference MLP: shared stem + two request-selected output heads.

Pure-Python implementation (numpy is used only if available) so the simulator
has zero hard third-party dependencies.  Weights are generated deterministically
from a seed so every policy and every run compute against the *same* model.
"""
from __future__ import annotations

import math
import random

try:
    import numpy as _np
except ImportError:  # pragma: no cover - fallback path
    _np = None


# Model shape (kept small on purpose: this is a correctness reference, not a
# performance benchmark of real inference).
INPUT_DIM = 16
HIDDEN_DIM = 32
HEAD_DIM = 8
HEAD_IDS = (0, 1)


def _glorot(rng: random.Random, fan_in: int, fan_out: int):
    scale = math.sqrt(6.0 / (fan_in + fan_out))
    return [[rng.uniform(-scale, scale) for _ in range(fan_out)]
            for _ in range(fan_in)]


def _matvec(w, x, b):
    # w is (fan_in, fan_out); compute x @ w + b as plain Python lists.
    fan_in = len(w)
    fan_out = len(w[0])
    out = list(b)
    for i in range(fan_in):
        xi = x[i]
        if xi == 0.0:
            continue
        wi = w[i]
        for j in range(fan_out):
            out[j] += xi * wi[j]
    return out


def _relu(v):
    return [z if z > 0.0 else 0.0 for z in v]


class TinyModel:
    """Deterministic two-layer stem + two linear heads."""

    def __init__(self, seed: int = 20261201):
        rng = random.Random(seed)
        self.w1 = _glorot(rng, INPUT_DIM, HIDDEN_DIM)
        self.b1 = [rng.gauss(0.0, 0.05) for _ in range(HIDDEN_DIM)]
        self.w2 = _glorot(rng, HIDDEN_DIM, HIDDEN_DIM)
        self.b2 = [rng.gauss(0.0, 0.05) for _ in range(HIDDEN_DIM)]
        self.heads = []
        for _ in HEAD_IDS:
            wh = _glorot(rng, HIDDEN_DIM, HEAD_DIM)
            bh = [rng.gauss(0.0, 0.05) for _ in range(HEAD_DIM)]
            self.heads.append((wh, bh))

    # ---- pieces, so the simulator can run stem and head separately --------
    def stem(self, x):
        h1 = _relu(_matvec(self.w1, x, self.b1))
        h2 = _relu(_matvec(self.w2, h1, self.b2))
        return h2

    def head(self, activation, head_id: int):
        wh, bh = self.heads[head_id]
        return _matvec(wh, activation, bh)

    def full_forward(self, x, head_id: int):
        return self.head(self.stem(x), head_id)


def make_inputs(n: int, seed: int = 777):
    """Deterministic request inputs (one vector per request)."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(INPUT_DIM)] for _ in range(n)]


def choose_heads(n: int, seed: int = 4242):
    """50/50 request -> head assignment, deterministic."""
    rng = random.Random(seed)
    return [rng.choice(HEAD_IDS) for _ in range(n)]
