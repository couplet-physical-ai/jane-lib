"""The hand checker: P(a person's hand is in the work area) from the top frame, with a bench-relative gate.

Network: the frozen ImageNet ResNet-18 (512 features) and a logistic head (`models/hand.json`: coef, intercept,
band, side). The gate keeps the running minimum `b` of the raw probability over the last WINDOW ticks (capped at
B_MAX) once MIN_TICKS ticks are in, and answers `(p - b) / (1 - b)`: a constant bias of an unfamiliar bench is
removed, a hand entering the view still rises above it.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

WINDOW = 30
MIN_TICKS = 5
B_MAX = 0.6


class Gate:
    def __init__(self):
        self.hist: deque = deque(maxlen=WINDOW)

    def __call__(self, p: float) -> float:
        b = min(min(self.hist), B_MAX) if len(self.hist) >= MIN_TICKS else 0.0
        self.hist.append(p)
        return max(0.0, min(1.0, (p - b) / (1.0 - b)))


class HandChecker:
    def __init__(self, models: Path, threads: int = 2):
        import torch

        from learning.novel.judges import r18

        torch.set_num_threads(threads)
        h = json.loads((Path(models) / "hand.json").read_text())
        self.coef = np.asarray(h["coef"], np.float32)
        self.b = float(h["intercept"])
        self.lo, self.hi = (float(v) for v in h["band"])
        self.side = int(h.get("side", 224))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = r18().to(self.dev)

    def raw(self, rgb) -> float:
        import torch

        from learning.novel.judges import r18_prep

        with torch.no_grad():
            f = self.net(r18_prep(rgb, self.side).to(self.dev))[0].float().cpu().numpy()
        return float(1.0 / (1.0 + np.exp(-(f @ self.coef + self.b))))
