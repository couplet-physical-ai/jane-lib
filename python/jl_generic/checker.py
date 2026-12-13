"""The hand checker: P(a person's hand is in the work area) from the top frame, with a bench-relative gate.

Network: the frozen ImageNet ResNet-18 (512 features, `models/resnet18.safetensors`) and a logistic head
(`models/hand.json`: coef, intercept, band, side). Input: RGB, bilinear resize to short side `side`, ImageNet
normalisation, no crop. The device is chosen as the Rust build chooses it (`JL_CHECKER_DEVICE`: `auto`, the default,
is the GPU when one is usable, else the CPU; `cpu`; `gpu`, or fail to load), so both builds run the backbone on the same
device; the device is recorded in the library's version. The forward pass runs in full fp32 (`fp32_forward`): TF32
is off for the convolutions and matrix products while it runs, as the Rust build computes, and the caller's flags are
restored after it.

The gate keeps the running minimum `b` of the raw probability over the last WINDOW ticks it learned from (capped at
B_MAX, once MIN_TICKS ticks are in), and answers `(p - b) / (1 - b)`: a constant bias of an unfamiliar bench is
removed, a hand entering the view still rises above it. It learns only from monitor ticks (never a hold) whose gated
answer is below HAND_GATE and that come more than QUIET_TICKS after a hand was seen, so a hand that stays in view is
never learned as background.
"""
from __future__ import annotations

import json
import math
import os
import struct
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np

WINDOW = 30
MIN_TICKS = 5
B_MAX = 0.3
HAND_GATE = 0.65
QUIET_TICKS = 9          # = ladder.HAND_RECENT_TICKS
NEVER = 2 ** 32 - 1      # ticks since a hand: never seen
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class CheckerError(Exception):
    """The checker could not answer (`kind`: "checker" or "non_finite")."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind = kind


DEVICE_CHOICES = ("auto", "cpu", "gpu")


def device_problem() -> str | None:
    """Why `JL_CHECKER_DEVICE` cannot be read (then `auto` is used), or None (unset, empty or readable), as the Rust
    build's checker settings: the library logs it and counts it as `input`, never silently."""
    v = os.environ.get("JL_CHECKER_DEVICE", "").strip()
    if not v or v.lower() in DEVICE_CHOICES:
        return None
    return f"JL_CHECKER_DEVICE={v!r} is not auto, cpu or gpu; using auto"


def resolve_device(choice: str | None = None) -> str:
    """The torch device of the backbone for `choice` (default: `JL_CHECKER_DEVICE`, else `auto`)."""
    choice = (choice or os.environ.get("JL_CHECKER_DEVICE", "").strip() or "auto").lower()
    if choice == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if choice == "gpu":
        raise CheckerError("checker", "JL_CHECKER_DEVICE=gpu and no usable GPU")
    return "cpu"


# The flags that let fp32 convolutions and matrix products run in TF32 (or another reduced precision), as
# (path under torch.backends, the value that means full fp32). torch >= 2.9 names them `fp32_precision` per backend
# and operator; older torch has the `allow_tf32` booleans. Only the ones this torch has are touched.
_PRECISION_FLAGS = (("cudnn.conv", "fp32_precision", "ieee"), ("cuda.matmul", "fp32_precision", "ieee"),
                    ("mkldnn.conv", "fp32_precision", "ieee"), ("mkldnn.matmul", "fp32_precision", "ieee"))
_LEGACY_FLAGS = (("cudnn", "allow_tf32", False), ("cuda.matmul", "allow_tf32", False))


def _get(obj, attr):
    """obj.attr, or None when this torch has no such flag (older torch's cuBLAS module raises AssertionError, not
    AttributeError, for a name it does not know)."""
    try:
        return getattr(obj, attr)
    except (AttributeError, AssertionError, RuntimeError):
        return None


def _flag_owners(backends, flags):
    """(object, attribute, full-fp32 value) for each flag of `flags` this torch has."""
    out = []
    for path, attr, value in flags:
        obj = backends
        for part in path.split("."):
            obj = _get(obj, part)
            if obj is None:
                break
        if obj is not None and _get(obj, attr) is not None:
            out.append((obj, attr, value))
    return out


@contextmanager
def fp32_forward(backends=None):
    """Full fp32 for the code inside: TF32 off for cuDNN convolutions and CUDA / oneDNN matrix products, the flags
    as they were restored on the way out (also after an error). Nothing else is changed: other models in the process
    keep their own settings outside the call. `backends`: torch.backends (a stand-in in tests)."""
    if backends is None:
        import torch
        backends = torch.backends
    owners = _flag_owners(backends, _PRECISION_FLAGS) or _flag_owners(backends, _LEGACY_FLAGS)
    saved = [(o, a, getattr(o, a)) for o, a, _ in owners]
    try:
        for o, a, v in owners:
            setattr(o, a, v)
        yield
    finally:
        for o, a, v in reversed(saved):
            setattr(o, a, v)


class Gate:
    def __init__(self):
        self.hist: deque = deque(maxlen=WINDOW)
        self.since_hand = NEVER

    def baseline(self) -> float:
        return min(min(self.hist), B_MAX) if len(self.hist) >= MIN_TICKS else 0.0

    def apply(self, p: float, learn: bool) -> float:
        """The gated probability of a raw one; `learn`: a monitor tick (a hold never teaches the gate)."""
        b = self.baseline()
        h = max(0.0, min(1.0, (p - b) / (1.0 - b)))
        hand = h >= HAND_GATE
        self.since_hand = 0 if hand else min(self.since_hand + 1, NEVER)
        if learn and not hand and self.since_hand > QUIET_TICKS:
            self.hist.append(p)
        return h


def read_safetensors(path: Path) -> dict:
    """name -> float32 array (the safetensors layout: header length, JSON header, raw little-endian data)."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            raise ValueError(f"{k}: dtype {v['dtype']}")
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(raw, np.float32, (b - a) // 4, base + a).reshape(v["shape"])
    return out


class HandChecker:
    def __init__(self, models: Path, threads: int = 2, device: str = "cpu"):
        """`device`: a torch device (see `resolve_device`)."""
        import torch
        import torchvision

        torch.set_num_threads(threads)
        models = Path(models)
        h = json.loads((models / "hand.json").read_text())
        self.coef = np.asarray(h["coef"], np.float32)
        self.b = float(h["intercept"])
        self.lo, self.hi = (float(v) for v in h["band"])
        self.side = int(h.get("side", 224))
        net = torchvision.models.resnet18(weights=None)
        sd = {k: torch.from_numpy(v.copy()) for k, v in read_safetensors(models / "resnet18.safetensors").items()}
        net.fc = torch.nn.Identity()
        res = net.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")] + list(res.unexpected_keys)
        if bad:
            raise ValueError(f"backbone tensors do not match: {bad[:4]}")
        self.dev = str(device)
        self.net = net.eval().to(self.dev)

    def prep(self, rgb):
        import torch
        from PIL import Image

        im = Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8)).convert("RGB")
        w, h = im.size
        s = self.side / min(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]

    def raw(self, rgb) -> float:
        """P(hand) before the gate; CheckerError when the frame cannot be read or the answer is not finite."""
        import torch

        try:
            x = self.prep(rgb).to(self.dev)
            with torch.no_grad(), fp32_forward():
                f = self.net(x)[0].float().cpu().numpy()
            z = float(f @ self.coef + self.b)
        except Exception as e:  # noqa: BLE001 - a malformed frame, a model error
            raise CheckerError("checker", repr(e)[:300]) from e
        if not math.isfinite(z):
            raise CheckerError("non_finite", f"logit {z}")
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
