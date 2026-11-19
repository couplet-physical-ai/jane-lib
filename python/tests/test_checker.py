"""The Python build's hand checker: its precision scope, and its answers against the compiled build's.

    python -m pytest python/tests/test_checker.py
    JL_SHIM=DIR_WITH_jane_lib.abi3.so JL_MODELS=MODELS_DIR python -m pytest python/tests/test_checker.py

- `fp32_forward` turns TF32 (and any reduced fp32 precision) off inside and leaves every flag as it was after, also
  after an error: on stand-ins of both torch flag interfaces (no torch needed) and on the installed torch;
- `HandChecker.raw` runs its forward inside it, and a call leaves the process's flags as they were;
- on the replay fixture's frames, on the CPU, the Python build's P(hand) equals the compiled build's within 1e-5, and
  both builds put every frame on the same side of every edge the hooks use (the band, the supervisor's clear gate, the
  hand gate). The two backbones are different fp32 convolution codes (torch's, and the compiled build's Winograd /
  direct ones), so the features differ in the last bits (<= 6e-6 here) and the head (|coef| sums to ~200) turns that
  into <= 6.3e-6 in P (229 frames, median 7e-9; 14 frames above 1e-6). Needs torch + torchvision, the compiled
  extension and the backbone; skipped otherwise.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jl_generic import checker as ck  # noqa: E402

FRAMES = Path(__file__).resolve().parents[2] / "ops/tests/fixtures/replay/frames"
P_TOL = 1e-5
CLEAR_GATE = 0.3   # the supervisor's own (round-1) clear gate on an unsure hold answer


def _precision_api():
    """torch >= 2.9's flags: `fp32_precision` per backend and operator."""
    p = lambda v: SimpleNamespace(fp32_precision=v)  # noqa: E731
    return SimpleNamespace(cudnn=SimpleNamespace(fp32_precision="none", conv=p("tf32"), rnn=p("tf32")),
                           cuda=SimpleNamespace(matmul=p("tf32")),
                           mkldnn=SimpleNamespace(fp32_precision="bf16", conv=p("bf16"), matmul=p("none")))


class _CuBlas(SimpleNamespace):
    """Older torch's cuBLAS flags module: an unknown name raises AssertionError, not AttributeError."""

    def __getattr__(self, name):
        raise AssertionError(f"Unknown attribute {name}")


def _legacy_api():
    """Older torch's flags: the `allow_tf32` booleans."""
    return SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True, enabled=True, deterministic=False),
                           cuda=SimpleNamespace(matmul=_CuBlas(allow_tf32=True)))


def _flags(b) -> dict:
    """Every flag of a stand-in, by path."""
    out = {}

    def walk(o, path):
        for k, v in vars(o).items():
            if isinstance(v, SimpleNamespace):
                walk(v, f"{path}{k}.")
            else:
                out[path + k] = v
    walk(b, "")
    return out


@pytest.mark.parametrize("make,inside", [
    (_precision_api, {"cudnn.conv.fp32_precision": "ieee", "cuda.matmul.fp32_precision": "ieee",
                      "mkldnn.conv.fp32_precision": "ieee", "mkldnn.matmul.fp32_precision": "ieee"}),
    (_legacy_api, {"cudnn.allow_tf32": False, "cuda.matmul.allow_tf32": False}),
], ids=["precision", "legacy"])
def test_fp32_forward_scopes_the_flags(make, inside):
    b = make()
    before = _flags(b)
    with ck.fp32_forward(b):
        during = _flags(b)
    assert during == {**before, **inside}
    assert _flags(b) == before
    with pytest.raises(ValueError), ck.fp32_forward(b):
        raise ValueError("a failing forward")
    assert _flags(b) == before


def _torch_flags(torch) -> dict:
    """The installed torch's precision flags as the process reads them (a getter that refuses is recorded as such)."""
    def read(f):
        try:
            return f()
        except RuntimeError as e:  # torch refuses some legacy reads in some states of the newer flags
            return f"refused: {str(e)[:40]}"
    b = torch.backends
    out = {"cudnn.allow_tf32": read(lambda: b.cudnn.allow_tf32),
           "cuda.matmul.allow_tf32": read(lambda: b.cuda.matmul.allow_tf32),
           "matmul_precision": read(torch.get_float32_matmul_precision)}
    for path in ("cudnn", "cudnn.conv", "cudnn.rnn", "cuda.matmul", "mkldnn", "mkldnn.conv", "mkldnn.matmul"):
        o = b
        for part in path.split("."):
            o = None if o is None else ck._get(o, part)
        v = None if o is None else ck._get(o, "fp32_precision")
        if v is not None:
            out[path] = v
    return out


def test_a_call_runs_in_full_fp32_and_leaves_the_process_flags_as_they_were():
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")

    class Net(torch.nn.Module):
        """Records the flags the forward ran under; 512 zero features."""
        seen: dict = {}

        def forward(self, x):
            Net.seen = _torch_flags(torch)
            return torch.zeros((x.shape[0], 512))

    hc = ck.HandChecker.__new__(ck.HandChecker)
    hc.coef, hc.b, hc.side, hc.dev, hc.net = np.zeros(512, np.float32), 0.0, 32, "cpu", Net()
    before = _torch_flags(torch)
    assert hc.raw(np.zeros((48, 64, 3), np.uint8)) == pytest.approx(0.5)
    assert _torch_flags(torch) == before
    seen = Net.seen
    if "cudnn.conv" in seen:
        assert seen["cudnn.conv"] == "ieee" and seen["cuda.matmul"] == "ieee" and seen["mkldnn.conv"] == "ieee"
    else:
        assert seen["cudnn.allow_tf32"] is False and seen["cuda.matmul.allow_tf32"] is False


def _models(tmp_path) -> Path:
    """JL_MODELS's head as hand.json (the Python build's name; the compiled build reads it first) + the backbone."""
    src = Path(os.environ.get("JL_MODELS", "models"))
    head = next((src / f for f in ("hand.json", "hand_r1.json") if (src / f).is_file()), None)
    if head is None or not (src / "resnet18.safetensors").is_file():
        pytest.skip(f"no head or no resnet18.safetensors in {src}")
    d = tmp_path / "models"
    d.mkdir()
    shutil.copyfile(head, d / "hand.json")
    (d / "resnet18.safetensors").symlink_to((src / "resnet18.safetensors").resolve())
    return d


def test_python_and_compiled_checkers_agree_on_the_cpu(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from PIL import Image
    shim = os.environ.get("JL_SHIM")
    if not shim:
        pytest.skip("JL_SHIM is not set (the compiled extension)")
    models = _models(tmp_path)
    sys.path.insert(0, shim)
    import jane_lib

    monkeypatch.setenv("JL_CHECKER_DEVICE", "cpu")
    rs = jane_lib.HandChecker(str(models), reuse="off")
    py = ck.HandChecker(models, device="cpu")
    edges = (*rs.band(), CLEAR_GATE, ck.HAND_GATE)
    assert (py.lo, py.hi) == rs.band()
    frames = sorted(FRAMES.glob("*.jpg"))
    assert frames
    diffs = []
    for f in frames:
        im = np.ascontiguousarray(np.asarray(Image.open(f).convert("RGB")))
        p_rs, p_py = rs.p_hand(im), py.raw(im)
        diffs.append(abs(p_rs - p_py))
        assert abs(p_rs - p_py) <= P_TOL, f"{f.name}: compiled {p_rs!r}, Python {p_py!r}"
        assert [p_rs >= e for e in edges] == [p_py >= e for e in edges], f"{f.name}: {p_rs!r} vs {p_py!r}"
    print(f"{len(frames)} frames: max |p difference| {max(diffs):.3g}, median {float(np.median(diffs)):.3g}")
