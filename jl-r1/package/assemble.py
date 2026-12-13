"""Assemble the r1-rs library package as the robot's install takes it: {library/r1.py, library/jane_lib.abi3.so,
library/jane_lib.build.json, models/hand_r1.json, models/resnet18.safetensors}.

    python jl-r1/package/assemble.py --so dist/x86_64/jane_lib.abi3.so --backbone RESNET18.safetensors --out DIR

The extension and its build facts come from ops/build-ext.sh (build.json, shipped as library/jane_lib.build.json:
library/build.json is the name of a night-built library's manifest, another format); the backbone from ops/fetch-backbone.py (its sha256 is
checked here too). Prints the package's content hash.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKBONE_SHA256 = "0f8bfa1e838297c3406917f625daad8223a899326fa3d044066e7c0a3e0d6d45"


def files_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, type=Path)
    ap.add_argument("--backbone", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    got = hashlib.sha256(a.backbone.read_bytes()).hexdigest()
    if got != BACKBONE_SHA256:
        raise SystemExit(f"{a.backbone}: sha256 {got}, want {BACKBONE_SHA256}")
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "library").mkdir(parents=True)
    (a.out / "models").mkdir()
    (a.out / "library" / "__init__.py").write_text("")
    shutil.copyfile(HERE / "r1.py", a.out / "library" / "r1.py")
    shutil.copyfile(a.so, a.out / "library" / "jane_lib.abi3.so")
    info = a.so.parent / "build.json"
    if info.exists():
        shutil.copyfile(info, a.out / "library" / "jane_lib.build.json")
    shutil.copyfile(ROOT / "models" / "hand_r1.json", a.out / "models" / "hand_r1.json")
    shutil.copyfile(a.backbone, a.out / "models" / "resnet18.safetensors")
    print(f"{a.out}: sha256 {files_sha(a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
