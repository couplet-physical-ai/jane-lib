"""Assemble the library packages (`{library/r1.py, models/*}`, as install_library takes them).

    python assemble.py --models MODELS_DIR --out OUT_DIR [--so jane_lib.abi3.so]

OUT_DIR/generic-py: the Python build (library/jl_generic/), OUT_DIR/generic-rs: the compiled build (the x86_64 abi3
extension given by --so). Both carry the same bridge.py and models/ (hand.json, resnet18.safetensors).
OUT_DIR/hybrid-rs (with --so): the compiled hybrid (package/hybrid_rs.py: the round-1 port for its own procedure, the
generic library for every other), with generic-rs's files and the round-1 port's head as well (models/hand_r1.json,
the same head as hand.json).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def files_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:8]


def common(dst: Path, models: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "library").mkdir(parents=True)
    (dst / "models").mkdir()
    (dst / "library" / "__init__.py").write_text("")
    shutil.copy2(HERE / "bridge.py", dst / "library" / "bridge.py")
    shutil.copy2(HERE / "package" / "test_library.py", dst / "library" / "test_library.py")
    head = models / "hand.json" if (models / "hand.json").exists() else models / "hand_r1.json"
    shutil.copyfile(head, dst / "models" / "hand.json")
    shutil.copyfile(models / "resnet18.safetensors", dst / "models" / "resnet18.safetensors")


def hybrid(dst: Path, models: Path, so: Path) -> None:
    """The hybrid-rs package: generic-rs's layout with the hybrid loader, plus the round-1 port's head name."""
    common(dst, models)
    shutil.copy2(HERE / "package" / "hybrid_rs.py", dst / "library" / "r1.py")   # the supervisor's slot name
    shutil.copyfile(so, dst / "library" / "jane_lib.abi3.so")
    shutil.copyfile(dst / "models" / "hand.json", dst / "models" / "hand_r1.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--so", type=Path)
    a = ap.parse_args()
    py = a.out / "generic-py"
    common(py, a.models)
    shutil.copy2(HERE / "package" / "generic_py.py", py / "library" / "r1.py")   # r1.py: the supervisor's slot name
    for pkg in ("jl_generic", "jl_tasks"):
        shutil.copytree(HERE / pkg, py / "library" / pkg, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"{py} sha {files_sha(py)}")
    if a.so is not None:
        rs = a.out / "generic-rs"
        common(rs, a.models)
        shutil.copy2(HERE / "package" / "generic_rs.py", rs / "library" / "r1.py")   # the supervisor's slot name
        shutil.copyfile(a.so, rs / "library" / "jane_lib.abi3.so")
        print(f"{rs} sha {files_sha(rs)}")
        hy = a.out / "hybrid-rs"
        hybrid(hy, a.models, a.so)
        print(f"{hy} sha {files_sha(hy)}")


if __name__ == "__main__":
    main()
