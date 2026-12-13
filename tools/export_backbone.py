"""Export the checker's backbone (a torchvision resnet18 state dict, .pth) to safetensors for the Rust checker.

    python tools/export_backbone.py SRC.pth OUT.safetensors

Keeps every tensor but the classifier (fc.*) and the batch-norm step counters; float32, contiguous.
"""
import sys

import torch
from safetensors.torch import save_file


def main(src: str, out: str) -> None:
    sd = torch.load(src, map_location="cpu", weights_only=True)
    keep = {k: v.detach().to(torch.float32).contiguous() for k, v in sd.items()
            if not k.startswith("fc.") and not k.endswith("num_batches_tracked")}
    save_file(keep, out)
    print(f"{len(keep)} tensors -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
