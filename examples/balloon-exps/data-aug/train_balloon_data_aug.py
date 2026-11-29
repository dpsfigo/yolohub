#!/usr/bin/env python3
"""Train official YOLO26n-seg proto with Copy-Paste and close-up / large-object augs.

Architecture is unchanged: default `yolo26n-seg.yaml` / Segment26, initialized
from yolo26n.pt. The only change versus the official proto 100-epoch balloon
run (balloon-proto-seg) is the training augmentation recipe:

  Official proto baseline (args.yaml):
    copy_paste=0.0, copy_paste_mode=flip, scale=0.5  # i.e. uniform in [0.5, 1.5]
    mosaic=1.0, mixup=0.0, close_mosaic=10, and the rest left at defaults.

  This run (one recipe, one training):
    copy_paste=0.5, copy_paste_mode=mixup   # cross-image Copy-Paste (Ghiasi et al.)
    scale=(0.8, 2.0)                        # bias toward zoom-in / large objects
                                            # vs baseline [0.5, 1.5]
    everything else unchanged, including mosaic=1.0 and close_mosaic=10.

Val is the original 13 images / 50 instances; no extra photos, no val augs.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable
/Users/figo/cv/yolohub install.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg.yaml"
RUN_NAME = "balloon-data-aug"
IMGSZ = 640

# Baseline official proto used scale=0.5 -> [0.5, 1.5]. Tuple form is an
# absolute (min, max) accepted by RandomPerspective / cfg.
SCALE = (0.8, 2.0)
COPY_PASTE = 0.5
COPY_PASTE_MODE = "mixup"


def describe_proto(model, tag: str) -> None:
    head = model.model.model[-1]
    up = head.proto.upsample
    print(
        f"{tag}: head={type(head).__name__} proto={type(head.proto).__name__} "
        f"upsample={type(up).__name__}(k={up.kernel_size}, s={up.stride}, p={up.padding}) "
        f"in_ch={up.in_channels}",
        flush=True,
    )
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    proto = None
    if isinstance(out, tuple):
        for item in out:
            if isinstance(item, tuple) and len(item) >= 2 and torch.is_tensor(item[1]) and item[1].ndim == 4:
                proto = item[1]
                break
            if torch.is_tensor(item) and item.ndim == 4 and item.shape[1] in {32, 16, 8}:
                proto = item
                break
    if proto is None and isinstance(out, dict):
        p = out.get("proto") or (out.get("one2one") or {}).get("proto")
        proto = p[0] if isinstance(p, tuple) else p
    if proto is None:
        print(f"{tag}: could not parse proto from output type={type(out)}", flush=True)
        return
    print(f"{tag}: proto shape={tuple(proto.shape)} (expect N,32,160,160 at imgsz={IMGSZ})", flush=True)
    model.model.train()


def main():
    batch = int(os.environ.get("DATA_AUG_BATCH", "8"))
    print("Official YOLO26n-seg proto + data/aug: 100 epochs from yolo26n.pt, no freeze", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print(f"yaml {YAML}  batch={batch}", flush=True)
    print(
        f"aug recipe: copy_paste={COPY_PASTE} copy_paste_mode={COPY_PASTE_MODE} "
        f"scale={SCALE} (baseline was copy_paste=0.0 / scale=0.5)",
        flush=True,
    )
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    model = YOLO(YAML)
    describe_proto(model, "before_load")
    model.load(WEIGHTS)
    describe_proto(model, "after_load")
    up = model.model.model[-1].proto.upsample
    assert up.kernel_size in {(2, 2), 2} and up.stride in {(2, 2), 2}, up
    assert type(model.model.model[-1]).__name__ == "Segment26", type(model.model.model[-1])

    model.train(
        data=DATA,
        epochs=100,
        imgsz=IMGSZ,
        device="mps",
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        workers=0,
        batch=batch,
        freeze=None,
        optimizer="auto",
        copy_paste=COPY_PASTE,
        copy_paste_mode=COPY_PASTE_MODE,
        scale=SCALE,
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
