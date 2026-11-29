#!/usr/bin/env python3
"""Re-run model.val on experiment-23 best.pt. Does not retrain."""
import os, sys
from pathlib import Path

ROOT = Path("/Users/figo/cv/yolohub-mask-distill")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO
import ultralytics

WEIGHTS = ROOT / "runs/segment/balloon-proto-mask-distill-1024/weights/best.pt"
DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill")

print("ultralytics", ultralytics.__file__, flush=True)
print("weights", WEIGHTS, flush=True)
model = YOLO(str(WEIGHTS))

for retina, name in ((False, "final-eval-best"), (True, "final-eval-best-retina")):
    print(f"\n===== model.val imgsz=1024 retina_masks={retina} name={name} =====", flush=True)
    metrics = model.val(
        data=DATA,
        imgsz=1024,
        device="mps",
        workers=0,
        batch=8,
        retina_masks=retina,
        project=str(OUT),
        name=name,
        exist_ok=True,
        split="val",
    )
    box = metrics.box
    seg = metrics.seg
    print(
        f"VAL retina={retina}: Box mAP50={box.map50:.6f} mAP50-95={box.map:.6f} "
        f"Mask mAP50={seg.map50:.6f} mAP50-95={seg.map:.6f}",
        flush=True,
    )
print("VAL COMPLETE", flush=True)
