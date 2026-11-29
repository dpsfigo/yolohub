import sys
sys.path.insert(0, "/Users/figo/cv/yolohub-smooth-paste")
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from ultralytics import YOLO
from ultralytics.utils import ops
print("paste_roi_masks file:", ops.paste_roi_masks.__code__.co_filename)
print("smooth default:", ops.paste_roi_masks.__defaults__)
model = YOLO("/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt")
metrics = model.val(
    data="/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml",
    imgsz=640,
    batch=8,
    device="mps",
    workers=0,
    project="/Users/figo/cv/yolohub-smooth-paste/runs/segment",
    name="balloon-roi-smooth-paste",
    exist_ok=True,
)
print("FINAL", "Box", float(metrics.box.map50), float(metrics.box.map), "Mask", float(metrics.seg.map50), float(metrics.seg.map))
print("TRAINING VAL COMPLETE")
