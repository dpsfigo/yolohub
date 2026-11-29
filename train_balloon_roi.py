from pathlib import Path
from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = "/Users/figo/cv/yolohub/runs/segment"

def main():
    model = YOLO("yolo26n-seg-roi.yaml")
    model.load(WEIGHTS)
    head_index = len(model.model.model) - 1
    freeze = list(range(head_index)) + model.model.model[-1].mask_only_freeze(head_index)
    print(f"Stage 1: freeze {len(freeze)} layers, train mask head only", flush=True)
    model.train(
        data=DATA,
        epochs=50,
        imgsz=640,
        freeze=freeze,
        device="mps",
        project=PROJECT,
        name="balloon-roi-stage1",
        exist_ok=True,
        workers=0,
        batch=8,
    )
    print("Stage 2: joint finetune", flush=True)
    model.train(
        data=DATA,
        epochs=50,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-roi-stage2",
        exist_ok=True,
        workers=0,
        batch=8,
    )
    print("TRAINING COMPLETE", flush=True)

if __name__ == "__main__":
    main()
