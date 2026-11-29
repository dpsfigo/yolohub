from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/yolohub/runs/segment/balloon-roi-stage1/weights/last.pt"
PROJECT = "/Users/figo/cv/yolohub/runs/segment"

def main():
    print("Stage 2: joint finetune from stage-1 last.pt", flush=True)
    model = YOLO(WEIGHTS)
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
