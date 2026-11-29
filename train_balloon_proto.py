from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = "/Users/figo/cv/yolohub/runs/segment"

def main():
    print("Official YOLO26n-seg proto: 100 epochs from yolo26n.pt", flush=True)
    model = YOLO("yolo26n-seg.yaml")
    model.load(WEIGHTS)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-proto-seg",
        exist_ok=True,
        workers=0,
        batch=8,
    )
    print("TRAINING COMPLETE", flush=True)

if __name__ == "__main__":
    main()
