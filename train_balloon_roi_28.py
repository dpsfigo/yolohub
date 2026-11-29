from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = "/Users/figo/cv/yolohub/runs/segment"
CFG = "/Users/figo/cv/yolohub/yolo26n-seg-roi-28.yaml"


def main():
    print("YOLO26n-seg RoI 28/56 joint: 100 epochs from yolo26n.pt, no freeze", flush=True)
    model = YOLO(CFG)
    model.load(WEIGHTS)
    head = model.model.model[-1]
    print(f"roi_size={head.roi_size} mask_size={head.mask_size}", flush=True)
    if head.roi_size != 28 or head.mask_size != 56:
        raise SystemExit(f"unexpected sizes: {head.roi_size}/{head.mask_size}")
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-roi-28",
        exist_ok=True,
        workers=0,
        batch=8,
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
