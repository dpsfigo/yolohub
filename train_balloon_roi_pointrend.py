from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = "/Users/figo/cv/yolohub/runs/segment"
CFG = "/Users/figo/cv/yolohub/yolo26n-seg-roi-pointrend.yaml"


def main():
    print("YOLO26n-seg RoI 28/56 + PointRend: 100 epochs from yolo26n.pt, no freeze", flush=True)
    model = YOLO(CFG)
    model.load(WEIGHTS)
    head = model.model.model[-1]
    print(
        f"head={type(head).__name__} roi_size={head.roi_size} mask_size={head.mask_size} "
        f"pointrend={head.pointrend} render_size={getattr(head, 'render_size', None)}",
        flush=True,
    )
    if (
        type(head).__name__ != "Segment26RoIPR"
        or head.roi_size != 28
        or head.mask_size != 56
        or not head.pointrend
        or getattr(head, "render_size", None) != 112
    ):
        raise SystemExit(f"unexpected head: {type(head).__name__} {head.roi_size}/{head.mask_size}/{head.pointrend}")
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-roi-pointrend",
        exist_ok=True,
        workers=0,
        batch=8,
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
