#!/usr/bin/env python3
"""Train default YOLO26n-seg RoI 14/28, initialized from official balloon proto detect weights.

Architecture stays default 14/28, P3/P4/P5, light mask head, default BCE mask loss.
The only change is initialization: copy matching backbone / detect tensors from
the official proto balloon best.pt, leave the RoI mask head randomly initialized,
then train 100 epochs under the shared protocol.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable /Users/figo/cv/yolohub install.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils.loss import SegmentLoss26RoI

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
PROTO_WEIGHTS = "/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg-roi.yaml"
RUN_NAME = "balloon-roi-better-box"
EXP_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/better-box")
TRANSFER_JSON = EXP_DIR / "transfer-log.json"
INIT_PT = EXP_DIR / "init-from-proto.pt"


def classify(name: str) -> str:
    if name.startswith("model."):
        rest = name[len("model.") :]
        idx = rest.split(".", 1)[0]
        if idx.isdigit():
            i = int(idx)
            if i < 23:
                return "backbone_neck"
            after = rest.split(".", 1)[1] if "." in rest else ""
            top = after.split(".")[0]
            if top in {"cv2", "one2one_cv2"}:
                return "detect_box"
            if top in {"cv3", "one2one_cv3"}:
                return "detect_cls"
            if top in {"cv4", "one2one_cv4", "proto"}:
                return "proto_mask"
            if top in {"roi_proj", "mask_head"}:
                return "roi_mask"
            return f"head_other:{top}"
    return "other"


def bucket(keys) -> dict[str, int]:
    b: dict[str, int] = defaultdict(int)
    for k in keys:
        b[classify(k)] += 1
    return dict(b)


def adapt_cls_out_to_nc1(model) -> None:
    """Keep the COCO-width hidden cls layers (c3=80) and only change the last 1x1 to nc=1.

    Official balloon proto was itself fine-tuned this way, so this is required for a
    clean detect-head transfer. A yaml-built nc=1 head would shrink the hidden width
    to 64 and would not match proto.
    """
    head = model.model[-1]
    changed = []
    for attr in ("cv3", "one2one_cv3"):
        branch = getattr(head, attr)
        for i, seq in enumerate(branch):
            last = seq[-1]
            if not isinstance(last, nn.Conv2d):
                raise SystemExit(f"{attr}[{i}] last module is {type(last).__name__}, expected Conv2d")
            print(
                f"before adapt {attr}[{i}] last: in={last.in_channels} out={last.out_channels}",
                flush=True,
            )
            if last.out_channels != 1:
                new = nn.Conv2d(last.in_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)
                seq[-1] = new
                changed.append(f"{attr}[{i}] {last.in_channels}->1")
            else:
                changed.append(f"{attr}[{i}] already 1")
    head.nc = 1
    model.nc = 1
    model.names = {0: "balloon"}
    if isinstance(getattr(model, "yaml", None), dict):
        model.yaml["nc"] = 1
    print("adapted cls last layers:", ", ".join(changed), flush=True)


def transfer_backbone_and_detect(dst_model, src_module) -> dict:
    csd = src_module.float().state_dict()
    dsd = dst_model.state_dict()
    transferred, shape_mismatch = [], []
    skipped_src, skipped_dst = [], []
    src_keys, dst_keys = set(csd), set(dsd)
    loaded = {}
    for k in sorted(src_keys & dst_keys):
        group = classify(k)
        if group not in {"backbone_neck", "detect_box", "detect_cls"}:
            # Should not happen: proto mask keys are src-only, RoI mask keys are dst-only.
            shape_mismatch.append({"key": k, "src": list(csd[k].shape), "dst": list(dsd[k].shape), "note": f"unexpected overlap group={group}"})
            continue
        if csd[k].shape == dsd[k].shape:
            loaded[k] = csd[k]
            transferred.append(k)
        else:
            shape_mismatch.append({"key": k, "src": list(csd[k].shape), "dst": list(dsd[k].shape), "group": group})
    skipped_src = sorted(src_keys - dst_keys)
    skipped_dst = sorted(dst_keys - src_keys)

    missing_detect = [
        k
        for k in dsd
        if classify(k) in {"backbone_neck", "detect_box", "detect_cls"} and k not in loaded
    ]
    if shape_mismatch or missing_detect:
        print("TRANSFER NOT CLEAN", flush=True)
        print("shape_mismatch", shape_mismatch, flush=True)
        print("missing_detect", missing_detect, flush=True)
        raise SystemExit("proto→RoI backbone/detect transfer is not clean; refusing to train this recipe")

    dst_model.load_state_dict(loaded, strict=False)

    report = {
        "src_tensors": len(csd),
        "dst_tensors": len(dsd),
        "transferred": len(transferred),
        "transferred_by_group": bucket(transferred),
        "transferred_keys": transferred,
        "skipped_src_only": len(skipped_src),
        "skipped_src_only_by_group": bucket(skipped_src),
        "skipped_src_only_keys": skipped_src,
        "skipped_dst_only": len(skipped_dst),
        "skipped_dst_only_by_group": bucket(skipped_dst),
        "skipped_dst_only_keys": skipped_dst,
        "shape_mismatch": shape_mismatch,
        "note": (
            "Transferred all matching backbone (layers 0-22) and detect box/cls tensors, "
            "including the nc=1 last 1x1 after adapting the RoI cls head to keep hidden width 80. "
            "Skipped proto-only mask modules (cv4 / one2one_cv4 / proto) and left RoI-only "
            "roi_proj / mask_head at random init."
        ),
    }
    print(
        f"Transferred {report['transferred']}/{report['dst_tensors']} destination tensors "
        f"(src had {report['src_tensors']})",
        flush=True,
    )
    print("transferred by group", report["transferred_by_group"], flush=True)
    print("skipped src-only by group (proto mask, expected)", report["skipped_src_only_by_group"], flush=True)
    print("skipped dst-only by group (RoI mask, random init)", report["skipped_dst_only_by_group"], flush=True)
    return report


def assert_default_roi(model) -> None:
    head = model.model[-1]
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    print(
        f"head={type(head).__name__} n_conv={n_conv} roi_size={head.roi_size} "
        f"mask_size={head.mask_size} nl={head.nl} stride={head.stride.tolist()} "
        f"n_roi_proj={len(head.roi_proj)} head_index={len(model.model) - 1} nc={head.nc} "
        f"cls_in={head.cv3[0][-1].in_channels} cls_out={head.cv3[0][-1].out_channels} "
        f"n_params={sum(p.numel() for p in model.parameters())}",
        flush=True,
    )
    if type(head).__name__ != "Segment26RoI":
        raise SystemExit(f"expected Segment26RoI, got {type(head).__name__}")
    if n_conv != 2:
        raise SystemExit(f"must keep the default lightweight mask head (two 3x3 convs), got n_conv={n_conv}")
    if head.roi_size != 14 or head.mask_size != 28:
        raise SystemExit("roi/mask size must stay 14/28")
    if head.nl != 3 or len(head.roi_proj) != 3:
        raise SystemExit("this experiment must stay on P3/P4/P5 only (no P2)")
    if head.nc != 1 or head.cv3[0][-1].out_channels != 1 or head.cv3[0][-1].in_channels != 80:
        raise SystemExit(
            f"expected nc=1 cls last layer with hidden width 80, "
            f"got nc={head.nc} in={head.cv3[0][-1].in_channels} out={head.cv3[0][-1].out_channels}"
        )
    if getattr(SegmentLoss26RoI, "MASK_LOSS", "bce") != "bce":
        raise SystemExit(f"must keep default BCE mask loss, got {SegmentLoss26RoI.MASK_LOSS}")


def on_pretrain_routine_start(trainer):
    head = trainer.model.model[-1]
    last = head.cv3[0][-1]
    o2o = head.one2one_cv3[0][-1]
    print(
        "AFTER TRAINER SETUP "
        f"head={type(head).__name__} nc={head.nc} "
        f"cls_in={last.in_channels} cls_out={last.out_channels} "
        f"o2o_in={o2o.in_channels} o2o_out={o2o.out_channels} "
        f"roi_size={head.roi_size} mask_size={head.mask_size} nl={head.nl} "
        f"n_params={sum(p.numel() for p in trainer.model.parameters())} "
        f"MASK_LOSS={getattr(SegmentLoss26RoI, 'MASK_LOSS', 'bce')}",
        flush=True,
    )
    if last.in_channels != 80 or last.out_channels != 1 or head.nc != 1:
        raise SystemExit(
            "trainer rebuilt a narrow or wrong cls head; detect transfer would not be intact"
        )


def main():
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    print(
        "YOLO26n-seg RoI better-box: init from official balloon proto backbone/detect, "
        "then 100 epochs, no freeze, mask 14/28, no P2, default light mask head, default BCE",
        flush=True,
    )
    print("worktree", ROOT, flush=True)
    import ultralytics
    from ultralytics.utils import loss as loss_mod

    print("ultralytics", ultralytics.__file__, flush=True)
    print("loss module", loss_mod.__file__, flush=True)
    print(f"MASK_LOSS={getattr(SegmentLoss26RoI, 'MASK_LOSS', 'bce')}", flush=True)
    print("proto weights", PROTO_WEIGHTS, flush=True)

    ckpt = torch.load(PROTO_WEIGHTS, map_location="cpu", weights_only=False)
    src = ckpt.get("ema") or ckpt["model"]
    src_head = src.model[-1]
    print(
        f"proto head={type(src_head).__name__} nc={getattr(src, 'nc', None)} "
        f"names={getattr(src, 'names', None)} n_modules={len(src.model)}",
        flush=True,
    )
    if type(src_head).__name__ != "Segment26" or int(getattr(src, "nc", -1)) != 1:
        raise SystemExit("expected official balloon Segment26 proto with nc=1")

    model = YOLO(YAML)
    # Adapt first so the destination cls last layer matches proto (1, 80, 1, 1).
    adapt_cls_out_to_nc1(model.model)
    report = transfer_backbone_and_detect(model.model, src)
    assert_default_roi(model.model)

    TRANSFER_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", TRANSFER_JSON, flush=True)

    # Save the initialized RoI model for the record (not used as a resume checkpoint).
    model.ckpt = {"model": model.model}
    model.ckpt_path = str(INIT_PT)
    model.save(INIT_PT)
    print("WROTE", INIT_PT, flush=True)

    model.add_callback("on_pretrain_routine_end", on_pretrain_routine_start)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        workers=0,
        batch=8,
        freeze=None,
        optimizer="auto",
        pretrained=True,  # seed from the already-loaded transferred model, not yolo26n.pt
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
