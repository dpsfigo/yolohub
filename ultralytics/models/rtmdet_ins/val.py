# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLO-style validator for the ported RTMDet-Ins (official preprocess, official NMS)."""
from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER, RANK, TQDM, colorstr
from ultralytics.utils.metrics import ConfusionMatrix, SegmentMetrics, box_iou, mask_iou
from ultralytics.utils.ops import scale_boxes
from ultralytics.utils.torch_utils import select_device, unwrap_model

from .data import YOLOSegRTMDetDataset, collate_rtmdet_batch
from .detector import RTMDetInsDetector, build_rtmdet_ins_m
from .plots import plot_val_labels, plot_val_preds


def _match_predictions(pred_classes, true_classes, iou, iouv) -> torch.Tensor:
    """Greedy one-to-one match at each IoU threshold (Ultralytics non-scipy policy)."""
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
    correct_class = true_classes[:, None] == pred_classes
    iou = (iou * correct_class).cpu().numpy()
    thresholds = iouv.cpu().numpy() if torch.is_tensor(iouv) else np.asarray(iouv)
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, range(len(thresholds))] >= thresholds
        matched[k, range(len(thresholds))] |= correct[j]
    return torch.from_numpy(correct)


def _to_device_gt(gt, device):
    gt.bboxes = gt.bboxes.to(device)
    gt.labels = gt.labels.to(device)
    gt.masks = gt.masks.to(device)
    return gt


class RTMDetInsValidator:
    """Validate RTMDet-Ins with official Resize+Pad images and YOLO-seg metric keys."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        self.dataloader = dataloader
        self.save_dir = Path(save_dir) if save_dir is not None else Path("runs/segment")
        self.args = args
        self.callbacks = _callbacks or {}
        self.data = None
        self.device = None
        self.names = {}
        self.iouv = torch.linspace(0.5, 0.95, 10)
        self.niou = self.iouv.numel()
        self.metrics = SegmentMetrics()
        self.confusion_matrix = None
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self.plots = {}
        self.training = False
        self.loss = {}

    def on_plot(self, name, data=None):
        self.plots[Path(name)] = {"data": data}

    def __call__(self, trainer=None, model=None, **kwargs):
        self.training = trainer is not None
        names = None
        if trainer is not None:
            self.device = trainer.device
            self.data = trainer.data
            self.args = trainer.args if self.args is None else self.args
            self.save_dir = Path(trainer.save_dir)
            self.dataloader = self.dataloader or trainer.test_loader
            model = trainer.ema.ema if trainer.ema is not None else unwrap_model(trainer.model)
            names = trainer.data.get("names")
        else:
            device = select_device(getattr(self.args, "device", None) if self.args is not None else None)
            self.device = device
            model = self._load_model(model)
            if self.data is None and self.args is not None and getattr(self.args, "data", None):
                self.data = check_det_dataset(self.args.data)
            if self.dataloader is None:
                if self.data is None:
                    raise ValueError("RTMDetInsValidator needs data= or a dataloader")
                imgsz = int(getattr(self.args, "imgsz", 1024) or 1024)
                batch = int(getattr(self.args, "batch", 2) or 2)
                split = getattr(self.args, "split", "val") or "val"
                yaml_path = self.args.data
                dataset = YOLOSegRTMDetDataset(yaml_path, split=split, imgsz=imgsz, flip_prob=0.0, training=False)
                self.dataloader = DataLoader(
                    dataset, batch_size=batch, shuffle=False, num_workers=0, collate_fn=collate_rtmdet_batch, pin_memory=False
                )
                names = dataset.cfg.get("names")
            if names is None and self.data is not None:
                names = self.data.get("names")

        model = unwrap_model(model).to(self.device)
        model.eval()
        self.names = names or getattr(model, "names", {0: "object"})
        self.metrics = SegmentMetrics(names=self.names)
        self.metrics.keys  # ensure property access works
        self.confusion_matrix = ConfusionMatrix(names=self.names, save_matches=False)
        self.iouv = self.iouv.to(self.device)

        plots = bool(getattr(self.args, "plots", True)) if self.args is not None else True
        # During mid-training val, only plot on the last epoch / possible early-stop, matching BaseValidator.
        if self.training and trainer is not None:
            plots = plots and (trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1))

        seen = 0
        loss_acc = {}
        n_batches = 0
        bar = TQDM(self.dataloader, desc=colorstr("val: "), total=len(self.dataloader))
        for batch_i, batch in enumerate(bar):
            batch = self._preprocess(batch)
            imgs = batch["img"]
            metas = batch["img_metas"]
            with torch.no_grad():
                if self.training:
                    try:
                        total, items = model.loss(batch)
                        for k, v in items.items():
                            loss_acc[k] = loss_acc.get(k, 0.0) + float(v)
                    except Exception as e:
                        LOGGER.warning(f"RTMDet-Ins val loss skipped: {e}")
                # Metrics use original-image coordinates (rescale=True).
                pred_ori = model.predict(imgs, metas, rescale=True)
                pred_pad = None
                if plots and batch_i < 3:
                    pred_pad = model.predict(imgs, metas, rescale=False)

            self._update_metrics(pred_ori, batch)
            n_batches += 1
            seen += imgs.shape[0]
            if plots and batch_i < 3 and RANK in {-1, 0}:
                plot_val_labels(batch, self.save_dir / f"val_batch{batch_i}_labels.jpg", names=self.names)
                plot_val_preds(
                    batch,
                    pred_pad if pred_pad is not None else pred_ori,
                    self.save_dir / f"val_batch{batch_i}_pred.jpg",
                    names=self.names,
                )

        self.metrics.process(save_dir=self.save_dir, plot=plots and RANK in {-1, 0}, on_plot=self.on_plot)
        if plots and RANK in {-1, 0}:
            for normalize in (True, False):
                self.confusion_matrix.plot(save_dir=self.save_dir, normalize=normalize, on_plot=self.on_plot)

        results = dict(self.metrics.results_dict)
        if self.training and loss_acc and n_batches:
            for k, v in loss_acc.items():
                results[f"val/{k}"] = round(v / n_batches, 5)

        # Pretty print YOLO-like keys
        keys = [k for k in results if k.startswith("metrics/")]
        if keys and RANK in {-1, 0}:
            LOGGER.info("  ".join(f"{k.split('/')[-1]}" for k in keys))
            LOGGER.info("  ".join(f"{results[k]:.4f}" for k in keys) + f"    fitness={results.get('fitness', 0):.4f}")
            LOGGER.info(f"Validated {seen} images, results saved to {colorstr('bold', self.save_dir)}")
        return {k: (round(float(v), 5) if isinstance(v, (float, int, np.floating)) else v) for k, v in results.items()}

    def _load_model(self, model):
        if isinstance(model, RTMDetInsDetector):
            return model
        if isinstance(model, (str, Path)):
            path = Path(model)
            try:
                loaded, _ = load_checkpoint(path)
                return loaded
            except Exception:
                # Official / experiment-31 raw state dict
                data_nc = int(self.data["nc"]) if self.data else 1
                det = build_rtmdet_ins_m(num_classes=data_nc)
                det.load_checkpoint(path)
                return det
        if model is None and self.args is not None:
            return self._load_model(self.args.model)
        raise TypeError(f"Cannot load RTMDet-Ins weights from {type(model)}")

    def _preprocess(self, batch: dict) -> dict:
        imgs = batch["img"].to(self.device, dtype=torch.float32)
        batch["img"] = imgs
        batch["gt_instances"] = [_to_device_gt(g, self.device) for g in batch["gt_instances"]]
        if "gt_ori" in batch:
            batch["gt_ori"] = [_to_device_gt(g, self.device) for g in batch["gt_ori"]]
        return batch

    def _update_metrics(self, preds, batch):
        gts = batch.get("gt_ori") or batch["gt_instances"]
        for si, (pred, gt) in enumerate(zip(preds, gts)):
            pred_cls = pred.labels if pred.labels.numel() else pred.labels.new_zeros((0,))
            pred_conf = pred.scores if pred.scores.numel() else pred.scores.new_zeros((0,))
            pred_boxes = pred.bboxes
            gt_cls = gt.labels
            no_pred = pred_cls.shape[0] == 0
            if gt_cls.shape[0] == 0 or no_pred:
                tp = np.zeros((pred_cls.shape[0], self.niou), dtype=bool)
                tp_m = np.zeros((pred_cls.shape[0], self.niou), dtype=bool)
            else:
                iou = box_iou(gt.bboxes, pred_boxes)
                tp = _match_predictions(pred_cls, gt_cls, iou, self.iouv).cpu().numpy()
                pm, gm = pred.masks, gt.masks
                if pm is not None and gm is not None and pm.numel() and gm.numel():
                    if pm.shape[-2:] != gm.shape[-2:]:
                        pm = torch.nn.functional.interpolate(
                            pm.float().unsqueeze(1), size=gm.shape[-2:], mode="nearest"
                        ).squeeze(1)
                    miou = mask_iou(gm.float().flatten(1), pm.float().flatten(1))
                    tp_m = _match_predictions(pred_cls, gt_cls, miou, self.iouv).cpu().numpy()
                else:
                    tp_m = np.zeros((pred_cls.shape[0], self.niou), dtype=bool)
            self.metrics.update_stats(
                {
                    "tp": tp,
                    "tp_m": tp_m,
                    "target_cls": gt_cls.detach().cpu().numpy(),
                    "target_img": np.unique(gt_cls.detach().cpu().numpy()) if gt_cls.numel() else np.zeros((0,)),
                    "conf": np.zeros(0) if no_pred else pred_conf.detach().cpu().numpy(),
                    "pred_cls": np.zeros(0) if no_pred else pred_cls.detach().cpu().numpy(),
                    "im_name": Path(batch["im_file"][si]).name,
                }
            )
            if self.confusion_matrix is not None:
                det = {
                    "cls": pred_cls.detach(),
                    "conf": pred_conf.detach() if pred_conf.numel() else pred_cls.new_zeros((0,)),
                    "bboxes": pred_boxes.detach() if pred_boxes.numel() else pred_cls.new_zeros((0, 4)),
                }
                pbatch = {"cls": gt_cls.detach(), "bboxes": gt.bboxes.detach()}
                conf = float(getattr(self.args, "conf", 0.25) or 0.25) if self.args is not None else 0.25
                self.confusion_matrix.process_batch(det, pbatch, conf=conf)
