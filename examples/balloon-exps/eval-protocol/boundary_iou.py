"""Boundary IoU following Cheng et al., CVPR 2021.

Paper: Bowen Cheng, Ross Girshick, Piotr Dollár, Alexander C. Berg, Alexander Kirillov.
"Boundary IoU: Improving Object-Centric Image Segmentation Evaluation", CVPR 2021.
https://arxiv.org/abs/2103.16562

Definition (paper Eq. 1 / Table 1):

    BoundaryIoU(G, P) = |(G_d ∩ G) ∩ (P_d ∩ P)| / |(G_d ∩ G) ∪ (P_d ∩ P)|

G_d (resp. P_d) is the set of pixels within pixel distance d of the contour of G (P).
Intersecting with the original mask keeps only the *interior* boundary band, which
preserves sharp corners that a two-sided dilation would smooth away.

d is set to 2% of the *image* diagonal (the paper's default for COCO / LVIS / ADE20K
of similar resolution, chosen so that median annotator-agreement Boundary IoU > 0.9;
on COCO this is about 15 pixels). Official code:

    dilation = max(1, int(round(dilation_ratio * sqrt(h^2 + w^2))))

with dilation_ratio=0.02, and the interior band obtained by 3x3 morphological
erosion iterated `dilation` times (Chebyshev / chessboard distance), after 1-pixel
zero padding so that mask pixels touching the image border also count as boundary.

This is *not* Trimap IoU. Do not mix the two numbers.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

DILATION_RATIO = 0.02  # official default, paper section "The pixel distance parameter d"


def boundary_width(h: int, w: int, dilation_ratio: float = DILATION_RATIO) -> int:
    """Pixel width d = max(1, round(dilation_ratio * image_diagonal))."""
    img_diag = math.sqrt(h * h + w * w)
    return max(1, int(round(dilation_ratio * img_diag)))


def mask_to_boundary(mask: np.ndarray, dilation_ratio: float = DILATION_RATIO, d: int | None = None) -> np.ndarray:
    """Interior boundary band G_d ∩ G, official implementation (bowenc0221/boundary-iou-api).

    `mask` is a 2D binary array at the *full image* resolution, so h, w (and therefore d)
    come from the image, not from a tight instance crop.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"expected 2D mask, got shape {mask.shape}")
    binary = (mask > 0).astype(np.uint8)
    h, w = binary.shape
    dilation = int(d) if d is not None else boundary_width(h, w, dilation_ratio)
    if dilation < 1:
        dilation = 1
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=dilation)
    eroded = eroded[1 : h + 1, 1 : w + 1]
    return binary - eroded


def boundary_iou(
    gt: np.ndarray,
    pred: np.ndarray,
    dilation_ratio: float = DILATION_RATIO,
    d: int | None = None,
) -> float:
    """Boundary IoU of two binary masks. Empty union → 1.0 (both empty) or 0.0 (one empty)."""
    gt_b = mask_to_boundary(gt, dilation_ratio=dilation_ratio, d=d)
    pr_b = mask_to_boundary(pred, dilation_ratio=dilation_ratio, d=d)
    inter = int(np.logical_and(gt_b, pr_b).sum())
    union = int(np.logical_or(gt_b, pr_b).sum())
    if union == 0:
        return 1.0 if inter == 0 and gt_b.sum() == 0 and pr_b.sum() == 0 else 0.0
    return inter / union


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a > 0
    bb = b > 0
    inter = int(np.logical_and(aa, bb).sum())
    union = int(np.logical_or(aa, bb).sum())
    if union == 0:
        return 1.0
    return inter / union
