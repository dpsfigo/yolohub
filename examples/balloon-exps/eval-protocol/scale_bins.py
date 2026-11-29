"""Reusable instance-size bins for balloon-seg (and later datasets).

Bins are COCO-style and use the **ground-truth mask area in original image
pixels** (not letterboxed imgsz, not relative area). This matches the
`LARGE_AREA = 96**2` already used in experiment 8's all-GT Boundary IoU
"large" split (val: 30 large / 50), so new tables can be compared with
that column without redefining "large".

    small:  area <  32**2 = 1024
    medium: 32**2 <= area <= 96**2 = 9216
    large:  area >  96**2 = 9216

Box area is recorded as a diagnostic but does **not** decide the bin.
Relative area is not used: the same balloon would change bin just because
the photo was taken from farther away, which is the opposite of what we
want when tracking close-up / large-object edge quality.

There is no size-measurement ground truth on this balloon set, so these
bins are not a physical-size or measurement-error metric.
"""

from __future__ import annotations

SMALL_MAX = 32 * 32  # 1024
LARGE_MIN = 96 * 96  # 9216
BIN_NAMES = ("small", "medium", "large")


def size_bin(mask_area: int | float) -> str:
    """Return 'small' | 'medium' | 'large' for a GT mask area in original pixels."""
    area = float(mask_area)
    if area < SMALL_MAX:
        return "small"
    if area <= LARGE_MIN:
        return "medium"
    return "large"


def bin_definition() -> dict:
    return {
        "rule": "COCO-style absolute GT mask area at original image resolution",
        "small": f"area < {SMALL_MAX} (32^2)",
        "medium": f"{SMALL_MAX} <= area <= {LARGE_MIN} (96^2)",
        "large": f"area > {LARGE_MIN} (96^2)",
        "not_used_for_binning": ["bbox area", "area / image_area"],
        "compatible_with": "eval-protocol LARGE_AREA = 96*96 (experiment 8 large split)",
    }
