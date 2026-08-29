"""Spatial ROI tiling to improve detection resolution on distant students.

For wide classroom shots, detecting faces directly on a downscaled full frame
loses resolution on the back rows. This tiles the frame (or just the back
third) into overlapping ROIs and runs detection per-tile at native resolution,
then merges boxes back into full-frame coordinates with NMS.
"""

import numpy as np


def generate_tiles(frame: np.ndarray, tile_size: int = 640, overlap: float = 0.15):
    """Yield (offset_x, offset_y, tile_frame) for overlapping tiles over [0,h)x[0,w).

    Tiles cover the full frame. To tile only the back third, crop the frame
    before passing it in (see `tile_region` helper below).
    """
    h, w = frame.shape[:2]
    stride = int(tile_size * (1 - overlap))
    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y2, x2 = min(y + tile_size, h), min(x + tile_size, w)
            y1, x1 = max(0, y2 - tile_size), max(0, x2 - tile_size)
            tiles.append((x1, y1, frame[y1:y2, x1:x2]))
    return tiles


def tile_region(frame: np.ndarray, region: tuple[int, int, int, int],
                tile_size: int = 640, overlap: float = 0.15):
    """Tile only a sub-region (x0, y0, x1, y1) and return tiles in full coords."""
    x0, y0, x1, y1 = region
    sub = frame[y0:y1, x0:x1]
    h, w = sub.shape[:2]
    stride = int(tile_size * (1 - overlap))

    tiles = []
    for ty in range(0, h, stride):
        for tx in range(0, w, stride):
            y2, x2 = min(ty + tile_size, h), min(tx + tile_size, w)
            y1_, x1_ = max(0, y2 - tile_size), max(0, x2 - tile_size)
            tiles.append(
                (x0 + x1_, y0 + y1_, sub[y1_:y2, x1_:x2])
            )
    return tiles


def merge_detections(tile_boxes: list[tuple[int, int, np.ndarray]],
                     iou_thresh: float = 0.5) -> np.ndarray:
    """Merge per-tile box arrays back into full-frame coordinates + NMS.

    tile_boxes: list of (offset_x, offset_y, boxes_xyxy_conf).
    Returns an (N, 5) array [x1, y1, x2, y2, conf].
    """
    all_boxes = []
    for off_x, off_y, boxes in tile_boxes:
        if boxes is None or len(boxes) == 0:
            continue
        shifted = boxes.copy()
        shifted[:, [0, 2]] += off_x
        shifted[:, [1, 3]] += off_y
        all_boxes.append(shifted)

    if not all_boxes:
        return np.empty((0, 5))
    merged = np.concatenate(all_boxes, axis=0)
    return _nms(merged, iou_thresh)


def _nms(boxes: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    idxs = np.argsort(-boxes[:, 4])
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        rest = idxs[1:]
        ious = _iou(boxes[i], boxes[rest])
        idxs = rest[ious < iou_thresh]
    return boxes[keep]


def _iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-8)
