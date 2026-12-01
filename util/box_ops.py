# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------
# Modified from Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see APACHE_LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------


"""
Utilities for bounding box manipulation and GIoU.
"""

import torch


def _box_area(boxes):
    """Area of boxes in [..., 4] (x0, y0, x1, y1) format."""
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union and support batched leading dims
def box_iou(boxes1, boxes2):
    area1 = _box_area(boxes1)
    area2 = _box_area(boxes2)

    lt = torch.maximum(boxes1[..., :, None, :2], boxes2[..., None, :, :2])  # [..., N, M, 2]
    rb = torch.minimum(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])  # [..., N, M, 2]

    wh = (rb - lt).clamp(min=0)  # [..., N, M, 2]
    inter = wh[..., 0] * wh[..., 1]  # [..., N, M]

    union = area1[..., :, None] + area2[..., None, :] - inter

    iou = inter / union.clamp(min=1e-7)
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format.
    Supports [N, 4] vs [M, 4] and broadcastable batched [..., N, 4] vs [..., M, 4],
    returning [..., N, M].
    """
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.minimum(boxes1[..., :, None, :2], boxes2[..., None, :, :2])
    rb = torch.maximum(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])

    wh = (rb - lt).clamp(min=0)  # [..., N, M, 2]
    area = wh[..., 0] * wh[..., 1]

    return iou - (area - union) / area.clamp(min=1e-7)


def elementwise_generalized_box_iou(boxes1, boxes2):
    """1-to-1 Generalized IoU for aligned box pairs [M, 4] in [x0, y0, x1, y1] format.

    Avoids the O(M^2) pairwise matrix, CUDA-syncing asserts, and any off-diagonal NaN
    leakage into backward.
    """
    if boxes1.shape != boxes2.shape:
        raise ValueError(f"Expected matching box shapes, got {boxes1.shape} vs {boxes2.shape}")
    area1 = _box_area(boxes1)
    area2 = _box_area(boxes2)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area1 + area2 - inter
    iou = inter / union.clamp(min=1e-7)

    enc_lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    enc_rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = enc_wh[:, 0] * enc_wh[:, 1]

    return iou - (enc_area - union) / enc_area.clamp(min=1e-7)
