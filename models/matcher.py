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
Modules to compute the matching cost and solve the corresponding LSAP.
"""

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self,
                 cost_class: float = 1,
                 cost_bbox: float = 1,
                 cost_giou: float = 1,
                 focal_alpha: float = 0.25):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
            focal_alpha: Alpha balancing factor in focal loss classification cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal_alpha = focal_alpha
        if cost_class == 0 and cost_bbox == 0 and cost_giou == 0:
            raise ValueError("all matching costs cannot be 0")

    @torch.no_grad()
    def match_batch(self, outputs_list, targets):
        """Perform bipartite matching for a list of decoder-layer output dicts in one GPU->CPU transfer.

        Computes strictly per-image costs (avoiding cross-batch pairs by padding targets to
        ``[B, max_targets]``) across all layers jointly so only a single device-to-host sync occurs.
        """
        num_layers = len(outputs_list)
        bs, num_queries = outputs_list[0]["pred_logits"].shape[:2]
        device = outputs_list[0]["pred_logits"].device
        sizes = [len(v["boxes"]) for v in targets]
        max_targets = max(sizes, default=0)

        empty = torch.empty(0, dtype=torch.int64, device=device)
        if max_targets == 0:
            return [[(empty, empty) for _ in range(bs)] for _ in range(num_layers)]

        # Pad per-image target labels/boxes to [B, M_max] so cost computation stays strictly per-image
        tgt_ids = pad_sequence([v["labels"] for v in targets], batch_first=True)  # [B, M_max]
        tgt_bbox = pad_sequence([v["boxes"] for v in targets], batch_first=True)  # [B, M_max, 4]

        # Stack all decoder layers: [L, B, Q, C] and [L, B, Q, 4]
        if num_layers == 1:
            pred_logits = outputs_list[0]["pred_logits"].unsqueeze(0)
            pred_boxes = outputs_list[0]["pred_boxes"].unsqueeze(0)
        else:
            pred_logits = torch.stack([o["pred_logits"] for o in outputs_list], dim=0)
            pred_boxes = torch.stack([o["pred_boxes"] for o in outputs_list], dim=0)

        # Classification cost: gather target class probabilities first to skip unused classes
        out_prob = pred_logits.sigmoid()  # [L, B, Q, C]
        tgt_prob = out_prob.gather(
            -1, tgt_ids[None, :, None, :].expand(num_layers, bs, num_queries, max_targets)
        )
        alpha = self.focal_alpha
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (tgt_prob ** gamma) * (-(1 - tgt_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - tgt_prob) ** gamma) * (-(tgt_prob + 1e-8).log())
        cost_class = pos_cost_class - neg_cost_class  # [L, B, Q, M_max]

        # Per-image L1 bbox cost across all layers: [L, B, Q, M_max]
        tgt_bbox_exp = tgt_bbox.unsqueeze(0).expand(num_layers, bs, max_targets, 4)
        cost_bbox = torch.cdist(
            pred_boxes.reshape(num_layers * bs, num_queries, 4),
            tgt_bbox_exp.reshape(num_layers * bs, max_targets, 4),
            p=1,
        ).view(num_layers, bs, num_queries, max_targets)

        # Per-image GIoU cost across all layers (targets broadcast over L): [L, B, Q, M_max]
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(pred_boxes),
            box_cxcywh_to_xyxy(tgt_bbox).unsqueeze(0),
        )

        # Final cost matrix transferred once to CPU for all layers
        C = (self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou).cpu().numpy()

        # Solve LSAP on CPU, then copy all indices to `device` in a single H2D transfer so
        # SetCriterion does not trigger ~200 tiny synchronous CPU->GPU index copies per step.
        src_parts = []
        tgt_parts = []
        counts = []
        for l in range(num_layers):
            for b, m in enumerate(sizes):
                if m == 0:
                    counts.append(0)
                else:
                    i, j = linear_sum_assignment(C[l, b, :, :m])
                    src_parts.append(torch.from_numpy(i))
                    tgt_parts.append(torch.from_numpy(j))
                    counts.append(len(i))

        if not src_parts:
            return [[(empty, empty) for _ in range(bs)] for _ in range(num_layers)]

        packed = torch.stack([torch.cat(src_parts), torch.cat(tgt_parts)], dim=0).to(
            device=device, dtype=torch.int64, non_blocking=True
        )
        src_splits = packed[0].split(counts)
        tgt_splits = packed[1].split(counts)

        all_indices = []
        pos = 0
        for _ in range(num_layers):
            all_indices.append(list(zip(src_splits[pos:pos + bs], tgt_splits[pos:pos + bs])))
            pos += bs
        return all_indices

    def forward(self, outputs, targets):
        """ Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        return self.match_batch([outputs], targets)[0]


def build_matcher(args):
    return HungarianMatcher(cost_class=args.set_cost_class,
                            cost_bbox=args.set_cost_bbox,
                            cost_giou=args.set_cost_giou,
                            focal_alpha=args.focal_alpha)
