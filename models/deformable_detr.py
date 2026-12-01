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
Deformable DETR model and criterion classes for ProtoP-OD.
"""

from typing import Dict, List
import math

import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from util.misc import (NestedTensor, gauss_pdfs, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, is_dist_avail_and_initialized, inverse_sigmoid)

from .backbone import build_backbone
from .neck import build_prototype_neck
from .matcher import build_matcher
from .deformable_transformer import build_deformable_transformer
from .ops.functions.ms_deform_attn_func import MSDeformAttnFunction


COCO_NUM_CLASSES = 91
COCO_MAX_DETS = 100
INPUT_PROJ_GN_GROUPS = 32


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    """Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002."""
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


class DeformableDETR(nn.Module):
    """Deformable DETR object detector extended with an optional PrototypeNeck."""
    def __init__(self, backbone, transformer, num_classes, num_queries,
                 neck=None, aux_loss=True):
        """
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See deformable_transformer.py
            num_classes: number of object classes
            num_queries: number of object queries (detection slots per image)
            neck: PrototypeNeck placed between backbone and encoder, or None when the neck
                lives inside `transformer` (--neck_after_encoder) or is disabled (--no_neck).
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        # Shared classification and box regression heads across decoder layers
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.query_embed = nn.Embedding(num_queries, hidden_dim * 2)

        self.backbone = backbone
        self.neck = neck
        if neck is None:
            self.input_proj = nn.Sequential(
                nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                nn.GroupNorm(INPUT_PROJ_GN_GROUPS, hidden_dim),
            )
            nn.init.xavier_uniform_(self.input_proj[0].weight, gain=1)
            nn.init.constant_(self.input_proj[0].bias, 0)
        else:
            self.input_proj = None

        self.aux_loss = aux_loss

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)

    @property
    def active_neck(self):
        """Active PrototypeNeck regardless of placement (before-encoder = self.neck,
        after-encoder = self.transformer.neck), or None when --no_neck is set."""
        return self.neck if self.neck is not None else self.transformer.neck

    def forward(self, samples: NestedTensor):
        """Run detection forward pass.

        Parameters:
            samples: NestedTensor with
                - samples.tensors: batched images of shape [B, 3, H, W]
                - samples.mask: boolean padding mask of shape [B, H, W] (True on padded pixels)

        Returns dict:
            - "pred_logits": classification logits of shape [B, num_queries, num_classes]
            - "pred_boxes": normalized boxes (cx, cy, w, h) in [0, 1] relative to each image
            - "aux_outputs": list of per-layer dicts with "pred_logits" and "pred_boxes" (if aux_loss)
            - "prototype_maps": (B, P, H', W') prototype activations, or None when --no_neck
            - "attn_info": tuple (sampling_locations, attention_weights) concatenated across decoder
                layers along the head dim:
                sampling_locations: (B, num_queries, total_heads, 1, n_points, 2)
                attention_weights:  (B, num_queries, total_heads, 1, n_points)
        """
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        src, mask = features[0].decompose()
        assert mask is not None
        if self.neck is not None:
            src, prototype_maps = self.neck(src)
        else:
            src = self.input_proj(src)
            prototype_maps = None
        srcs = [src]
        masks = [mask]

        query_embeds = self.query_embed.weight
        hs, init_reference, inter_references, attn_info, transformer_proto_maps = self.transformer(
            srcs, masks, pos, query_embeds
        )
        if self.neck is None:
            prototype_maps = transformer_proto_maps

        # Run detection heads and box coordinate transforms in fp32 to avoid bf16 coordinate
        # quantization (~4-10 px on 1333 px images) and small-box cancellation in GIoU/matching.
        with torch.autocast(device_type=hs.device.type, enabled=False):
            hs_fp32 = hs.float()
            init_ref_fp32 = init_reference.float()
            inter_ref_fp32 = inter_references.float()
            layers = range(hs_fp32.shape[0]) if self.aux_loss else (hs_fp32.shape[0] - 1,)
            outputs_classes = []
            outputs_coords = []
            for lvl in layers:
                reference = init_ref_fp32 if lvl == 0 else inter_ref_fp32[lvl - 1]
                reference = inverse_sigmoid(reference)
                outputs_class = self.class_embed(hs_fp32[lvl])
                tmp = self.bbox_embed(hs_fp32[lvl])
                tmp[..., :2] += reference
                outputs_coord = tmp.sigmoid()
                outputs_classes.append(outputs_class)
                outputs_coords.append(outputs_coord)
            outputs_class = torch.stack(outputs_classes)
            outputs_coord = torch.stack(outputs_coords)

        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)

        out['prototype_maps'] = prototype_maps
        if prototype_maps is not None:
            # attn_info is only consumed by monitoring metrics / visualization (never differentiated)
            with torch.no_grad():
                out['attn_info'] = (                            # combine along the head dim:
                    torch.cat([t[0] for t in attn_info], 2),    # sampling_locations
                    torch.cat([t[1] for t in attn_info], 2),    # attention_weights
                )
        else:
            out['attn_info'] = None

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]


class SetCriterion(nn.Module):
    """Computes Hungarian-matched detection losses and prototype alignment loss."""

    # cutoff value for the prototype alignment loss
    PROTO_ALIGN_CUTOFF = 0.999

    def __init__(self, num_classes, matcher, weight_dict, losses, focal_alpha,
                 prototype_info=None, backbone_stride: int = 16):
        """
        Parameters:
            num_classes: number of object categories
            matcher: module computing bipartite matching between targets and predictions
            weight_dict: mapping from loss name to scalar weight
            losses: list of loss groups to compute (see get_loss)
            focal_alpha: alpha in Focal Loss
            prototype_info: PrototypeInfo mapping prototypes to classes, or None when --no_neck
            backbone_stride: spatial downsampling stride of the backbone feature map (16 or 32)
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.prototype_info = prototype_info
        self.backbone_stride = backbone_stride

        if self.prototype_info is not None:
            self.build_proto_class_proj()
        else:
            self.register_buffer('proto_class_proj', None)

    def build_proto_class_proj(self):
        # Matrix that sums prototype activations class-wise
        proj = torch.zeros((
            self.prototype_info.prototype_c,
            self.prototype_info.class_c,
        ))
        proj.scatter_(
            dim=1,
            index=torch.tensor(self.prototype_info.class_assignment)[:, None],
            src=torch.ones_like(proj),
        )
        self.register_buffer('proto_class_proj', proj)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification focal loss."""
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """Logging-only legacy Deformable-DETR cardinality metric (not in weight_dict).

        Note: under sigmoid focal loss there is no dedicated no-object logit, so this
        compares argmax against the last class index as in upstream Deformable DETR.
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        return {'cardinality_error': card_err}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute L1 and GIoU regression losses on normalized (cx, cy, w, h) boxes."""
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - box_ops.elementwise_generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def _apply_proto_align_cutoff(self, probabilities):
        return (probabilities + 1e-7).clamp(max=self.PROTO_ALIGN_CUTOFF) + (1 - self.PROTO_ALIGN_CUTOFF)

    def loss_prototypes(self, outputs, targets, indices, num_boxes, compute_attn_align=True):
        """fp32 wrapper around :meth:`_loss_prototypes_impl`.

        The prototype loss (matmuls, optional deformable-attention monitoring call,
        entropy and alignment ``-log()``) must stay fp32: under bf16 autocast its
        operands would be downcast and fed into the fp32-only MSDA op. No-op when
        autocast is disabled.
        """
        proto_maps = outputs.get('prototype_maps')
        device_type = proto_maps.device.type if proto_maps is not None else 'cuda'
        with torch.autocast(device_type=device_type, enabled=False):
            return self._loss_prototypes_impl(
                outputs, targets, indices, num_boxes, compute_attn_align=compute_attn_align
            )

    def _loss_prototypes_impl(self, outputs, targets, indices, num_boxes, compute_attn_align=True):
        """Compute prototype utilization metrics and prototype-class alignment loss."""
        assert 'prototype_maps' in outputs, "prototype activation maps are required for prototype loss"
        if outputs['prototype_maps'] is None or self.prototype_info is None:
            return {}

        if compute_attn_align:
            assert outputs.get('attn_info') is not None, "attention information is required for attn_align_error"

        # Softmax/Sparsemax/Hardmax and attention softmax guarantee non-negative activations
        # without per-step GPU->CPU syncs.
        proto_maps = outputs['prototype_maps']  # (B, P, H, W)

        losses = {}
        losses.update(self._proto_metrics(proto_maps))
        losses.update(self._alignment_loss(
            proto_maps, outputs, targets, indices, num_boxes, compute_attn_align=compute_attn_align
        ))
        return losses

    @torch.no_grad()
    def _proto_metrics(self, proto_maps):
        """Prototype-utilization metrics from the ``(B, P, H, W)`` activation maps."""
        metrics = {}
        # clamp(min=0) guards torch.special.entr against tiny negative float rounding under Sparsemax
        metrics['perplexity'] = torch.special.entr(proto_maps.mean(dim=(2, 3)).clamp(min=0)).sum(dim=1).exp().mean()
        proto_max, _ = torch.max(proto_maps, dim=1)
        metrics['excl_error'] = 1 - proto_max.mean()
        metrics['active_protos'] = (proto_maps > 0).float().sum(dim=1).mean()
        return metrics

    def _alignment_loss(self, proto_maps, outputs, targets, indices, num_boxes, compute_attn_align=True):
        """Prototype alignment loss and logged alignment-error metrics."""
        losses = {}
        proto_map_H, proto_map_W = proto_maps.shape[2:]

        src_idx = self._get_src_permutation_idx(indices)
        num_matches = src_idx[0].shape[0]
        if num_matches == 0:
            zero = proto_maps.sum() * 0.0
            out = {
                'align_error': zero.detach(),
                'loss_proto_align': zero,
            }
            if compute_attn_align:
                out['attn_align_error'] = zero.detach()
            return out

        # (B, H*W, P) -> (B, H*W, C); select each match's target class directly without
        # materializing an (M, H*W, C) tensor for backward.
        proto_maps_flat = proto_maps.permute(0, 2, 3, 1).flatten(1, 2)
        class_aggr_b = proto_maps_flat @ self.proto_class_proj

        class_c = self.prototype_info.class_c
        assert class_c == class_aggr_b.shape[-1], 'class count mismatch'

        # target classes for every match: (M,)
        target_cls = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        assert target_cls.dim() == 1 and target_cls.shape[0] == num_matches, \
            "For each match, we expect a single target class"

        # (M, H*W): total activation of class-aligned prototypes for each match
        matching_cls_act_flat = class_aggr_b[src_idx[0], :, target_cls]

        # Monitoring-only metric: weight matching_cls_act by decoder deformable attention
        if compute_attn_align:
            with torch.no_grad():
                sampling_locations = outputs['attn_info'][0][src_idx]
                attention_weights = outputs['attn_info'][1][src_idx]
                shapes = torch.as_tensor([(proto_map_H, proto_map_W)], dtype=torch.long, device=proto_maps.device)
                level_start_index = shapes.new_zeros((1,))
                attn_weighted_act = MSDeformAttnFunction.apply(
                    matching_cls_act_flat[:, :, None, None].contiguous(),
                    shapes, level_start_index,
                    sampling_locations.unsqueeze(2),
                    attention_weights.unsqueeze(2),
                    64,
                ).mean(dim=(1, 2))
                losses['attn_align_error'] = (1 - attn_weighted_act).sum() / num_boxes

        # Alignment loss: spatially weight class-aligned prototype activation by a Gaussian
        # centered on each target box
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)

        img_sizes = torch.cat([
            t['size'].expand(len(m[0]), -1)
            for t, m in zip(targets, indices)
        ], dim=0).float() / self.backbone_stride
        img_h, img_w = img_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        target_boxes_abs = target_boxes_xyxy * scale_fct

        matching_cls_act_2d = matching_cls_act_flat.unflatten(1, (proto_map_H, proto_map_W))
        pdfs = gauss_pdfs(target_boxes_abs, (proto_map_H, proto_map_W), img_sizes)  # (M, H, W)
        box_weighted_act = (matching_cls_act_2d * pdfs).sum(dim=(1, 2))

        losses['align_error'] = (1 - box_weighted_act.detach()).sum() / num_boxes

        matching_cls_act_w_cutoff = self._apply_proto_align_cutoff(box_weighted_act)
        losses['loss_proto_align'] = -matching_cls_act_w_cutoff.log().sum() / num_boxes

        return losses

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'prototypes': self.loss_prototypes,
        }
        if loss not in loss_map:
            raise ValueError(f'Unknown loss: {loss}')
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, compute_attn_align=True):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        aux_outputs_list = outputs.get('aux_outputs', [])

        # Match final and auxiliary decoder layers together in one GPU->CPU transfer
        all_indices = self.matcher.match_batch([outputs_without_aux, *aux_outputs_list], targets)
        indices = all_indices[0]

        # Average number of target boxes across all ranks for loss normalization
        num_boxes = sum(len(t["labels"]) for t in targets)
        if is_dist_avail_and_initialized():
            num_boxes_t = torch.as_tensor([num_boxes], dtype=torch.float, device=outputs['pred_logits'].device)
            torch.distributed.all_reduce(num_boxes_t)
            num_boxes = torch.clamp(num_boxes_t / get_world_size(), min=1).item()
        else:
            num_boxes = float(max(num_boxes, 1))

        losses = {}
        for loss in self.losses:
            kwargs = {'compute_attn_align': compute_attn_align} if loss == 'prototypes' else {}
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes, **kwargs))

        # Auxiliary losses for intermediate decoder layers
        for i, (aux_outputs, aux_indices) in enumerate(zip(aux_outputs_list, all_indices[1:])):
            for loss in self.losses:
                if loss == 'prototypes':
                    continue
                kwargs = {'log': False} if loss == 'labels' else {}
                l_dict = self.get_loss(loss, aux_outputs, targets, aux_indices, num_boxes, **kwargs)
                losses.update({f'{k}_{i}': v for k, v in l_dict.items()})

        return losses


class PostProcess(nn.Module):
    """Converts model outputs into the format expected by the COCO API."""
    @torch.no_grad()
    def forward(self, outputs, target_sizes: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """
        Parameters:
            outputs: raw model output dict
            target_sizes: tensor of shape [B, 2] containing (height, width) of each image

        Returns list of dicts per image:
            'scores': top-K class probabilities (K = COCO_MAX_DETS = 100)
            'labels': predicted class indices
            'boxes':  absolute boxes (x_min, y_min, x_max, y_max)
            'q_indices': query slot index for each detection
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), COCO_MAX_DETS, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))

        # convert from relative [0, 1] to absolute pixel coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        return [{'scores': s, 'labels': l, 'boxes': b, 'q_indices': q}
                for s, l, b, q in zip(scores, labels, boxes, topk_boxes)]


class MLP(nn.Module):
    """Simple multi-layer perceptron (FFN)."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def compile_model(model: DeformableDETR):
    """Speed up the MSDA-free compute paths with torch.compile.

    The multi-scale deformable-attention CUDA op (``MSDeformAttnFunction``) is a
    graph break under TorchDynamo, so we compile only the parts that never call
    it: the ResNet body of the backbone, the feed-forward block of every
    transformer encoder/decoder layer, and the prototype neck pre/post-processing
    projections. We compile bound ``forward`` methods so parameter names and
    checkpoint keys stay unchanged.

    Images are padded to a per-batch max size that varies batch to batch, so we
    use ``dynamic=True`` to reuse one compiled graph across sizes instead of
    recompiling for every new shape.

    ``PositionEmbeddingSine`` is deliberately left in eager mode: its
    shape-derived scalars trip an Inductor dynamic-shape bug under ``dynamic=True``.
    """
    backbone_body = model.backbone.backbone.body
    backbone_body.forward = torch.compile(backbone_body.forward, dynamic=True)
    for layer in (*model.transformer.encoder.layers, *model.transformer.decoder.layers):
        layer.ffn.forward = torch.compile(layer.ffn.forward, dynamic=True)
    if model.active_neck is not None:
        model.active_neck.pre_process.forward = torch.compile(model.active_neck.pre_process.forward, dynamic=True)
        model.active_neck.post_processor.forward = torch.compile(model.active_neck.post_processor.forward, dynamic=True)


def build(args):
    if args.dataset_file != 'coco':
        raise ValueError(f"Unsupported dataset_file '{args.dataset_file}'; only 'coco' is supported.")
    num_classes = COCO_NUM_CLASSES

    device = torch.device(args.device)
    backbone = build_backbone(args)

    use_neck = getattr(args, 'use_neck', True)
    if use_neck:
        neck, prototype_info = build_prototype_neck(
            args,
            args.hidden_dim if args.neck_after_encoder else backbone.num_channels[-1],
            args.hidden_dim,
            num_classes - 1,
        )
    else:
        neck, prototype_info = None, None

    transformer = build_deformable_transformer(
        args,
        neck if (use_neck and args.neck_after_encoder) else None,
    )
    model = DeformableDETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        neck=neck if (use_neck and not args.neck_after_encoder) else None,
        aux_loss=args.aux_loss,
    )
    if getattr(args, 'compile', True):
        compile_model(model)

    matcher = build_matcher(args)
    weight_dict = {
        'loss_ce': args.cls_loss_coef,
        'loss_bbox': args.bbox_loss_coef,
        'loss_giou': args.giou_loss_coef,
    }
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({f'{k}_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    if use_neck:
        weight_dict['loss_proto_align'] = args.proto_align_coef

    losses = ['labels', 'boxes', 'cardinality']
    if use_neck:
        losses.append('prototypes')

    criterion = SetCriterion(
        num_classes,
        matcher,
        weight_dict,
        losses,
        args.focal_alpha,
        prototype_info=prototype_info,
        backbone_stride=backbone.strides[-1],
    )
    criterion.to(device)
    postprocessors = {'bbox': PostProcess()}

    return model, criterion, postprocessors
