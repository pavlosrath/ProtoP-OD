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
Train and eval functions used in main.py
"""

from contextlib import nullcontext
import math
from typing import Iterable

import torch
import util.misc as utils
from datasets.coco_eval import CocoEvaluator
from datasets.data_prefetcher import data_prefetcher


METRICS = {
    'class_error',
    'perplexity',
    'excl_error',
    'active_protos',
    'attn_align_error',
    'align_error',
}

PRINT_FREQ_DEFAULT = 20
ATTN_ALIGN_LOG_FREQ = 100


def _reduce_and_split_losses(loss_dict, weight_dict):
    """All-reduce `loss_dict` across ranks and split into metrics, scaled, and unscaled dicts."""
    loss_dict_reduced = utils.reduce_dict(loss_dict)
    metrics = {k: loss_dict_reduced.pop(k) for k in METRICS if k in loss_dict_reduced}
    loss_dict_reduced_unscaled = {f'{k}_unscaled': v for k, v in loss_dict_reduced.items()}
    loss_dict_reduced_scaled = {k: v * weight_dict[k] for k, v in loss_dict_reduced.items() if k in weight_dict}
    losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())
    return metrics, loss_dict_reduced, loss_dict_reduced_scaled, loss_dict_reduced_unscaled, losses_reduced_scaled


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0,
                    acc_batches: int = 1, print_freq: int = PRINT_FREQ_DEFAULT,
                    debug: bool = False, debug_iters: int = 3, use_bf16: bool = False):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'

    optimizer.zero_grad()
    batch_counter = 0
    is_ddp = isinstance(model, torch.nn.parallel.DistributedDataParallel)

    prefetcher = data_prefetcher(data_loader, device, prefetch=True)
    samples, targets = prefetcher.next()

    for train_iter in metric_logger.log_every(range(len(data_loader)), print_freq, header):
        should_step = (batch_counter + 1 == acc_batches)
        sync_ctx = model.no_sync() if (is_ddp and not should_step) else nullcontext()

        # bf16 autocast covers the heavy backbone + transformer forward; sensitive regions
        # stay fp32 (prototype neck normalization/quantization, MSDA op, detection heads,
        # and the entire criterion/matcher below). bf16 shares fp32's exponent range, so
        # no GradScaler is needed for the backward pass.
        compute_attn_align = (train_iter % ATTN_ALIGN_LOG_FREQ == 0)
        with sync_ctx:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(samples)
            loss_dict = criterion(outputs, targets, compute_attn_align=compute_attn_align)
            weight_dict = criterion.weight_dict
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

            metrics, loss_dict_reduced, loss_dict_reduced_scaled, loss_dict_reduced_unscaled, losses_reduced_scaled = \
                _reduce_and_split_losses(loss_dict, weight_dict)

            loss_value = losses_reduced_scaled.item()

            # Guard on the all-reduced loss rather than the local `losses` used for
            # backward: reduce_dict() averages across ranks, so a non-finite local loss on
            # any rank propagates into `losses_reduced_scaled` on *every* rank, letting
            # the whole collective terminate together instead of deadlocking.
            if not math.isfinite(loss_value):
                utils.print_on_master(f"Loss is {loss_value}, stopping training")
                utils.print_on_master(loss_dict_reduced)
                raise RuntimeError(f"Loss is {loss_value}, stopping training")

            (losses / acc_batches).backward()

        batch_counter += 1
        grad_total_norm = None
        # NOTE: the optimizer only steps on full accumulation groups. If len(data_loader)
        #   is not a multiple of acc_batches (or a --debug break cuts the epoch short
        #   mid-group), the final partial group is never stepped and its accumulated
        #   gradients are discarded by the next zero_grad(). Accepted as-is.
        if should_step:
            if max_norm > 0:
                grad_total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            else:
                grad_total_norm = utils.get_total_grad_norm(model.parameters())
            optimizer.step()
            optimizer.zero_grad()
            batch_counter = 0

        extra_meters = {'grad_norm': grad_total_norm} if grad_total_norm is not None else {}
        metric_logger.update(
            loss=loss_value,
            lr=optimizer.param_groups[0]["lr"],
            **extra_meters,
            **metrics,
            **loss_dict_reduced_scaled,
            **loss_dict_reduced_unscaled,
        )

        if debug and train_iter >= debug_iters - 1:
            break

        samples, targets = prefetcher.next()

    metric_logger.synchronize_between_processes()
    utils.print_on_master("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.inference_mode()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device,
             print_freq: int = PRINT_FREQ_DEFAULT, debug: bool = False,
             debug_iters: int = 3, use_bf16: bool = False):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    iou_types = tuple(k for k in ('bbox',) if k in postprocessors.keys())
    coco_evaluator = CocoEvaluator(base_ds, iou_types)

    for eval_iter, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device, non_blocking=True)
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(samples)
        loss_dict = criterion(outputs, targets, compute_attn_align=True)
        weight_dict = criterion.weight_dict

        metrics, _, loss_dict_reduced_scaled, loss_dict_reduced_unscaled, losses_reduced_scaled = \
            _reduce_and_split_losses(loss_dict, weight_dict)
        metric_logger.update(
            loss=losses_reduced_scaled,
            **metrics,
            **loss_dict_reduced_scaled,
            **loss_dict_reduced_unscaled,
        )

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        coco_evaluator.update(res)

        if debug and eval_iter >= debug_iters - 1:
            break

    metric_logger.synchronize_between_processes()
    utils.print_on_master("Averaged stats:", metric_logger)
    coco_evaluator.synchronize_between_processes()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if 'bbox' in postprocessors.keys():
        stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
    return stats, coco_evaluator
