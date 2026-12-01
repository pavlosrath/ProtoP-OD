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


import argparse
import copy
import datetime
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import time

import torch
from torch.utils.data import DataLoader

# Silence Inductor's cosmetic value-range bound-analysis warnings
# ("failed while executing pow_by_natural(...)") emitted under dynamic=True when a
# symbolic size is raised to -1. The exception is caught and the analysis falls back,
# so the compiled kernels are unaffected. See compile_model in models/deformable_detr.py.
logging.getLogger("torch.utils._sympy.interp").setLevel(logging.ERROR)

import util.misc as utils
from util.process_utils import add_model_and_loss_params, add_dataset_params, \
    get_rng_states, set_rng_states, ParameterScheduler, suppress_stdout
import datasets.samplers as samplers
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch
from models import build_model


# Single-prototype collapse detection thresholds
COLLAPSE_MIN_EPOCH = 4
COLLAPSE_CLASS_ERROR_THRESHOLD = 65.0
COLLAPSE_PERPLEXITY_THRESHOLD = 1.001

# Checkpoint resume compatibility keys
ARCH_RESUME_KEYS = (
    'backbone', 'dilation', 'position_embedding',
    'use_neck', 'prototype_n', 'sparse_neck', 'neck_after_encoder',
    'enc_layers', 'dec_layers', 'dim_feedforward', 'hidden_dim',
    'nheads', 'num_queries', 'dec_n_points', 'enc_n_points',
    'dataset_file',
)
TRAIN_RESUME_KEYS = (
    'batch_size', 'accumulate_batches', 'seed', 'bf16', 'sgd',
    'weight_decay', 'clip_max_norm', 'aux_loss',
    'hardmax_prototypes', 'hardmax_backward', 'proto_align_coef',
    'cls_loss_coef', 'bbox_loss_coef', 'giou_loss_coef', 'focal_alpha',
    'set_cost_class', 'set_cost_bbox', 'set_cost_giou',
)
OVERRIDE_NOTICE_KEYS = ('lr', 'lr_backbone', 'lr_drop')


class _GracefulStop:
    """Handle SIGUSR1 / SIGTERM to stop cleanly at the next epoch boundary.

    - SIGUSR1 (e.g. Slurm pre-emption or experiment.py drain mode): always graceful.
    - First SIGTERM: graceful stop after the current epoch finishes and checkpoints.
    - Second SIGTERM: restore default handler and re-raise immediately.
    """

    def __init__(self):
        self.signal_name = None
        self._term_count = 0
        self._prev_handlers = {}

    def _on_signal(self, signum, _frame):
        name = signal.Signals(signum).name
        if signum == signal.SIGTERM:
            self._term_count += 1
            if self._term_count >= 2:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            self.signal_name = name
            utils.print_on_master(
                f"Received {name}: will stop cleanly after the current epoch finishes "
                f"(send {name} again to abort immediately).",
                flush=True,
            )
        else:
            self.signal_name = name
            utils.print_on_master(
                f"Received {name}: will stop cleanly after the current epoch finishes.",
                flush=True,
            )

    def __enter__(self):
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                # Non-main thread or unsupported platform signal
                pass
        return self

    def __exit__(self, *_exc):
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()

    def should_stop(self, device) -> bool:
        flag = 1 if self.signal_name is not None else 0
        if utils.is_dist_avail_and_initialized():
            t = torch.tensor([flag], dtype=torch.int32, device=device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
            flag = int(t.item())
        return flag != 0


def _try_float(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _resume_values_match(saved_val, current_val) -> bool:
    if type(saved_val) is bool or type(current_val) is bool:
        return bool(saved_val) is bool(current_val)
    fa, fb = _try_float(saved_val), _try_float(current_val)
    if fa is not None and fb is not None:
        return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(saved_val, str) and isinstance(current_val, str):
        return saved_val.strip() == current_val.strip()
    return saved_val == current_val


def _validate_resume_checkpoint(checkpoint, args, current_git: str) -> None:
    """Validate checkpoint args and git version against the current invocation."""
    saved_git = checkpoint.get('git')
    if saved_git and current_git and saved_git != current_git:
        utils.print_on_master(
            f"[WARNING] Resuming checkpoint from different git state:\n"
            f"  checkpoint: {saved_git}\n"
            f"  current:    {current_git}"
        )

    saved_args_obj = checkpoint.get('args')
    if saved_args_obj is None:
        return
    saved_args = vars(saved_args_obj) if not isinstance(saved_args_obj, dict) else saved_args_obj
    current_args = vars(args)

    keys_to_check = ARCH_RESUME_KEYS if args.eval else ARCH_RESUME_KEYS + TRAIN_RESUME_KEYS
    mismatches = []
    for key in keys_to_check:
        if key not in saved_args or key not in current_args:
            continue
        if not _resume_values_match(saved_args[key], current_args[key]):
            mismatches.append((key, saved_args[key], current_args[key]))

    # During --eval, hardmax_prototypes only changes the forward pass at the >= 1.0
    # threshold (Hardmax vs Softmax/Sparsemax), so check effective eval mode rather than
    # requiring the full training schedule string (e.g. '0.0--0.05').
    if (args.eval and saved_args.get('use_neck', True)
            and 'hardmax_prototypes' in saved_args and 'hardmax_prototypes' in current_args):
        ckpt_epoch = int(checkpoint.get('epoch', 0))
        saved_ns = argparse.Namespace(**{**saved_args, 'epochs': saved_args.get('epochs', args.epochs)})
        saved_hardmax = ParameterScheduler(saved_ns).value_at('hardmax_prototypes', ckpt_epoch) >= 1.0
        cur_hardmax = ParameterScheduler(args).value_at('hardmax_prototypes', ckpt_epoch) >= 1.0
        if saved_hardmax != cur_hardmax:
            mismatches.append((
                'hardmax_prototypes',
                f"{saved_args['hardmax_prototypes']} (eval Hardmax={saved_hardmax})",
                f"{current_args['hardmax_prototypes']} (eval Hardmax={cur_hardmax})",
            ))

    if mismatches:
        diff_lines = "\n".join(
            f"  - {key}: checkpoint={saved!r}, current={cur!r}"
            for key, saved, cur in mismatches
        )
        msg = (
            f"Checkpoint arguments in {args.resume} do not match the current configuration:\n"
            f"{diff_lines}"
        )
        if args.allow_resume_mismatch:
            utils.print_on_master(f"[WARNING] {msg}\nContinuing due to --allow_resume_mismatch.")
        else:
            raise ValueError(
                f"{msg}\nPass --allow_resume_mismatch to force resuming with these differences."
            )

    if not args.eval:
        for key in OVERRIDE_NOTICE_KEYS:
            if key in saved_args and key in current_args:
                if not _resume_values_match(saved_args[key], current_args[key]):
                    utils.print_on_master(
                        f"[INFO] Overriding {key} on resume: checkpoint={saved_args[key]!r} -> current={current_args[key]!r}"
                    )


def _link_or_copy_backup(src: Path, dst: Path) -> None:
    """Atomically create a backup checkpoint via hardlink (zero extra I/O), with copy fallback."""
    tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        try:
            os.link(src, tmp_dst)
        except OSError:
            shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
    except BaseException:
        try:
            tmp_dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def get_args_parser():
    parser = argparse.ArgumentParser('ProtoP-OD Detector', add_help=False)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--lr_backbone', default=2e-5, type=float)
    parser.add_argument('--lr_linear_proj_names', default=['reference_points', 'sampling_offsets'], type=str, nargs='+')
    parser.add_argument('--lr_linear_proj_mult', default=0.1, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--acc_batches', dest='accumulate_batches', default=1, type=int,
                        help='# of batches to accumulate before applying gradients')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--lr_drop', default=40, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')

    parser.add_argument('--sgd', action='store_true')

    parser.add_argument('--continue_if_failed', action='store_true',
                        help='Do not interrupt the run if it has failed to converge')

    add_model_and_loss_params(parser)
    add_dataset_params(parser)

    return parser


def build_optimizer(args, model_without_ddp):
    """Partition trainable parameters in a single pass into (main / backbone / linear_proj)
    groups and build the optimizer and its StepLR scheduler. Returns (optimizer, lr_scheduler)."""
    main_params = []
    backbone_params = []
    linear_proj_params = []
    for name, param in model_without_ddp.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('backbone'):
            backbone_params.append(param)
        elif any(proj_name in name for proj_name in args.lr_linear_proj_names):
            linear_proj_params.append(param)
        else:
            main_params.append(param)

    param_dicts = [
        {"params": main_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": linear_proj_params, "lr": args.lr * args.lr_linear_proj_mult},
    ]
    if args.sgd:
        optimizer = torch.optim.SGD(param_dicts, lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay)
    else:
        use_fused = any(p.is_cuda for group in param_dicts for p in group["params"])
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                      weight_decay=args.weight_decay,
                                      fused=use_fused)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    return optimizer, lr_scheduler


def resume_checkpoint(args, model_without_ddp, optimizer, lr_scheduler, param_scheduler,
                      model, criterion, postprocessors, data_loader_val, base_ds, device,
                      output_dir, current_git):
    """Load and restore from `args.resume`: config/git validation, strict model loading,
    optimizer/LR-scheduler and RNG restore, plus optional `--eval_on_resume` check.
    Mutates `args.start_epoch`.

    Returns True if `main()` should abort (a previously-failed run that must not be
    resumed), otherwise False."""
    # Only the checkpoint *load* is guarded: a missing file means "no checkpoint
    # yet, start a new run". Errors from anything downstream must propagate.
    try:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    except FileNotFoundError:
        checkpoint = None
        utils.print_on_master('No existing checkpoint found. Starting new run.')

    if checkpoint is None:
        return False

    if (args.output_dir and not args.resume.startswith('https')
            and not args.continue_if_failed and (output_dir / 'run_failed').exists()):
        utils.print_on_master("The run selected to be resumed has failed and will not be continued")
        return True

    _validate_resume_checkpoint(checkpoint, args, current_git)

    # Filter only legacy profiling buffers (thop total_params/total_ops); enforce strict matching
    # so architecture or neck-placement mismatches fail loudly instead of silently dropping weights.
    state_dict = {
        k: v for k, v in checkpoint['model'].items()
        if not (k.endswith('total_params') or k.endswith('total_ops'))
    }
    model_without_ddp.load_state_dict(state_dict, strict=True)

    if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
        p_groups = copy.deepcopy(optimizer.param_groups)
        optimizer.load_state_dict(checkpoint['optimizer'])

        # Rebuild StepLR through PyTorch's public API so CLI --lr / --lr_drop overrides take
        # effect cleanly without mutating private scheduler internals.
        restored_last_epoch = checkpoint['lr_scheduler']['last_epoch']
        gamma = checkpoint['lr_scheduler'].get('gamma', lr_scheduler.gamma)
        prev_decay = gamma ** ((restored_last_epoch - 1) // args.lr_drop) if restored_last_epoch > 0 else 1.0
        for pg, pg_old in zip(optimizer.param_groups, p_groups):
            pg['initial_lr'] = pg_old['initial_lr']
            pg['lr'] = pg_old['initial_lr'] * prev_decay
        rebuilt_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_drop, gamma=gamma, last_epoch=restored_last_epoch - 1
        )
        lr_scheduler.load_state_dict(rebuilt_scheduler.state_dict())
        args.start_epoch = checkpoint['epoch'] + 1
    elif args.eval and 'epoch' in checkpoint:
        args.start_epoch = checkpoint['epoch'] + 1

    # Optional sanity-check eval *before* restoring RNG states so evaluation cannot
    # perturb the training RNG stream, applying the checkpoint epoch's schedule first.
    if not args.eval and args.eval_on_resume:
        if 'epoch' in checkpoint:
            param_scheduler.step(checkpoint['epoch'], silent=True)
        evaluate(
            model, criterion, postprocessors, data_loader_val, base_ds, device,
            print_freq=args.log_freq, debug=args.debug, debug_iters=args.debug_iters,
            use_bf16=args.bf16
        )

    if 'rng_states' in checkpoint:
        set_rng_states(checkpoint['rng_states'])

    return False


def run_training_loop(args, model, model_without_ddp, criterion, postprocessors,
                      data_loader_train, data_loader_val, sampler_train, base_ds,
                      device, optimizer, lr_scheduler, param_scheduler, output_dir,
                      n_parameters, git_sha, stopper):
    """Per-epoch training loop: hyperparameter scheduling, train/eval, atomic
    checkpointing before logging, single-prototype-collapse failure detection,
    and graceful epoch-boundary stop on SIGUSR1/SIGTERM."""
    if args.output_dir and utils.is_main_process():
        config_path = output_dir / "config.json"
        if not config_path.exists():
            run_config = {
                **vars(args),
                'n_parameters': n_parameters,
                'git': git_sha,
            }
            utils.atomic_write_text(
                config_path,
                json.dumps(run_config, indent=2, default=str) + "\n",
            )

    utils.print_on_master("Start training")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if stopper.should_stop(device):
            utils.print_on_master(
                f"Stopping cleanly before epoch {epoch} ({stopper.signal_name}).",
                flush=True,
            )
            return

        if args.distributed:
            sampler_train.set_epoch(epoch)
        param_scheduler.step(epoch, silent=False)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, args.accumulate_batches, print_freq=args.log_freq,
            debug=args.debug, debug_iters=args.debug_iters, use_bf16=args.bf16)
        lr_scheduler.step()

        test_stats, _ = evaluate(
            model, criterion, postprocessors, data_loader_val, base_ds, device,
            print_freq=args.log_freq, debug=args.debug, debug_iters=args.debug_iters,
            use_bf16=args.bf16
        )

        # Save checkpoint atomically BEFORE appending to log.txt so log.txt never
        # claims an epoch is complete unless checkpoint.pth has already committed it.
        if args.output_dir:
            checkpoint_path = output_dir / 'checkpoint.pth'
            utils.save_on_master({
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'args': args,
                'git': git_sha,
                'rng_states': get_rng_states(),
            }, checkpoint_path)
            if (epoch + 1) % args.backup_period == 0 and utils.is_main_process():
                _link_or_copy_backup(checkpoint_path, output_dir / f'checkpoint{epoch:04}.pth')

        # Save logs (strictly one JSON object per epoch)
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch,
                     'n_parameters': n_parameters}
        if param_scheduler.current_config:
            log_stats['scheduled_params'] = dict(param_scheduler.current_config)

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")
                f.flush()

        # Check for single-prototype collapse and abort the run
        if not args.continue_if_failed and 'perplexity' in test_stats:
            if (epoch >= COLLAPSE_MIN_EPOCH
                    and test_stats['class_error'] > COLLAPSE_CLASS_ERROR_THRESHOLD
                    and test_stats['perplexity'] < COLLAPSE_PERPLEXITY_THRESHOLD):
                if args.output_dir and utils.is_main_process():
                    failure_info = {
                        'reason': 'single_prototype_collapse',
                        'epoch': epoch,
                        'test_class_error': test_stats['class_error'],
                        'test_perplexity': test_stats['perplexity'],
                        'class_error_threshold': COLLAPSE_CLASS_ERROR_THRESHOLD,
                        'perplexity_threshold': COLLAPSE_PERPLEXITY_THRESHOLD,
                    }
                    utils.atomic_write_text(
                        output_dir / 'run_failed',
                        json.dumps(failure_info, indent=2) + "\n",
                    )
                utils.print_on_master(
                    "The run terminated early because it failed to converge. "
                    "Set --continue_if_failed if the run should be conducted/resumed nevertheless."
                )
                return

        if stopper.should_stop(device):
            utils.print_on_master(
                f"Stopping cleanly after saving epoch {epoch} ({stopper.signal_name}).",
                flush=True,
            )
            return

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    utils.print_on_master(f'Training time {total_time_str}')


def main(args):
    torch.set_float32_matmul_precision('high')
    utils.init_distributed_mode(args)
    try:
        with _GracefulStop() as stopper:
            _run_main(args, stopper=stopper)
    finally:
        if utils.is_dist_avail_and_initialized():
            torch.distributed.destroy_process_group()


def _run_main(args, stopper):
    git_sha = utils.get_sha()
    utils.print_on_master(f"git:\n  {git_sha}\n")

    device = torch.device(args.device)

    # parse hyperparameter schedules without mutating `args`
    param_scheduler = ParameterScheduler(args)

    # fix the seed for reproducibility
    set_rng_states(args.seed)

    model, criterion, postprocessors = build_model(param_scheduler.initial_args)
    model.to(device)
    param_scheduler.pass_model(model, criterion)

    set_rng_states(args.seed + utils.get_rank())

    model_without_ddp = model
    n_parameters = utils.count_parameters(model)
    utils.print_on_master('number of params:', n_parameters)

    with suppress_stdout():
        dataset_train = build_dataset(image_set='train', args=args)
        dataset_val = build_dataset(image_set='val', args=args)

    if args.distributed:
        if args.cache_mode:
            sampler_train = samplers.NodeDistributedSampler(dataset_train)
            sampler_val = samplers.NodeDistributedSampler(dataset_val, shuffle=False)
        else:
            sampler_train = samplers.DistributedSampler(dataset_train)
            sampler_val = samplers.DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers,
                                   pin_memory=True, persistent_workers=(args.num_workers > 0))
    data_loader_val = DataLoader(dataset_val, args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers,
                                 pin_memory=True, persistent_workers=(args.num_workers > 0))

    optimizer, lr_scheduler = build_optimizer(args, model_without_ddp)

    if args.distributed:
        # Every trainable parameter participates in backward across all supported configs
        # (unused input_proj and enc_layers==0 level_embed are omitted; M==0 batches still
        # keep all losses connected to the autograd graph).
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            find_unused_parameters=False,
        )
        model_without_ddp = model.module

    base_ds = get_coco_api_from_dataset(dataset_val)

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(exist_ok=True, parents=True)

    if args.resume:
        abort = resume_checkpoint(
            args, model_without_ddp, optimizer, lr_scheduler, param_scheduler,
            model, criterion, postprocessors, data_loader_val, base_ds, device,
            output_dir, git_sha)
        if abort:
            return

    if args.eval:
        if args.start_epoch > 0:
            param_scheduler.step(args.start_epoch - 1, silent=True)
        _, coco_evaluator = evaluate(model, criterion, postprocessors,
                                     data_loader_val, base_ds, device,
                                     print_freq=args.log_freq, debug=args.debug,
                                     debug_iters=args.debug_iters, use_bf16=args.bf16)
        if output_dir is not None:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")
        return

    run_training_loop(
        args, model, model_without_ddp, criterion, postprocessors,
        data_loader_train, data_loader_val, sampler_train, base_ds, device,
        optimizer, lr_scheduler, param_scheduler, output_dir, n_parameters, git_sha, stopper)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('ProtoP-OD training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
