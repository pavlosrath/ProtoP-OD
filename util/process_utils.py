# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------


import argparse
from contextlib import contextmanager
import copy
import os
import random
import sys
from typing import Any, Dict, Union

import numpy as np
import torch

from models.deformable_detr import DeformableDETR, SetCriterion
from util.misc import print_on_master


def _lerp(a: float, b: float, p: float) -> float:
    return a * (1.0 - p) + b * p


def add_model_and_loss_params(parser: argparse.ArgumentParser):
    # * Backbone
    parser.add_argument('--backbone', default='resnet50', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")

    # * Prototype Neck
    parser.add_argument('--no_neck', dest='use_neck', action='store_false',
                        help="Disable the prototype neck and alignment loss (neck-ablation baseline)")
    parser.add_argument('--prototype_n', default=300, type=int,
                        help="Number of prototypes")
    parser.add_argument('--sparse_neck', action='store_true',
                        help="Use sparsemax instead of softmax for prototype activation")
    parser.add_argument('--hardmax_prototypes', default='0.05', type=str,  # subject to ParameterScheduler
                        help="Frequency of training with one-hot prototypes. "
                             "If >= 1.0, evaluation also uses hardmax")
    parser.add_argument('--hardmax_backward', default='1e-3', type=str,  # subject to ParameterScheduler
                        help="Scaling factor for gradient at the hardmax function")
    parser.add_argument('--neck_after_encoder', action='store_true',
                        help="Apply the prototype neck between transformer encoder and decoder")

    # * Transformer
    parser.add_argument('--enc_layers', default=2, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=1024, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=100, type=int,
                        help="Number of query slots")
    parser.add_argument('--dec_n_points', default=16, type=int)
    parser.add_argument('--enc_n_points', default=8, type=int)

    # Loss
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")

    # * Matcher
    parser.add_argument('--set_cost_class', default=2, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")

    # * Loss coefficients
    parser.add_argument('--cls_loss_coef', default=2, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)
    parser.add_argument('--proto_align_coef', default='1.2', type=str)  # subject to ParameterScheduler


def add_dataset_params(parser: argparse.ArgumentParser):
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', default='./data/coco', type=str)

    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--backup_period', default=20, type=int,
                        help="Period in epochs when separate checkpoints should be created")
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--eval_on_resume', action='store_true',
                        help='Run a validation pass right after loading a resumed checkpoint')
    parser.add_argument('--allow_resume_mismatch', action='store_true',
                        help='Allow resuming from a checkpoint whose saved architecture or training arguments differ')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--log_freq', default=20, type=int,
                        help='Print training and evaluation progress every N iterations')
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--cache_mode', default=False, action='store_true', help='whether to cache images in memory')
    parser.add_argument('--debug', action='store_true',
                        help='Smoke test: run only a few train/eval iterations per epoch')
    parser.add_argument('--debug_iters', default=3, type=int,
                        help='Number of iterations per train/eval loop when --debug is set')
    parser.add_argument('--no_compile', dest='compile', action='store_false',
                        help='Disable torch.compile. By default the backbone body, transformer '
                             'FFNs, and prototype neck projections (the MSDA-free compute) are compiled.')
    parser.add_argument('--bf16', action='store_true',
                        help='Run the backbone and transformer under bfloat16 autocast. '
                             'Numerically sensitive parts (prototype neck normalization/'
                             'quantization, MSDA op, detection heads, and criterion/matcher) '
                             'stay fp32. bf16 shares fp32 exponent range, so no gradient '
                             'scaler is needed. Off by default (identical to fp32).')


def set_rng_states(rng_state_info: Union[int, Dict[str, Any]]):
    """Deterministically seed or restore RNG states (adapted from transformers.Trainer)."""
    if isinstance(rng_state_info, int):
        seed = rng_state_info
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    elif isinstance(rng_state_info, dict):
        random.setstate(rng_state_info["python"])
        np.random.set_state(rng_state_info["numpy"])
        torch.random.set_rng_state(rng_state_info["cpu"])
        if torch.cuda.is_available() and "cuda" in rng_state_info:
            # Assumes a single GPU per process (single-GPU run or one DDP worker
            # with torch.cuda.set_device already called).
            torch.cuda.random.set_rng_state(rng_state_info["cuda"])
    else:
        raise TypeError(f"Could not process random state description {rng_state_info} of type {type(rng_state_info)}")


def get_rng_states() -> Dict[str, Any]:
    rng_states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_states["cuda"] = torch.cuda.random.get_rng_state()
    return rng_states


class ParameterScheduler:
    """Schedule selected model/loss hyperparameters across training epochs.

    Syntax for scheduled parameters (plain floats mean constant):
        starting_value[--relative_timepoint:intermediate_value]*--final_value
    where each relative_timepoint is strictly in (0, 1) and strictly increasing.
    """

    _params = (
        'hardmax_prototypes', 'hardmax_backward', 'proto_align_coef',
    )

    def __init__(self, args) -> None:
        """Parse parameter schedules without mutating `args` in-place.

        `self.initial_args` is a shallow copy of `args` with scheduled parameters
        replaced by their initial float values for model/criterion construction.
        """
        self.model = None
        self.loss_criterion = None
        self.total_epochs = args.epochs

        self.cli_args = args
        self.initial_args = copy.copy(args)
        self.modulations = []
        self.init_modulations()
        self.current_config = {}

    def init_modulations(self):
        self.modulations = []
        for param_name in ParameterScheduler._params:
            if not hasattr(self.cli_args, param_name):
                continue
            attr_val = getattr(self.cli_args, param_name)
            if isinstance(attr_val, (int, float)):
                setattr(self.initial_args, param_name, float(attr_val))
                continue
            if not isinstance(attr_val, str):
                raise ValueError(f"Parameter {param_name} has invalid type {type(attr_val)}")

            attr_parts = [part.strip() for part in attr_val.split('--')]
            if any(el == '' for el in attr_parts):
                raise ValueError(f"Parameter {param_name} is malformed: {attr_val!r}")

            attr_data = []
            for p_idx, part in enumerate(attr_parts):
                pieces = part.split(':')
                if len(pieces) == 2:
                    if p_idx in (0, len(attr_parts) - 1):
                        raise ValueError(
                            f"Parameter {param_name}: first and last schedule values have fixed timepoints (got {part!r})"
                        )
                    time_marker = float(pieces[0])
                    if not (0.0 < time_marker < 1.0):
                        raise ValueError(
                            f"Parameter {param_name}: intermediate timepoint must be strictly in (0, 1), got {time_marker}"
                        )
                    attr_data.append((time_marker, float(pieces[1])))
                elif len(pieces) == 1:
                    if p_idx not in (0, len(attr_parts) - 1):
                        raise ValueError(
                            f"Parameter {param_name}: intermediate value {part!r} requires a 'time:value' marker"
                        )
                    t = 0.0 if p_idx == 0 else 1.0
                    attr_data.append((t, float(pieces[0])))
                else:
                    raise ValueError(f"Parameter {param_name}: schedule segment {part!r} is malformed")

            # Verify strictly increasing timepoints so interpolation cannot divide by zero
            for (t0, _), (t1, _) in zip(attr_data, attr_data[1:]):
                if t1 <= t0:
                    raise ValueError(
                        f"Parameter {param_name}: schedule timepoints must be strictly increasing, got {t0} followed by {t1}"
                    )

            setattr(self.initial_args, param_name, attr_data[0][1])
            if len(attr_data) > 1:
                self.modulations.append((param_name, attr_data))

    def pass_model(self, model: DeformableDETR, criterion: SetCriterion):
        self.model = model
        self.loss_criterion = criterion

    def value_at(self, param_name: str, epoch_idx: int) -> float:
        """Return the scheduled float value of `param_name` at `epoch_idx`."""
        stage_in_run = epoch_idx / (self.total_epochs - 1) if self.total_epochs > 1 else 0.0
        stage_in_run = max(0.0, min(1.0, stage_in_run))

        for name, attr_data in self.modulations:
            if name != param_name:
                continue
            for start_idx in range(len(attr_data) - 1):
                start_p, start_v = attr_data[start_idx]
                end_p, end_v = attr_data[start_idx + 1]
                if start_p <= stage_in_run <= end_p:
                    stage = (stage_in_run - start_p) / (end_p - start_p)
                    return _lerp(start_v, end_v, stage)
            raise RuntimeError(f"Did not establish value for param {param_name} at stage {stage_in_run}")
        return float(getattr(self.initial_args, param_name))

    def step(self, epoch_idx, silent=True):
        """Update scheduled parameters for `epoch_idx` (expected in [0, total_epochs - 1])."""
        self.current_config = {}
        if self.model is None:
            raise RuntimeError("ParameterScheduler.pass_model() must be called before step().")

        for param_name, _ in self.modulations:
            cur_val = self.value_at(param_name, epoch_idx)
            if self.set_value(param_name, cur_val, silent):
                self.current_config[param_name] = cur_val

    def set_value(self, param_name, value, silent=True) -> bool:
        neck = self.model.active_neck
        if neck is None:
            # --no_neck mode: prototype hyperparameters do not apply
            return False

        if not silent:
            print_on_master(f"Updated {param_name: <24} to {value:.5}")

        if param_name == 'hardmax_prototypes':
            neck.hardmax_prototypes = value
        elif param_name == 'hardmax_backward':
            neck.hardmax.backward_factor = value
        elif param_name == 'proto_align_coef':
            if 'loss_proto_align' not in self.loss_criterion.weight_dict:
                return False
            self.loss_criterion.weight_dict['loss_proto_align'] = value
        else:
            raise ValueError(f"Unknown parameter name {param_name}")
        return True


@contextmanager
def suppress_stdout():
    """Context manager for suppressing undesired stdout text."""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
