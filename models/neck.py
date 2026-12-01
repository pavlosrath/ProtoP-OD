# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------


"""
Module for matching the input embeddings with a set of learned prototypes.
The goal is that the prototypes become meaningful and facilitate generalization.

'Neck' refers to the position of the module:
It can be fitted between the backbone and the transformer encoder, or between
the encoder and the decoder.
"""

from math import floor, ceil
from typing import Tuple, Union

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .hardmax import Hardmax


def proto_width(prototype_c: int) -> int:
    """Hidden width for the prototype pre-processing MLP.

    The model should theoretically be able to distinguish activations with width
    ceil(log2(prototype_c)), but uses a wider hidden layer in practice.
    """
    return max(256, ceil(prototype_c * 2 / 3))


class PrototypeNeck(nn.Module):
    def __init__(self, inp_channel_c: int, prototype_c: int,
                 output_dim: int, use_sparsemax: bool = False,
                 hardmax_prototypes: float = 0.0,
                 hardmax_backward_factor: float = 0.01,
                 ):
        """
        Parameters:
            inp_channel_c: Number of input feature channels.
            prototype_c: Number of learned prototypes.
            output_dim: Number of output feature channels projected back to the transformer.
            use_sparsemax: If True, normalize prototype scores with Sparsemax instead of Softmax.
            hardmax_prototypes: Probability of using one-hot Hardmax quantization per training
                sample. Values >= 1.0 also apply Hardmax during evaluation.
            hardmax_backward_factor: Gradient scaling factor for Hardmax straight-through estimation.
        """
        super().__init__()

        self.inp_channel_c = inp_channel_c
        self.prototype_width = proto_width(prototype_c)

        self.pre_process = nn.Sequential(
            nn.Linear(inp_channel_c, self.prototype_width),
            nn.ReLU(),
            nn.Linear(self.prototype_width, self.prototype_width),
            nn.ReLU()
        )

        self.prototype_embedding = nn.Linear(
            self.prototype_width,
            prototype_c,
        )

        if use_sparsemax:
            try:
                from sparsemax import Sparsemax
            except ImportError as exc:
                raise ImportError(
                    "The 'sparsemax' package is required when --sparse_neck is enabled. "
                    "Install it with: pip install sparsemax"
                ) from exc
            self.normalization = Sparsemax(dim=3)
        else:
            self.normalization = nn.Softmax(dim=3)

        self.hardmax = Hardmax(
            backward_factor=hardmax_backward_factor,
        )
        self.hardmax_prototypes = hardmax_prototypes

        self.post_processor = nn.Linear(
            prototype_c, output_dim)

    def forward(self, x: Tensor, need_weights=True) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Inputs:
            x: input feature map (B, inp_channel_c, H, W)
        Returns:
            output: projected feature map (B, output_dim, H, W)
            prototype_weights (if need_weights): (B, prototype_c, H, W)
                normalized prototype activation distributions (non-negative, summing to 1
                over the prototype dimension), including Hardmax quantization on selected
                samples.
        """
        # move channel dim to the end: (B, H, W, prototype_width)
        keys = self.pre_process(x.permute(0, 2, 3, 1))
        proto_embedding = self.prototype_embedding(keys)

        # Prototype normalization/quantization (softmax/sparsemax + Hardmax straight-through over
        # the prototype dimension) is numerically sensitive and feeds the entropy/perplexity metric
        # and the alignment log() in the loss, so force it to fp32 even under bf16 autocast. The
        # returned prototype_weights (i.e. prototype_maps) stay fp32; post_processor runs under
        # ambient autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            proto_embedding = proto_embedding.float()

            if self.hardmax_prototypes >= 1.0:
                prototype_weights = self.hardmax(F.layer_norm(proto_embedding, (proto_embedding.shape[-1],)))
            elif self.training and self.hardmax_prototypes > 0.0:
                hardmax_mask = torch.rand(keys.shape[0]) < self.hardmax_prototypes
                if hardmax_mask.all():
                    prototype_weights = self.hardmax(F.layer_norm(proto_embedding, (proto_embedding.shape[-1],)))
                else:
                    prototype_weights = self.normalization(proto_embedding)
                    if hardmax_mask.any():
                        hard_idx = hardmax_mask.nonzero(as_tuple=True)[0].to(device=x.device)
                        hard_proto_emb = proto_embedding.index_select(0, hard_idx)
                        hard_weights = self.hardmax(F.layer_norm(hard_proto_emb, (proto_embedding.shape[-1],)))
                        prototype_weights = prototype_weights.index_copy(0, hard_idx, hard_weights)
            else:
                prototype_weights = self.normalization(proto_embedding)

        output = F.relu(self.post_processor(prototype_weights)).permute(0, 3, 1, 2)

        if need_weights:
            return output, prototype_weights.permute(0, 3, 1, 2)
        return output


# Donor classes whose prototype slots may be reassigned to a more useful class.
COCO_unused_idxs = [0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83]
# Recipient class(es). Intended behavior: give *only* the person class (index 1) —
# the most populous and diverse COCO class — additional prototype slots. Because this
# list holds a single entry, the zip() in PrototypeInfo pairs it element-wise with only
# the first donor (index 0), so exactly one unused class is remapped onto person and the
# remaining donor indices are intentionally ignored. Swapping in the commented-out list
# below (matched pairwise against COCO_unused_idxs) enables a many-to-many redistribution.
COCO_popular_class_idxs = [1]  # alternatively [1, 3, 10, 44, 47, 62, 67, 84]


class PrototypeInfo:
    """Class that contains the association of prototypes to classes.

    This information is used for the custom losses that refer to the prototypes.
    """

    def __init__(self, prototype_c, class_c, ds=None):
        """
        Parameters:
            prototype_c: Total number of prototypes.
            class_c: Number of class slots to distribute prototypes across.
            ds: Dataset name; if recognized ('coco*'), remaps donor class slots
                according to COCO_unused_idxs -> COCO_popular_class_idxs.
        """
        self.prototype_c = prototype_c
        self.class_c = class_c

        # assign each prototype, represented by an element in the list,
        # to a class, approx. evenly
        self.class_assignment = [floor(i / prototype_c * class_c) for i in range(prototype_c)]

        # reassign prototypes from unused class(es) to the configured recipient class(es)
        # (by default only class 0 -> person; see COCO_popular_class_idxs above)
        if ds is not None and ds.startswith('coco'):
            cls_mapping = {old: new for old, new in zip(COCO_unused_idxs, COCO_popular_class_idxs)}

            self.class_assignment = [cls_mapping.get(cls_idx, cls_idx)
                                     for cls_idx in self.class_assignment]


def build_prototype_neck(args, input_channel_n, output_channel_n, max_obj_class_id) -> Tuple[PrototypeNeck, PrototypeInfo]:
    """Build the prototype neck and its prototype-to-class assignment metadata."""
    neck_module = PrototypeNeck(
        input_channel_n, args.prototype_n,
        output_channel_n,
        use_sparsemax=args.sparse_neck,
        hardmax_prototypes=args.hardmax_prototypes,
        hardmax_backward_factor=args.hardmax_backward,
    )

    # Paper-faithful slot count: COCO category IDs run 1..90 (max_obj_class_id=90);
    # class_c = max_obj_class_id + 2 = 92 includes index 0 (remapped to person) and
    # trailing index 91 (unaligned/background prototype slots, matching the paper's
    # exact per-class prototype counts: 7 for person at 300 prototypes, 4 at 150).
    prototype_info = PrototypeInfo(args.prototype_n, class_c=max_obj_class_id + 2,
                                   ds=args.dataset_file)
    return neck_module, prototype_info
