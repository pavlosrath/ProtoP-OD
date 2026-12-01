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
Backbone modules.
"""

from typing import Dict, List

import torch
from torch import nn
import torch.nn.functional as F
import torchvision
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models import ResNet50_Weights, ResNet101_Weights

from util.misc import NestedTensor

from .position_encoding import build_position_encoding


class BackboneBase(nn.Module):
    def __init__(self, backbone: nn.Module, train_backbone: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or ('layer2' not in name and 'layer3' not in name and 'layer4' not in name):
                parameter.requires_grad_(False)
        return_layers = {'layer4': "0"}
        self.strides = [32]
        self.num_channels = [2048]
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.body.to(memory_format=torch.channels_last)

    def forward(self, tensor_list: NestedTensor):
        x_in = tensor_list.tensors
        if x_in.ndim == 4:
            x_in = x_in.to(memory_format=torch.channels_last)
        xs = self.body(x_in)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 dilation: bool):
        norm_layer = FrozenBatchNorm2d
        if name == 'resnet50':
            backbone = torchvision.models.resnet50(
                replace_stride_with_dilation=[False, False, dilation],
                weights=ResNet50_Weights.IMAGENET1K_V2, norm_layer=norm_layer)
        elif name == 'resnet101':
            backbone = torchvision.models.resnet101(
                replace_stride_with_dilation=[False, False, dilation],
                weights=ResNet101_Weights.IMAGENET1K_V2, norm_layer=norm_layer)
        else:
            raise NotImplementedError(f"unknown backbone: {name}")
        super().__init__(backbone, train_backbone)
        if dilation:
            self.strides[-1] = self.strides[-1] // 2


class Joiner(nn.Module):
    def __init__(self, backbone, position_embedding):
        super().__init__()
        self.backbone = backbone
        self.position_embedding = position_embedding
        self.strides = backbone.strides
        self.num_channels = backbone.num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.backbone(tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for _, x in sorted(xs.items()):
            out.append(x)
            pos.append(self.position_embedding(x).to(x.tensors.dtype))
        return out, pos


def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    backbone = Backbone(args.backbone, train_backbone, args.dilation)
    return Joiner(backbone, position_embedding)
