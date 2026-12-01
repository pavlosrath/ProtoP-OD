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


import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import xavier_uniform_, constant_, normal_

from models.neck import PrototypeNeck
from models.ops.modules import MSDeformAttn


def _with_pos_embed(tensor, pos):
    return tensor if pos is None else tensor + pos


class _FeedForwardBlock(nn.Module):
    """Residual FFN + LayerNorm shared by transformer encoder and decoder layers."""
    def __init__(self, d_model: int, d_ffn: int, dropout: float, activation: str):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = self.linear2(self.dropout1(self.activation(self.linear1(x))))
        return self.norm(x + self.dropout2(residual))


class DeformableTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=8,
                 num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=1024, dropout=0.1,
                 activation="relu", return_intermediate_dec=False,
                 dec_n_points=4, enc_n_points=4):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead

        encoder_layer = DeformableTransformerEncoderLayer(d_model, dim_feedforward,
                                                          dropout, activation,
                                                          1, nhead, enc_n_points)
        self.encoder = DeformableTransformerEncoder(encoder_layer, num_encoder_layers)

        decoder_layer = DeformableTransformerDecoderLayer(d_model, dim_feedforward,
                                                          dropout, activation,
                                                          1, nhead, dec_n_points)
        self.decoder = DeformableTransformerDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec)

        # Only register level_embed when something consumes lvl_pos_embed (encoder layers or neck_after_encoder),
        # so DDP find_unused_parameters=False holds even for --enc_layers 0.
        self.level_embed = nn.Parameter(torch.Tensor(1, d_model)) if num_encoder_layers > 0 else None
        self.reference_points = nn.Linear(d_model, 2)

        # optional prototype neck placed between encoder and decoder
        self.neck = None

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        xavier_uniform_(self.reference_points.weight.data, gain=1.0)
        constant_(self.reference_points.bias.data, 0.)
        if self.level_embed is not None:
            normal_(self.level_embed)

    def set_neck(self, neck: PrototypeNeck):
        # called after __init__ so PrototypeNeck keeps its own parameter initialization
        self.neck = neck
        if self.level_embed is None:
            self.level_embed = nn.Parameter(torch.Tensor(1, self.d_model))
            normal_(self.level_embed)

    @staticmethod
    def get_valid_ratio(mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        return torch.stack([valid_ratio_w, valid_ratio_h], -1)

    def _flatten_inputs(self, srcs, masks, pos_embeds):
        """Flatten the single-level backbone features/masks/pos embeddings and derive
        spatial-shape bookkeeping for the deformable encoder and decoder."""
        if len(srcs) != 1:
            raise ValueError(f"ProtoP-OD expects a single feature level, got {len(srcs)}.")

        src, mask, pos_embed = srcs[0], masks[0], pos_embeds[0]
        _, _, h, w = src.shape
        src_flatten = src.flatten(2).transpose(1, 2)
        mask_flatten = mask.flatten(1)
        lvl_pos_embed_flatten = pos_embed.flatten(2).transpose(1, 2)
        if self.level_embed is not None:
            lvl_pos_embed_flatten = lvl_pos_embed_flatten + self.level_embed[0].view(1, 1, -1)
        spatial_shapes = torch.as_tensor([(h, w)], dtype=torch.long, device=src_flatten.device)
        level_start_index = spatial_shapes.new_zeros((1,))
        valid_ratios = self.get_valid_ratio(mask).unsqueeze(1)
        return (src_flatten, mask_flatten, lvl_pos_embed_flatten,
                spatial_shapes, level_start_index, valid_ratios)

    def _apply_neck_after_encoder(self, memory, spatial_shapes, lvl_pos_embed_flatten, bs, c):
        """Run the prototype neck on encoder `memory` (--neck_after_encoder placement)
        and re-flatten it back to (bs, pos_n, c).

        Returns `(memory, prototype_maps)`.
        """
        pos_n = memory.shape[1]
        h, w = spatial_shapes[0]
        memory, prototype_maps = self.neck(memory.transpose(1, 2).view(bs, c, h, w))
        memory = memory.view(bs, c, pos_n).transpose(1, 2)
        # Re-add positional embeddings so the decoder does not need dedicated
        # prototypes for spatial reasoning, followed by parameter-free LayerNorm
        # (retained to match the paper's --neck_after_encoder configuration).
        memory = memory + lvl_pos_embed_flatten
        memory = F.layer_norm(memory, (memory.shape[-1],))
        return memory, prototype_maps

    def forward(self, srcs, masks, pos_embeds, query_embed):
        # prepare input for encoder
        (src_flatten, mask_flatten, lvl_pos_embed_flatten,
         spatial_shapes, level_start_index, valid_ratios) = self._flatten_inputs(srcs, masks, pos_embeds)

        # encoder
        memory = self.encoder(src_flatten, spatial_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten)
        bs, _, c = memory.shape

        # optional prototype neck between encoder and decoder
        prototype_maps = None
        if self.neck is not None:
            memory, prototype_maps = self._apply_neck_after_encoder(
                memory, spatial_shapes, lvl_pos_embed_flatten, bs, c
            )

        # prepare input for decoder; keep reference_points in fp32 to avoid bf16 coordinate quantization
        query_embed, tgt = torch.split(query_embed, c, dim=1)
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)
        with torch.autocast(device_type=query_embed.device.type, enabled=False):
            reference_points = self.reference_points(query_embed.float()).sigmoid()
        init_reference_out = reference_points

        # decoder
        hs, inter_references, attn_info = self.decoder(
            tgt, reference_points, memory,
            spatial_shapes, level_start_index, valid_ratios, query_embed, mask_flatten
        )

        return hs, init_reference_out, inter_references, attn_info, prototype_maps


class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=1, n_heads=8, n_points=4):
        super().__init__()

        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.ffn = _FeedForwardBlock(d_model, d_ffn, dropout, activation)

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):
        src2, _ = self.self_attn(_with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, padding_mask)
        src = self.norm1(src + self.dropout1(src2))
        return self.ffn(src)


class DeformableTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
                indexing='ij',
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        return reference_points[:, :, None] * valid_ratios[:, None]

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for layer in self.layers:
            output = layer(output, pos, reference_points, spatial_shapes, level_start_index, padding_mask)
        return output


class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=1, n_heads=8, n_points=4):
        super().__init__()

        # cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # self attention (batch_first avoids transposes and hits SDPA fast path)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.ffn = _FeedForwardBlock(d_model, d_ffn, dropout, activation)

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes, level_start_index, src_padding_mask=None):
        # self attention
        q = k = _with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, tgt, need_weights=False)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # cross attention
        tgt2, attn_info = self.cross_attn(
            _with_pos_embed(tgt, query_pos),
            reference_points,
            src, src_spatial_shapes, level_start_index, src_padding_mask,
        )
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # ffn
        tgt = self.ffn(tgt)

        return tgt, attn_info


class DeformableTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate

    def forward(self, tgt, reference_points, src, src_spatial_shapes, src_level_start_index, src_valid_ratios,
                query_pos=None, src_padding_mask=None):
        output = tgt

        intermediate = []
        intermediate_reference_points = []
        attn_info = []

        reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None]

        for layer in self.layers:
            output, layer_attn_info = layer(
                output, query_pos, reference_points_input,
                src, src_spatial_shapes, src_level_start_index, src_padding_mask,
            )

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

            attn_info.append(layer_attn_info)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points), attn_info

        return output, reference_points, attn_info


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


def build_deformable_transformer(args, neck=None):
    result = DeformableTransformer(
        d_model=args.hidden_dim,
        nhead=args.nheads,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        activation="relu",
        return_intermediate_dec=True,
        dec_n_points=args.dec_n_points,
        enc_n_points=args.enc_n_points,
    )
    if neck is not None:
        result.set_neck(neck)

    return result
