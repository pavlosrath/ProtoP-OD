# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------


"""Visualization utilities for ProtoP-OD."""

from typing import Tuple

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur


@torch.no_grad()
def attn_info_to_maps(
    attn_info: Tuple[torch.Tensor, torch.Tensor],
    map_shape: Tuple[int, int],
    blur_kernel_size: int = 0,
) -> torch.Tensor:
    """Estimate spatial attention maps for each detection proposal.

    Parameters:
        attn_info: Tuple of ``(sampling_locations, attention_weights)`` from the decoder.
        map_shape: Target ``(height, width)`` of the attention maps.
        blur_kernel_size: Size of the Gaussian kernel used to blur the attention maps.
            If 0, no blurring is applied.

    Returns:
        Attention maps tensor of shape ``(num_queries, height, width)``.
    """
    # attn_info[0]: (batch, num_queries, total_heads, n_levels=1, n_points, 2=(x, y))
    sampling_locations = attn_info[0][0].flatten(1, 3).clamp(0., 1.).cpu()
    attention_weights = attn_info[1][0].flatten(1, 3).cpu()

    q = sampling_locations.shape[0]
    h, w = map_shape
    latent_h, latent_w = (h - 1) * 3 + 1, (w - 1) * 3 + 1

    output = []
    for q_idx in range(q):
        # sampling_locations are (x, y), so bin counts are (latent_w, latent_h) before .T -> (H, W)
        attn_map = torch.histogramdd(
            input=sampling_locations[q_idx],
            bins=(latent_w, latent_h),
            range=[0., 1., 0., 1.],
            weight=attention_weights[q_idx],
        ).hist.T
        output.append(attn_map)
    output = torch.stack(output)

    # Optionally diffuse sparse deformable attention activations for visualization readability.
    if blur_kernel_size > 0:
        output = gaussian_blur(output, kernel_size=blur_kernel_size)

    output = F.interpolate(output[None, ...], size=(h, w), mode='bilinear', antialias=True)[0]
    output = F.normalize(output.flatten(1), p=1, dim=1).unflatten(1, (h, w))
    return output
