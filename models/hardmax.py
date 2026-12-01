# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------
# Based off: https://github.com/aced125/sparsemax/blob/master/sparsemax/sparsemax.py
# ------------------------------------------------------------------------


"""
One-hot quantization with straight-through gradient estimation.

Follows the VQ-VAE straight-through estimator pattern
    (e.g., https://github.com/iovdin/vq-vae-pytorch/blob/master/vq-vae-img.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Hardmax(nn.Module):
    __constants__ = ["dim", "backward_factor"]

    def __init__(self, dim: int = -1, backward_factor: float = 1.0):
        super().__init__()

        self.dim = dim
        self.backward_factor = backward_factor
    
    def __setstate__(self, state):
        self.__dict__.update(state)

    def forward(self, input):
        return HardmaxFunction.apply(input, self.dim, self.backward_factor)

    def extra_repr(self):
        return f"dim={self.dim},backward_factor={self.backward_factor}"


class HardmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, input: torch.Tensor, dim: int = -1,
        backward_factor: float = 1.0,
    ):
        input_dim = input.dim()
        if input_dim <= dim or dim < -input_dim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-{input_dim}, {input_dim - 1}], but got {dim})"
            )

        # save context (only backward_factor is needed by backward())
        ctx.backward_factor = backward_factor

        # put dim to operate on to the end
        input = input.transpose(dim, -1)

        input_shape = input.shape
        indices = input.argmax(dim=-1)
        
        output = F.one_hot(indices, input_shape[-1]).to(dtype=input.dtype)

        # reset dim order
        output = output.transpose(dim, -1)

        return output


    @staticmethod
    def backward(ctx, grad_output):
        """ Straight-through estimator
        Propagate weakened or no gradients:
        I.e., ignore the quantization step during backward pass.

        Parameters:
            ctx : torch.autograd.Function
                Context
            grad_output : torch.Tensor
                Gradient of the output

        Returns:
            Tuple[torch.Tensor, None, None]
                Gradient w.r.t. input, followed by None for dim and backward_factor.
        """
        grad_input = grad_output * ctx.backward_factor
        return grad_input, None, None
