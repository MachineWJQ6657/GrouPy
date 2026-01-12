
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from groupy.gconv.make_gconv_indices import (
    make_c4_z2_indices, make_c4_p4_indices,
    make_d4_z2_indices, make_d4_p4m_indices,
    flatten_indices
)

def transform_filter_2d(w, flat_indices, shape_info):
    """
    Transform filters using precomputed indices.
    
    Args:
        w: Weight tensor of shape (no, ni * nti, n, n)
        flat_indices: LongTensor of shape (nto, nti, n, n) containing flattened indices
        shape_info: Tuple of (no, nto, ni, nti, n)
        
    Returns:
        transformed_w: (no * nto, ni * nti, n, n)
    """
    no, nto, ni, nti, n = shape_info
    
    # w: (no, ni * nti, n, n)
    # We want to view it as (no, ni, nti * n * n) but we must respect the layout.
    # Groupy convention: input channels (ni * nti) are stacked as ni groups of nti.
    # So we reshape to (no, ni, nti, n, n).
    w = w.view(no, ni, nti, n, n)
    
    # Permute to put the lookup axes (nti, n, n) first, and flatten them
    # Target flat shape: (nti * n * n, no, ni)
    # Current: (no, ni, nti, n, n) -> permute(2, 3, 4, 0, 1) -> (nti, n, n, no, ni)
    w_perm = w.permute(2, 3, 4, 0, 1).contiguous()
    w_flat = w_perm.view(nti * n * n, no * ni)
    
    # Use embedding to look up indices
    # flat_indices shape: (nto, nti, n, n)
    # output shape: (nto, nti, n, n, no * ni)
    inds = flat_indices
    out = F.embedding(inds.view(-1), w_flat)
    out = out.view(nto, nti, n, n, no, ni)
    
    # We want output shape: (no * nto, ni * nti, n, n)
    # Current: (nto, nti, n, n, no, ni)
    # Target dims: no(4), nto(0), ni(5), nti(1), n(2), n(3)
    out = out.permute(4, 0, 5, 1, 2, 3).contiguous()
    
    # Collapse dims
    transformed_w = out.view(no * nto, ni * nti, n, n)
    return transformed_w


class GConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, ksize, h_input, h_output, stride=1, padding=0, bias=True):
        super(GConv2D, self).__init__()
        
        self.ksize = ksize
        self.stride = stride
        self.padding = padding
        self.h_input = h_input
        self.h_output = h_output
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Determine number of transformations and indices function
        if h_input == 'Z2' and h_output == 'C4':
            make_indices = make_c4_z2_indices
            self.nti = 1
            self.nto = 4
        elif h_input == 'C4' and h_output == 'C4':
            make_indices = make_c4_p4_indices
            self.nti = 4
            self.nto = 4
        elif h_input == 'Z2' and h_output == 'D4':
            make_indices = make_d4_z2_indices
            self.nti = 1
            self.nto = 8
        elif h_input == 'D4' and h_output == 'D4':
            make_indices = make_d4_p4m_indices
            self.nti = 8
            self.nto = 8
        else:
            raise ValueError(f"Unknown (h_input, h_output) pair: ({h_input}, {h_output})")
            
        # Compute indices
        # make_indices returns indices for (nti, n, n). flatten_indices linearizes them.
        inds = flatten_indices(make_indices(ksize=ksize))
        # inds is numpy array. Convert to torch buffer.
        self.register_buffer('gconv_indices', torch.from_numpy(inds).long())
        
        # Initialize weights
        # Weight shape: (out_channels, in_channels * nti, ksize, ksize)
        # Note: in_channels from user is "ni", not "ni * nti".
        # But for 'Z2' input, nti=1.
        
        w_shape = (out_channels, in_channels * self.nti, ksize, ksize)
        self.weight = nn.Parameter(torch.Tensor(*w_shape))
        
        if bias:
            # Bias is shared across group transformations?
            # In TF: "use a single scalar bias per G-feature map... by replicating"
            # Here output channels = out_channels * nto.
            # We want one bias parameter per out_channel, replicated nto times.
            self.bias_param = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias_param', None)
            
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_param is not None:
             fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
             bound = 1 / math.sqrt(fan_in)
             nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, input):
        # input shape: (batch, in_channels * nti, h, w)
        # Transform filter
        shape_info = (self.out_channels, self.nto, self.in_channels, self.nti, self.ksize)
        transformed_weight = transform_filter_2d(self.weight, self.gconv_indices, shape_info)
        
        # Prepare bias
        if self.bias_param is not None:
            # Expand bias: (out_channels) -> (out_channels * nto)
            # We want [b1, b1, b1, b1, b2, b2, b2, b2, ...] or [b1, b2, ..., b1, b2]?
            # Groupy layout: "out channels" are ni * nti?
            # Let's check transform_filter output: (no * nto, ...).
            # The output channels are ordered as: blocks of 'ni' transformed by 'nto'?
            # Actually, `no` is the user-specified channel count.
            # The standard in Groupy is usually (channels, transformations) or (transformations, channels)?
            # In GArray/Gfunc, data is (channels, transformations) or transformations are last dims.
            # But in Conv, we flatten.
            # transform_filter returns (no, nto, ...) but reshaped to (no * nto).
            # The reshape is `(no * nto, ...)` from `(no, nto, ...)`.
            # So the order is: ch1_t1, ch1_t2, ..., ch2_t1, ch2_t2... 
            # WAIT. reshape `(no * nto)` from `(no, nto)` means `out[i*nto + j]` corresponds to `ch_i, trans_j`.
            # So channel `i` is fastest varying? No.
            # `(no, nto)` -> `0,0`, `0,1`, `0,2`.
            # So `trans` is inner dimension. `channel` is outer.
            # So we have `nto` copies of channel 0, then `nto` copies of channel 1.
            # So we need to repeat each bias element `nto` times.
            bias = self.bias_param.view(-1, 1).repeat(1, self.nto).view(-1)
        else:
            bias = None
            
        return F.conv2d(input, transformed_weight, bias, self.stride, self.padding)

class P4ConvZ2(GConv2D):
    def __init__(self, in_channels, out_channels, ksize, stride=1, padding=0, bias=True):
        super().__init__(in_channels, out_channels, ksize, 'Z2', 'C4', stride, padding, bias)

class P4ConvP4(GConv2D):
    def __init__(self, in_channels, out_channels, ksize, stride=1, padding=0, bias=True):
        super().__init__(in_channels, out_channels, ksize, 'C4', 'C4', stride, padding, bias)

class P4MConvZ2(GConv2D):
    def __init__(self, in_channels, out_channels, ksize, stride=1, padding=0, bias=True):
        super().__init__(in_channels, out_channels, ksize, 'Z2', 'D4', stride, padding, bias)

class P4MConvP4M(GConv2D):
    def __init__(self, in_channels, out_channels, ksize, stride=1, padding=0, bias=True):
        super().__init__(in_channels, out_channels, ksize, 'D4', 'D4', stride, padding, bias)
