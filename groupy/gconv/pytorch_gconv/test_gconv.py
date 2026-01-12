
import torch
import numpy as np
import pytest
from groupy.gconv.pytorch_gconv import P4ConvZ2, P4ConvP4, P4MConvZ2, P4MConvP4M
from groupy.gfunc.z2func_array import Z2FuncArray
from groupy.gfunc.p4func_array import P4FuncArray
from groupy.gfunc.p4mfunc_array import P4MFuncArray
import groupy.garray.C4_array as C4a
import groupy.garray.D4_array as D4a

def check_equivariance(layer_cls, input_array_cls, output_array_cls, point_group, nti, nto):
    # Setup
    # Use bias=False to simplify checking pure convolution equivariance, 
    # though bias should also be equivariant if handled correctly.
    # Let's test with bias=True to verify bias broadcasting.
    layer = layer_cls(in_channels=1, out_channels=1, ksize=3, padding=1, bias=True)
    layer.eval() # Ensure deterministic (though no dropout/batchnorm involved)
    
    # Generate random input
    # shape: (batch, in_channels * nti, H, W)
    B = 2
    C = 1
    H, W = 5, 5
    im_data = np.random.randn(B, C * nti, H, W).astype(np.float32)
    im_tensor = torch.from_numpy(im_data)
    
    # Run model on original image
    with torch.no_grad():
        out_tensor = layer(im_tensor)
        
    out_data = out_tensor.numpy()
    
    # Transform input image
    # Reshape for FuncArray: (B, C, [nti], H, W)
    if nti > 1:
        im_data_reshaped = im_data.reshape(B, C, nti, H, W)
    else:
        im_data_reshaped = im_data.reshape(B, C, H, W)
        
    f = input_array_cls(im_data_reshaped)
    g = point_group.rand(size=()) # Random element
    gf = g * f
    
    # Get transformed input data
    im_trans_data = gf.v
    # Flatten back to (B, C*nti, H, W)
    if nti > 1:
        im_trans_data = im_trans_data.reshape(B, C * nti, H, W)
    else:
        im_trans_data = im_trans_data.reshape(B, C, H, W) # C*1
        
    im_trans_tensor = torch.from_numpy(im_trans_data.astype(np.float32))
    
    # Run model on transformed input
    with torch.no_grad():
        out_trans_tensor = layer(im_trans_tensor)
    
    out_trans_data = out_trans_tensor.numpy()
    
    # We want to verify: layer(g * input) == g * layer(input)
    # So we take out_trans_data (LHS) and transform it back by g^-1
    # g^-1 * out_trans_data should equal out_data
    
    if nto > 1:
        out_trans_reshaped = out_trans_data.reshape(B, C, nto, H, W)
    else:
        out_trans_reshaped = out_trans_data.reshape(B, C, H, W)
        
    f_out = output_array_cls(out_trans_reshaped)
    ginv_f_out = g.inv() * f_out
    
    result_data = ginv_f_out.v
    if nto > 1:
        result_data = result_data.reshape(B, C * nto, H, W)
    else:
        result_data = result_data.reshape(B, C, H, W)
        
    # Compare
    # Note: floating point differences can accumulate
    assert np.allclose(out_data, result_data, atol=1e-5, rtol=1e-4)

def test_p4_z2_equivariance():
    check_equivariance(P4ConvZ2, Z2FuncArray, P4FuncArray, C4a, 1, 4)

def test_p4_p4_equivariance():
    check_equivariance(P4ConvP4, P4FuncArray, P4FuncArray, C4a, 4, 4)
    
def test_p4m_z2_equivariance():
    check_equivariance(P4MConvZ2, Z2FuncArray, P4MFuncArray, D4a, 1, 8)

def test_p4m_p4m_equivariance():
    check_equivariance(P4MConvP4M, P4MFuncArray, P4MFuncArray, D4a, 8, 8)
