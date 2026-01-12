
import torch
from groupy.gconv.pytorch_gconv import P4ConvZ2, P4ConvP4, P4MConvZ2, P4MConvP4M

def main():
    print("Running GrouPy PyTorch Example...")
    
    # 1. Lifting Layer: Z2 -> P4
    # Transform a standard 2D image into a function on the group P4 (rotations)
    # Input: (Batch, Channels, Height, Width)
    x = torch.randn(1, 3, 16, 16)
    print(f"Input shape: {x.shape}")
    
    c1 = P4ConvZ2(in_channels=3, out_channels=10, ksize=3, padding=1)
    y1 = c1(x)
    
    # Output shape: (Batch, OutParams * 4, Height, Width)
    # The 4 comes from the 4 rotation/elements in P4.
    # Groupy typically flattens the group dimension into the channel dimension.
    print(f"Layer 1 (P4ConvZ2) Output shape: {y1.shape}")
    print(f"  -> {y1.shape[1]} channels = 10 output_channels * 4 rotations")

    # 2. Group Convolution: P4 -> P4
    # Convolve a function on P4 with a kernel on P4
    c2 = P4ConvP4(in_channels=10, out_channels=20, ksize=3, padding=1)
    y2 = c2(y1)
    
    print(f"Layer 2 (P4ConvP4) Output shape: {y2.shape}")
    print(f"  -> {y2.shape[1]} channels = 20 output_channels * 4 rotations")
    
    # 3. Example with P4M (Rotations + Mirrors)
    print("\nRunning P4M Example (Rotations + Mirrors)...")
    c3 = P4MConvZ2(in_channels=3, out_channels=10, ksize=3, padding=1)
    y3 = c3(x)
    print(f"Layer 3 (P4MConvZ2) Output shape: {y3.shape}")
    print(f"  -> {y3.shape[1]} channels = 10 output_channels * 8 transformations")
    
    print("\nSuccess! PyTorch implementation is working.")

if __name__ == "__main__":
    main()
