"""
UNet Model for Medical Image Enhancement
File: ai-models/architectures/xray/enhancement/unet_enhancement.py

A robust UNet implementation optimized for medical image enhancement
with skip connections and residual blocks for better feature preservation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class DoubleConv(nn.Module):
    """Double Convolution Block with BatchNorm and ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int, residual: bool = False):
        super().__init__()
        self.residual = residual
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Residual connection adjustment
        if self.residual and in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.residual_conv = None
    
    def forward(self, x):
        out = self.double_conv(x)
        
        if self.residual:
            residual = x
            if self.residual_conv is not None:
                residual = self.residual_conv(x)
            out = out + residual
            
        return out

class AttentionGate(nn.Module):
    """Attention Gate for better feature selection"""
    
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi

class UNet(nn.Module):
    """
    Enhanced UNet for Medical Image Enhancement
    
    Features:
    - Skip connections for detail preservation
    - Optional attention gates for better feature selection
    - Residual connections in conv blocks
    - Flexible architecture configuration
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: List[int] = [64, 128, 256, 512],
        use_attention: bool = False,
        use_residual: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.use_attention = use_attention
        self.features = features
        
        # Encoder (Contracting Path)
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        in_ch = in_channels
        for feature in features:
            self.encoder.append(DoubleConv(in_ch, feature, residual=use_residual))
            in_ch = feature
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, residual=use_residual)
        self.bottleneck_dropout = nn.Dropout2d(dropout)
        
        # Decoder (Expanding Path)
        self.decoder = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        
        # Attention gates (if enabled)
        if use_attention:
            self.attention_gates = nn.ModuleList()
        
        reversed_features = features[::-1]  # [512, 256, 128, 64]
        
        for i, feature in enumerate(reversed_features):
            # Upsampling
            self.upconvs.append(
                nn.ConvTranspose2d(
                    feature * 2 if i == 0 else feature,
                    feature,
                    kernel_size=2,
                    stride=2
                )
            )
            
            # Attention gate
            if use_attention:
                self.attention_gates.append(
                    AttentionGate(F_g=feature, F_l=feature, F_int=feature // 2)
                )
            
            # Decoder conv block
            self.decoder.append(
                DoubleConv(feature * 2, feature, residual=use_residual)
            )
        
        # Final output layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        # Store skip connections
        skip_connections = []
        
        # Encoder path
        for encoder_block in self.encoder:
            x = encoder_block(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        x = self.bottleneck_dropout(x)
        
        # Reverse skip connections for decoder
        skip_connections = skip_connections[::-1]
        
        # Decoder path
        for i, (upconv, decoder_block) in enumerate(zip(self.upconvs, self.decoder)):
            # Upsampling
            x = upconv(x)
            
            # Get corresponding skip connection
            skip = skip_connections[i]
            
            # Apply attention gate if enabled
            if self.use_attention:
                skip = self.attention_gates[i](g=x, x=skip)
            
            # Handle size mismatch between upsampled and skip connection
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            # Concatenate skip connection
            x = torch.cat([skip, x], dim=1)
            
            # Apply decoder block
            x = decoder_block(x)
        
        # Final output
        x = self.final_conv(x)
        
        # Use sigmoid for normalized output (0-1 range)
        return torch.sigmoid(x)
    
    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'Enhanced UNet',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'features': self.features,
            'use_attention': self.use_attention,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Approximate size in MB
        }

def create_unet_variants():
    """Create different UNet variants for experimentation"""
    
    variants = {
        'unet_basic': UNet(
            in_channels=1,
            out_channels=1,
            features=[64, 128, 256, 512],
            use_attention=False,
            use_residual=False
        ),
        
        'unet_residual': UNet(
            in_channels=1,
            out_channels=1,
            features=[64, 128, 256, 512],
            use_attention=False,
            use_residual=True
        ),
        
        'unet_attention': UNet(
            in_channels=1,
            out_channels=1,
            features=[64, 128, 256, 512],
            use_attention=True,
            use_residual=True
        ),
        
        'unet_lightweight': UNet(
            in_channels=1,
            out_channels=1,
            features=[32, 64, 128, 256],
            use_attention=False,
            use_residual=True
        ),
        
        'unet_deep': UNet(
            in_channels=1,
            out_channels=1,
            features=[64, 128, 256, 512, 1024],
            use_attention=True,
            use_residual=True
        )
    }
    
    return variants

if __name__ == "__main__":
    # Test different UNet variants
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test input (batch_size=1, channels=1, height=512, width=512)
    test_input = torch.randn(1, 1, 512, 512).to(device)
    
    print("Testing UNet Variants for Medical Image Enhancement")
    print("=" * 60)
    
    variants = create_unet_variants()
    
    for name, model in variants.items():
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            output = model(test_input)
            info = model.get_model_info()
        
        print(f"\n{name.upper()}:")
        print(f"  Input shape: {test_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Parameters: {info['total_parameters']:,}")
        print(f"  Model size: {info['model_size_mb']:.1f} MB")
        print(f"  Features: {info['features']}")
        print(f"  Attention: {info['use_attention']}")
        
        # Test forward pass timing
        model.train()
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        if torch.cuda.is_available():
            start_time.record()
            _ = model(test_input)
            end_time.record()
            torch.cuda.synchronize()
            inference_time = start_time.elapsed_time(end_time)
            print(f"  Inference time: {inference_time:.2f} ms")
        
        print(f"  Memory usage: {torch.cuda.memory_allocated() / 1024**2:.1f} MB" if torch.cuda.is_available() else "  Memory usage: N/A (CPU)")
        
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print(f"\n{'='*60}")
    print("All UNet variants tested successfully!")
    print("Choose the best variant based on your requirements:")
    print("  • unet_basic: Fast, simple architecture")
    print("  • unet_residual: Better gradient flow")  
    print("  • unet_attention: Best quality, slower inference")
    print("  • unet_lightweight: For mobile/edge deployment")
    print("  • unet_deep: Maximum capacity for complex enhancement")