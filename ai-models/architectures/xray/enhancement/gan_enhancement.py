"""
GAN Models for Medical Image Enhancement
File: ai-models/architectures/xray/enhancement/gan_enhancement.py

ESRGAN and CycleGAN implementations for medical image super-resolution
and enhancement with perceptual and adversarial losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional

class ResidualDenseBlock(nn.Module):
    """Residual Dense Block for ESRGAN Generator"""
    
    def __init__(self, in_channels: int = 64, growth_rate: int = 32, num_layers: int = 5):
        super().__init__()
        
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = in_channels + i * growth_rate
            self.convs.append(
                nn.Conv2d(in_ch, growth_rate, kernel_size=3, padding=1, bias=True)
            )
        
        # Feature fusion
        self.fusion = nn.Conv2d(
            in_channels + num_layers * growth_rate, 
            in_channels, 
            kernel_size=1, 
            bias=True
        )
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
    def forward(self, x):
        features = [x]
        
        for i, conv in enumerate(self.convs):
            new_feature = self.lrelu(conv(torch.cat(features, dim=1)))
            features.append(new_feature)
        
        # Fuse all features
        fused = self.fusion(torch.cat(features, dim=1))
        
        # Residual scaling (0.2 is common in ESRGAN)
        return x + fused * 0.2

class ResidualInResidualDenseBlock(nn.Module):
    """RRDB: Residual in Residual Dense Block"""
    
    def __init__(self, in_channels: int = 64, growth_rate: int = 32):
        super().__init__()
        
        self.rdb1 = ResidualDenseBlock(in_channels, growth_rate)
        self.rdb2 = ResidualDenseBlock(in_channels, growth_rate)
        self.rdb3 = ResidualDenseBlock(in_channels, growth_rate)
        
    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        
        # Residual scaling
        return x + out * 0.2

class PixelShuffle(nn.Module):
    """Pixel Shuffle upsampling for better quality than transpose conv"""
    
    def __init__(self, in_channels: int, scale_factor: int = 2):
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels, 
            in_channels * (scale_factor ** 2), 
            kernel_size=3, 
            padding=1
        )
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.lrelu(x)
        return x

class ESRGANGenerator(nn.Module):
    """
    Enhanced Super-Resolution GAN Generator
    
    Designed for medical image enhancement with:
    - Residual in Residual Dense Blocks (RRDB)
    - Pixel shuffle upsampling
    - Skip connections for detail preservation
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_features: int = 64,
        num_blocks: int = 16,
        scale_factor: int = 2
    ):
        super().__init__()
        
        self.scale_factor = scale_factor
        
        # First convolution
        self.conv_first = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1)
        
        # RRDB blocks
        self.rrdb_blocks = nn.ModuleList([
            ResidualInResidualDenseBlock(num_features)
            for _ in range(num_blocks)
        ])
        
        # Trunk convolution after RRDB blocks
        self.conv_trunk = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        
        # Upsampling layers
        num_upsample = int(math.log(scale_factor, 2))
        self.upsampling = nn.ModuleList()
        
        for _ in range(num_upsample):
            self.upsampling.append(PixelShuffle(num_features, scale_factor=2))
        
        # Final convolution layers
        self.conv_hr = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.conv_last = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
    def forward(self, x):
        # First convolution
        feat = self.conv_first(x)
        trunk = feat
        
        # RRDB blocks
        for rrdb in self.rrdb_blocks:
            trunk = rrdb(trunk)
        
        # Trunk convolution
        trunk = self.conv_trunk(trunk)
        
        # Add skip connection from first conv
        feat = feat + trunk
        
        # Upsampling
        for upsample in self.upsampling:
            feat = upsample(feat)
        
        # Final HR convolutions
        feat = self.lrelu(self.conv_hr(feat))
        out = self.conv_last(feat)
        
        return torch.tanh(out)  # Output in [-1, 1] range

class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator for medical image enhancement
    
    Uses spectral normalization and focuses on local patches
    rather than the entire image for better training stability.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_features: int = 64,
        num_layers: int = 3
    ):
        super().__init__()
        
        # First layer (no normalization)
        layers = [
            nn.Conv2d(in_channels, num_features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        ]
        
        # Intermediate layers
        nf_mult = 1
        for n in range(1, num_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            
            layers.extend([
                nn.Conv2d(
                    num_features * nf_mult_prev, 
                    num_features * nf_mult,
                    kernel_size=4, 
                    stride=2, 
                    padding=1
                ),
                nn.BatchNorm2d(num_features * nf_mult),
                nn.LeakyReLU(negative_slope=0.2, inplace=True)
            ])
        
        # Final layers
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** num_layers, 8)
        
        layers.extend([
            nn.Conv2d(
                num_features * nf_mult_prev, 
                num_features * nf_mult,
                kernel_size=4, 
                stride=1, 
                padding=1
            ),
            nn.BatchNorm2d(num_features * nf_mult),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        ])
        
        # Output layer
        layers.append(
            nn.Conv2d(num_features * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x)

class CycleGANGenerator(nn.Module):
    """
    CycleGAN Generator for medical image domain adaptation
    
    Useful for converting between different imaging modalities
    or enhancing images from different scanners/protocols.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_features: int = 64,
        num_residual_blocks: int = 9
    ):
        super().__init__()
        
        # Encoder
        encoder = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, num_features, kernel_size=7),
            nn.BatchNorm2d(num_features),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling
        for i in range(2):
            mult = 2 ** i
            encoder.extend([
                nn.Conv2d(
                    num_features * mult, 
                    num_features * mult * 2,
                    kernel_size=3, 
                    stride=2, 
                    padding=1
                ),
                nn.BatchNorm2d(num_features * mult * 2),
                nn.ReLU(inplace=True)
            ])
        
        # Residual blocks
        mult = 2 ** 2
        for i in range(num_residual_blocks):
            encoder.append(ResNetBlock(num_features * mult))
        
        # Decoder (upsampling)
        decoder = []
        for i in range(2):
            mult = 2 ** (2 - i)
            decoder.extend([
                nn.ConvTranspose2d(
                    num_features * mult,
                    num_features * mult // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1
                ),
                nn.BatchNorm2d(num_features * mult // 2),
                nn.ReLU(inplace=True)
            ])
        
        # Output layer
        decoder.extend([
            nn.ReflectionPad2d(3),
            nn.Conv2d(num_features, out_channels, kernel_size=7),
            nn.Tanh()
        ])
        
        self.model = nn.Sequential(*encoder, *decoder)
        
    def forward(self, x):
        return self.model(x)

class ResNetBlock(nn.Module):
    """ResNet block for CycleGAN"""
    
    def __init__(self, dim: int):
        super().__init__()
        
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.BatchNorm2d(dim)
        )
        
    def forward(self, x):
        return x + self.conv_block(x)

class MedicalGAN:
    """
    Wrapper class for medical image enhancement GANs
    
    Provides easy access to different GAN architectures
    and handles model creation with medical-specific parameters.
    """
    
    @staticmethod
    def create_esrgan(
        in_channels: int = 1,
        out_channels: int = 1,
        scale_factor: int = 2,
        num_blocks: int = 16
    ) -> Tuple[ESRGANGenerator, PatchGANDiscriminator]:
        """Create ESRGAN generator and discriminator"""
        
        generator = ESRGANGenerator(
            in_channels=in_channels,
            out_channels=out_channels,
            scale_factor=scale_factor,
            num_blocks=num_blocks
        )
        
        discriminator = PatchGANDiscriminator(
            in_channels=out_channels
        )
        
        return generator, discriminator
    
    @staticmethod
    def create_cyclegan(
        in_channels: int = 1,
        out_channels: int = 1,
        num_blocks: int = 9
    ) -> Tuple[CycleGANGenerator, CycleGANGenerator, PatchGANDiscriminator, PatchGANDiscriminator]:
        """Create CycleGAN generators and discriminators"""
        
        gen_A2B = CycleGANGenerator(
            in_channels=in_channels,
            out_channels=out_channels,
            num_residual_blocks=num_blocks
        )
        
        gen_B2A = CycleGANGenerator(
            in_channels=out_channels,
            out_channels=in_channels,
            num_residual_blocks=num_blocks
        )
        
        disc_A = PatchGANDiscriminator(in_channels=in_channels)
        disc_B = PatchGANDiscriminator(in_channels=out_channels)
        
        return gen_A2B, gen_B2A, disc_A, disc_B

def test_gan_models():
    """Test GAN models with medical imaging parameters"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing GAN Models for Medical Image Enhancement")
    print("=" * 60)
    
    # Test input (simulating 512x512 chest X-ray)
    test_input = torch.randn(1, 1, 256, 256).to(device)
    
    # Test ESRGAN
    print("\n1. ESRGAN (Super-Resolution):")
    gen, disc = MedicalGAN.create_esrgan(scale_factor=2)
    gen = gen.to(device)
    disc = disc.to(device)
    
    gen.eval()
    disc.eval()
    
    with torch.no_grad():
        enhanced = gen(test_input)
        disc_output = disc(enhanced)
    
    gen_params = sum(p.numel() for p in gen.parameters())
    disc_params = sum(p.numel() for p in disc.parameters())
    
    print(f"  Input shape: {test_input.shape}")
    print(f"  Enhanced shape: {enhanced.shape}")
    print(f"  Generator parameters: {gen_params:,}")
    print(f"  Discriminator parameters: {disc_params:,}")
    print(f"  Generator size: {gen_params * 4 / (1024**2):.1f} MB")
    
    # Test CycleGAN
    print("\n2. CycleGAN (Domain Adaptation):")
    gen_A2B, gen_B2A, disc_A, disc_B = MedicalGAN.create_cyclegan()
    gen_A2B = gen_A2B.to(device)
    
    gen_A2B.eval()
    
    with torch.no_grad():
        fake_B = gen_A2B(test_input)
    
    cyclegan_params = sum(p.numel() for p in gen_A2B.parameters())
    
    print(f"  Input shape: {test_input.shape}")
    print(f"  Converted shape: {fake_B.shape}")
    print(f"  Generator parameters: {cyclegan_params:,}")
    print(f"  Generator size: {cyclegan_params * 4 / (1024**2):.1f} MB")
    
    # Memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"\n{'='*60}")
    print("GAN Models Test Complete!")
    print("\nUse Cases:")
    print("  • ESRGAN: Super-resolution for low-resolution X-rays")
    print("  • CycleGAN: Domain adaptation between different scanners")
    print("  • Both: Can be combined for comprehensive enhancement")

if __name__ == "__main__":
    test_gan_models()