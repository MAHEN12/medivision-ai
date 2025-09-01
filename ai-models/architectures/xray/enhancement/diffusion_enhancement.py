"""
Diffusion Models for Medical Image Enhancement
File: ai-models/architectures/xray/enhancement/diffusion_enhancement.py

State-of-the-art diffusion models for medical image super-resolution
and denoising using DDPM and SR3 architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List
import numpy as np

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for time step encoding"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ResnetBlock(nn.Module):
    """ResNet block with time embedding for diffusion models"""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        time_emb_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
            
    def forward(self, x, time_emb):
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)

class AttentionBlock(nn.Module):
    """Self-attention block for diffusion models"""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        
    def forward(self, x):
        b, c, h, w = x.shape
        
        # Normalize
        x_norm = self.norm(x)
        
        # Get Q, K, V
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for attention
        q = q.view(b, self.num_heads, c // self.num_heads, h * w).transpose(-2, -1)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w).transpose(-2, -1)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w).transpose(-2, -1)
        
        # Attention
        scale = (c // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v)
        
        # Reshape back
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        out = self.proj_out(out)
        
        return x + out

class Downsample(nn.Module):
    """Downsampling layer"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)

class Upsample(nn.Module):
    """Upsampling layer"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)

class UNetDiffusion(nn.Module):
    """
    UNet architecture for diffusion models
    
    Features:
    - Time embedding for diffusion time steps
    - Self-attention at multiple resolutions
    - Skip connections for detail preservation
    - Group normalization for better training stability
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        dropout: float = 0.1,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 8,
        time_embed_dim: Optional[int] = None
    ):
        super().__init__()
        
        if time_embed_dim is None:
            time_embed_dim = model_channels * 4
            
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(model_channels),
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Input projection
        self.input_proj = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        
        # Encoder
        self.down_blocks = nn.ModuleList([])
        self.down_samples = nn.ModuleList([])
        
        ch = model_channels
        input_block_chans = [ch]
        
        for level, mult in enumerate(channel_mult):
            for block_idx in range(num_res_blocks):
                layers = [
                    ResnetBlock(ch, mult * model_channels, time_embed_dim, dropout)
                ]
                ch = mult * model_channels
                
                # Add attention if resolution is in attention_resolutions
                if ch // model_channels in attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))
                
                self.down_blocks.append(nn.ModuleList(layers))
                input_block_chans.append(ch)
            
            # Downsample (except for the last level)
            if level != len(channel_mult) - 1:
                self.down_samples.append(Downsample(ch))
                input_block_chans.append(ch)
        
        # Middle block
        self.middle_block = nn.ModuleList([
            ResnetBlock(ch, ch, time_embed_dim, dropout),
            AttentionBlock(ch, num_heads),
            ResnetBlock(ch, ch, time_embed_dim, dropout)
        ])
        
        # Decoder
        self.up_blocks = nn.ModuleList([])
        self.up_samples = nn.ModuleList([])
        
        for level, mult in reversed(list(enumerate(channel_mult))):
            for block_idx in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResnetBlock(ch + ich, mult * model_channels, time_embed_dim, dropout)
                ]
                ch = mult * model_channels
                
                # Add attention if resolution is in attention_resolutions
                if ch // model_channels in attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))
                
                self.up_blocks.append(nn.ModuleList(layers))
            
            # Upsample (except for the first level)
            if level != 0:
                self.up_samples.append(Upsample(ch))
        
        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)
        )
        
    def forward(self, x, timesteps):
        # Time embedding
        t_emb = self.time_embed(timesteps)
        
        # Input projection
        h = self.input_proj(x)
        
        # Store skip connections
        hs = [h]
        
        # Encoder
        for i, down_block in enumerate(self.down_blocks):
            for layer in down_block:
                if isinstance(layer, ResnetBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
            hs.append(h)
            
            # Downsample
            if i < len(self.down_samples) and i % self.num_res_blocks == self.num_res_blocks - 1:
                down_idx = i // self.num_res_blocks
                if down_idx < len(self.down_samples):
                    h = self.down_samples[down_idx](h)
                    hs.append(h)
        
        # Middle block
        for layer in self.middle_block:
            if isinstance(layer, ResnetBlock):
                h = layer(h, t_emb)
            else:
                h = layer(h)
        
        # Decoder
        for i, up_block in enumerate(self.up_blocks):
            h = torch.cat([h, hs.pop()], dim=1)
            
            for layer in up_block:
                if isinstance(layer, ResnetBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
            
            # Upsample
            up_idx = i // (self.num_res_blocks + 1)
            if i % (self.num_res_blocks + 1) == self.num_res_blocks and up_idx < len(self.up_samples):
                h = self.up_samples[up_idx](h)
        
        return self.out(h)

class NoiseScheduler:
    """
    Noise scheduler for diffusion models
    
    Implements linear and cosine noise schedules for training and sampling.
    """
    
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear"
    ):
        self.num_train_timesteps = num_train_timesteps
        
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008):
        """Cosine beta schedule as proposed in improved DDPM"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def add_noise(self, original_samples, noise, timesteps):
        """Add noise to original samples according to noise schedule"""
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        noisy_samples = (
            sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        )
        return noisy_samples

class SR3Model(nn.Module):
    """
    SR3 (Super-Resolution via Repeated Refinement) Model
    
    A conditional diffusion model for medical image super-resolution
    that can enhance low-resolution medical images to high resolution.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        model_channels: int = 128,
        condition_channels: int = 1,  # Low-resolution conditioning
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        dropout: float = 0.1,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 8
    ):
        super().__init__()
        
        # Conditioning network (for low-resolution input)
        self.condition_proj = nn.Conv2d(condition_channels, model_channels, kernel_size=3, padding=1)
        
        # Main diffusion UNet (modified to accept conditioning)
        self.unet = UNetDiffusion(
            in_channels=in_channels + model_channels,  # Include conditioning channels
            out_channels=out_channels,
            model_channels=model_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            dropout=dropout,
            channel_mult=channel_mult,
            num_heads=num_heads
        )
        
        self.noise_scheduler = NoiseScheduler()
        
    def forward(self, x, timesteps, low_res_condition=None):
        """
        Forward pass for SR3 model
        
        Args:
            x: High-resolution noisy image
            timesteps: Diffusion timesteps
            low_res_condition: Low-resolution conditioning image
        """
        if low_res_condition is not None:
            # Upsample conditioning to match target resolution
            if low_res_condition.shape[-2:] != x.shape[-2:]:
                low_res_condition = F.interpolate(
                    low_res_condition, 
                    size=x.shape[-2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # Project conditioning
            condition_features = self.condition_proj(low_res_condition)
            
            # Concatenate with noisy input
            x_with_condition = torch.cat([x, condition_features], dim=1)
        else:
            x_with_condition = x
        
        return self.unet(x_with_condition, timesteps)
    
    def generate_sample(
        self,
        low_res_image,
        num_inference_steps: int = 50,
        device: str = "cuda"
    ):
        """
        Generate high-resolution sample from low-resolution input
        
        Args:
            low_res_image: Low-resolution input image
            num_inference_steps: Number of denoising steps
            device: Device to run inference on
        """
        self.eval()
        
        # Get target shape (typically 4x upsampling)
        batch_size = low_res_image.shape[0]
        target_height = low_res_image.shape[2] * 4
        target_width = low_res_image.shape[3] * 4
        
        # Start from pure noise
        sample = torch.randn(
            (batch_size, 1, target_height, target_width),
            device=device
        )
        
        # Set timesteps
        timesteps = torch.linspace(
            self.noise_scheduler.num_train_timesteps - 1,
            0,
            num_inference_steps,
            device=device
        ).long()
        
        with torch.no_grad():
            for t in timesteps:
                # Predict noise
                timestep_batch = t.expand(batch_size)
                predicted_noise = self(
                    sample, 
                    timestep_batch, 
                    low_res_condition=low_res_image
                )
                
                # Denoise step (simplified DDPM sampling)
                alpha = self.noise_scheduler.alphas[t]
                alpha_cumprod = self.noise_scheduler.alphas_cumprod[t]
                beta = self.noise_scheduler.betas[t]
                
                # Compute x_{t-1}
                sample = (sample - beta * predicted_noise / torch.sqrt(1 - alpha_cumprod)) / torch.sqrt(alpha)
                
                # Add noise (except for the last step)
                if t > 0:
                    noise = torch.randn_like(sample)
                    sample = sample + torch.sqrt(beta) * noise
        
        return torch.clamp(sample, -1, 1)

def create_medical_diffusion_models():
    """Create different diffusion model variants for medical imaging"""
    
    variants = {
        'sr3_2x': SR3Model(
            in_channels=1,
            out_channels=1,
            model_channels=128,
            channel_mult=(1, 2, 4),
            attention_resolutions=[8]
        ),
        
        'sr3_4x': SR3Model(
            in_channels=1,
            out_channels=1,
            model_channels=128,
            channel_mult=(1, 2, 4, 8),
            attention_resolutions=[16, 8]
        ),
        
        'ddpm_denoising': UNetDiffusion(
            in_channels=1,
            out_channels=1,
            model_channels=96,
            channel_mult=(1, 2, 3, 4),
            attention_resolutions=[8]
        ),
        
        'ddpm_enhancement': UNetDiffusion(
            in_channels=1,
            out_channels=1,
            model_channels=128,
            channel_mult=(1, 2, 4, 8),
            attention_resolutions=[16, 8],
            num_res_blocks=3
        )
    }
    
    return variants

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing Diffusion Models for Medical Image Enhancement")
    print("=" * 70)
    
    # Test inputs
    low_res_input = torch.randn(1, 1, 128, 128).to(device)  # Low-resolution input
    high_res_input = torch.randn(1, 1, 512, 512).to(device)  # High-resolution input
    timesteps = torch.randint(0, 1000, (1,)).to(device)
    
    variants = create_medical_diffusion_models()
    
    for name, model in variants.items():
        model = model.to(device)
        model.eval()
        
        print(f"\n{name.upper()}:")
        
        try:
            with torch.no_grad():
                if isinstance(model, SR3Model):
                    # Test SR3 model (super-resolution)
                    output = model(high_res_input, timesteps, low_res_condition=low_res_input)
                    print(f"  Input (LR): {low_res_input.shape}")
                    print(f"  Input (HR): {high_res_input.shape}")
                    print(f"  Output: {output.shape}")
                    
                    # Test generation
                    print("  Testing generation...")
                    generated = model.generate_sample(
                        low_res_input, 
                        num_inference_steps=10,  # Reduced for testing
                        device=device
                    )
                    print(f"  Generated: {generated.shape}")
                    
                else:
                    # Test DDPM model (denoising/enhancement)
                    output = model(high_res_input, timesteps)
                    print(f"  Input: {high_res_input.shape}")
                    print(f"  Output: {output.shape}")
                
                total_params = sum(p.numel() for p in model.parameters())
                print(f"  Parameters: {total_params:,}")
                print(f"  Model size: {total_params * 4 / (1024**2):.1f} MB")
                
        except Exception as e:
            print(f"  Error: {e}")
        
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print(f"\n{'='*70}")
    print("Diffusion Models Test Complete!")
    print("\nUse Cases:")
    print("  • SR3: Super-resolution (low-res → high-res)")
    print("  • DDPM Denoising: Remove noise from medical images")
    print("  • DDPM Enhancement: General image quality improvement")
    print("  • All models: State-of-the-art quality with iterative refinement")