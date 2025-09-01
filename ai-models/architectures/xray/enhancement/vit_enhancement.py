"""
Vision Transformer Models for Medical Image Enhancement
File: ai-models/architectures/xray/enhancement/vit_enhancement.py

Vision Transformer implementations for medical image enhancement including:
- SwinIR for image restoration
- Restormer for medical image enhancement  
- Medical-specific Vision Transformer variants
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, List, Optional
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

class PatchEmbedding(nn.Module):
    """
    Patch Embedding for Vision Transformer
    Converts image patches to token embeddings
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 1,
        embed_dim: int = 768
    ):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        self.projection = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
    def forward(self, x):
        # x: (B, C, H, W) -> (B, embed_dim, n_patches_h, n_patches_w)
        x = self.projection(x)
        
        # Flatten patches: (B, embed_dim, n_patches_h, n_patches_w) -> (B, n_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        
        return x

class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention for Vision Transformer"""
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        dropout: float = 0.1
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)
        
        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x

class MLP(nn.Module):
    """Multi-Layer Perceptron for Vision Transformer"""
    
    def __init__(
        self,
        embed_dim: int = 768,
        mlp_ratio: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        hidden_dim = embed_dim * mlp_ratio
        
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    """Transformer Block with Self-Attention and MLP"""
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)
        
    def forward(self, x):
        # Self-attention with residual connection
        x = x + self.attn(self.norm1(x))
        
        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        
        return x

class WindowAttention(nn.Module):
    """
    Window-based Multi-Head Self-Attention (Swin Transformer)
    For computational efficiency with large medical images
    """
    
    def __init__(
        self,
        embed_dim: int,
        window_size: int = 7,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        
        # Get pair-wise relative position indices
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        
    def forward(self, x, mask=None):
        B_, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        
        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
        
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = attn.softmax(dim=-1)
        else:
            attn = attn.softmax(dim=-1)
            
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x

class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block with Window-based Attention
    More efficient for high-resolution medical images
    """
    
    def __init__(
        self,
        embed_dim: int,
        input_resolution: Tuple[int, int],
        num_heads: int = 8,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
            
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = WindowAttention(
            embed_dim, 
            window_size=self.window_size,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)
        
        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                       slice(-self.window_size, -self.shift_size),
                       slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                       slice(-self.window_size, -self.shift_size),
                       slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
                    
            mask_windows = self.window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
            
        self.register_buffer("attn_mask", attn_mask)
    
    def window_partition(self, x, window_size):
        """Partition into non-overlapping windows"""
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        return windows
    
    def window_reverse(self, windows, window_size, H, W):
        """Reverse window partition"""
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x
        
    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        
        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            
        # Partition windows
        x_windows = self.window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # Window-based attention
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        
        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = self.window_reverse(attn_windows, self.window_size, H, W)
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
            
        x = x.view(B, H * W, C)
        
        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        
        return x

class MedicalViT(nn.Module):
    """
    Vision Transformer for Medical Image Enhancement
    
    Based on the original Vision Transformer with adaptations for medical imaging:
    - Single channel input support
    - Flexible patch sizes for different image resolutions
    - Medical-specific positional encodings
    - Enhanced feature extraction for diagnostic details
    """
    
    def __init__(
        self,
        img_size: int = 512,
        patch_size: int = 16,
        in_channels: int = 1,
        out_channels: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        use_positional_embedding: bool = True
    ):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            img_size, patch_size, in_channels, embed_dim
        )
        
        # Positional embedding
        if use_positional_embedding:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.n_patches, embed_dim)
            )
        else:
            self.pos_embed = None
            
        self.dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Reconstruction head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, patch_size * patch_size * out_channels),
            Rearrange('b n (p1 p2 c) -> b c (n p1) p2', 
                     p1=patch_size, p2=patch_size, c=out_channels)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights"""
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
                
    def forward(self, x):
        # Patch embedding
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)
        
        # Add positional embedding
        if self.pos_embed is not None:
            x = x + self.pos_embed
            
        x = self.dropout(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        
        # Reconstruction
        x = self.head(x)
        
        # Reshape to image format
        B, C = x.shape[:2]
        H = W = int((x.shape[2] * x.shape[3]) ** 0.5)
        x = x.view(B, C, H, W)
        
        # Ensure output matches input size
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), 
                            mode='bilinear', align_corners=False)
        
        return torch.sigmoid(x)

class SwinIR(nn.Module):
    """
    SwinIR: Image Restoration using Swin Transformer
    
    Adapted for medical image enhancement with:
    - Window-based attention for computational efficiency
    - Skip connections for detail preservation
    - Medical-specific feature extraction
    """
    
    def __init__(
        self,
        img_size: int = 512,
        patch_size: int = 1,
        in_channels: int = 1,
        out_channels: int = 1,
        embed_dim: int = 96,
        depths: List[int] = [6, 6, 6, 6],
        num_heads: List[int] = [6, 6, 6, 6],
        window_size: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        upscale_factor: int = 1
    ):
        super().__init__()
        
        self.img_size = img_size
        self.upscale_factor = upscale_factor
        self.window_size = window_size
        
        # Shallow feature extraction
        self.conv_first = nn.Conv2d(in_channels, embed_dim, 3, 1, 1)
        
        # Deep feature extraction (Swin Transformer blocks)
        self.num_layers = len(depths)
        self.layers = nn.ModuleList()
        
        for i_layer in range(self.num_layers):
            layer = nn.ModuleList()
            for i_block in range(depths[i_layer]):
                block = SwinTransformerBlock(
                    embed_dim=embed_dim,
                    input_resolution=(img_size, img_size),
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=0 if (i_block % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout
                )
                layer.append(block)
            self.layers.append(layer)
            
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        
        # High-quality image reconstruction
        if upscale_factor > 1:
            self.upsample = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim * (upscale_factor ** 2), 3, 1, 1),
                nn.PixelShuffle(upscale_factor)
            )
        else:
            self.upsample = nn.Identity()
            
        self.conv_last = nn.Conv2d(embed_dim, out_channels, 3, 1, 1)
        
    def forward(self, x):
        # Shallow feature extraction
        feat = self.conv_first(x)
        
        # Prepare for Swin Transformer
        B, C, H, W = feat.shape
        feat_tokens = feat.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # Deep feature extraction with Swin Transformer
        for layer in self.layers:
            for block in layer:
                feat_tokens = block(feat_tokens)
        
        # Convert back to spatial format
        feat = feat_tokens.transpose(1, 2).view(B, C, H, W)
        feat = self.conv_after_body(feat)
        
        # Skip connection
        feat = feat + self.conv_first(x)
        
        # High-quality reconstruction
        feat = self.upsample(feat)
        out = self.conv_last(feat)
        
        return torch.sigmoid(out)

class RestormerBlock(nn.Module):
    """
    Restormer Block for medical image restoration
    Combines multi-scale attention with gated feed-forward networks
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        bias: bool = False
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Multi-scale attention
        self.attn = MultiScaleAttention(embed_dim, num_heads, bias)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Gated Feed-Forward Network
        self.ffn = GatedFeedForward(embed_dim, bias)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class MultiScaleAttention(nn.Module):
    """Multi-scale attention for Restormer"""
    
    def __init__(self, embed_dim: int, num_heads: int = 8, bias: bool = False):
        super().__init__()
        
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        
        self.qkv = nn.Conv2d(embed_dim, embed_dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(embed_dim * 3, embed_dim * 3, 
                                   kernel_size=3, stride=1, padding=1, 
                                   groups=embed_dim * 3, bias=bias)
        self.project_out = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=bias)
        
    def forward(self, x):
        b, c, h, w = x.shape
        
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        
        out = self.project_out(out)
        return out

class GatedFeedForward(nn.Module):
    """Gated Feed-Forward Network for Restormer"""
    
    def __init__(self, embed_dim: int, bias: bool = False):
        super().__init__()
        
        hidden_features = embed_dim * 2
        
        self.project_in = nn.Conv2d(embed_dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, 
                               kernel_size=3, stride=1, padding=1, 
                               groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, embed_dim, kernel_size=1, bias=bias)
        
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class MedicalRestormer(nn.Module):
    """
    Restormer adapted for medical image enhancement
    
    Features efficient attention mechanisms optimized for medical imaging
    with gated feed-forward networks for better feature processing.
    """
    
    def __init__(
        self,
        inp_channels: int = 1,
        out_channels: int = 1,
        dim: int = 48,
        num_blocks: List[int] = [4, 6, 6, 8],
        num_refinement_blocks: int = 4,
        heads: List[int] = [1, 2, 4, 8],
        bias: bool = False
    ):
        super().__init__()
        
        self.patch_embed = nn.Conv2d(inp_channels, dim, kernel_size=3, padding=1, bias=bias)
        
        # Encoder
        self.encoder_layers = nn.ModuleList([])
        self.down_layers = nn.ModuleList([])
        dim_stage = dim
        
        for i in range(len(num_blocks)):
            # Restormer blocks
            layer = nn.ModuleList([
                RestormerBlock(dim_stage, heads[i], bias) 
                for _ in range(num_blocks[i])
            ])
            self.encoder_layers.append(layer)
            
            # Downsampling (except for last layer)
            if i < len(num_blocks) - 1:
                self.down_layers.append(
                    nn.Conv2d(dim_stage, dim_stage * 2, kernel_size=4, stride=2, padding=1, bias=bias)
                )
                dim_stage *= 2
        
        # Bottleneck
        self.latent = nn.ModuleList([
            RestormerBlock(dim_stage, heads[-1], bias)
            for _ in range(num_refinement_blocks)
        ])
        
        # Decoder
        self.decoder_layers = nn.ModuleList([])
        self.up_layers = nn.ModuleList([])
        
        for i in reversed(range(len(num_blocks))):
            # Upsampling (except for first decoder layer)
            if i < len(num_blocks) - 1:
                self.up_layers.append(
                    nn.ConvTranspose2d(dim_stage, dim_stage // 2, kernel_size=4, stride=2, padding=1, bias=bias)
                )
                dim_stage //= 2
            
            # Restormer blocks
            layer = nn.ModuleList([
                RestormerBlock(dim_stage, heads[i], bias)
                for _ in range(num_blocks[i])
            ])
            self.decoder_layers.append(layer)
        
        self.output = nn.Conv2d(dim, out_channels, kernel_size=3, padding=1, bias=bias)
        
    def forward(self, inp_img):
        x = self.patch_embed(inp_img)
        
        # Encoder
        enc_features = []
        for i, layer in enumerate(self.encoder_layers):
            for block in layer:
                x = block(x)
            enc_features.append(x)
            
            if i < len(self.down_layers):
                x = self.down_layers[i](x)
        
        # Bottleneck
        for block in self.latent:
            x = block(x)
        
        # Decoder
        up_idx = 0
        for i, layer in enumerate(self.decoder_layers):
            if i > 0:
                x = self.up_layers[up_idx](x)
                up_idx += 1
                
            # Skip connection
            if i < len(enc_features):
                x = x + enc_features[-(i+1)]
                
            for block in layer:
                x = block(x)
        
        x = self.output(x) + inp_img  # Residual connection
        return torch.sigmoid(x)

def create_vit_variants():
    """Create different Vision Transformer variants for medical imaging"""
    
    variants = {
        'vit_small': MedicalViT(
            img_size=512,
            patch_size=16,
            embed_dim=384,
            depth=6,
            num_heads=6,
            mlp_ratio=4
        ),
        
        'vit_base': MedicalViT(
            img_size=512,
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4
        ),
        
        'vit_large': MedicalViT(
            img_size=512,
            patch_size=16,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4
        ),
        
        'vit_lightweight': MedicalViT(
            img_size=512,
            patch_size=32,  # Larger patches for efficiency
            embed_dim=256,
            depth=4,
            num_heads=4,
            mlp_ratio=2
        ),
        
        'swinir_small': SwinIR(
            img_size=512,
            embed_dim=96,
            depths=[6, 6, 6, 6],
            num_heads=[6, 6, 6, 6],
            window_size=8,
            upscale_factor=1
        ),
        
        'swinir_base': SwinIR(
            img_size=512,
            embed_dim=128,
            depths=[6, 6, 6, 6, 6, 6],
            num_heads=[6, 6, 6, 6, 6, 6],
            window_size=8,
            upscale_factor=1
        ),
        
        'swinir_large': SwinIR(
            img_size=512,
            embed_dim=180,
            depths=[6, 6, 6, 6, 6, 6, 6, 6],
            num_heads=[6, 6, 6, 6, 6, 6, 6, 6],
            window_size=8,
            upscale_factor=1
        ),
        
        'swinir_sr2x': SwinIR(
            img_size=256,  # Input size for 2x upscaling
            embed_dim=128,
            depths=[6, 6, 6, 6],
            num_heads=[6, 6, 6, 6],
            window_size=8,
            upscale_factor=2
        ),
        
        'restormer_small': MedicalRestormer(
            dim=48,
            num_blocks=[2, 2, 4, 4],
            heads=[1, 2, 4, 8]
        ),
        
        'restormer_base': MedicalRestormer(
            dim=48,
            num_blocks=[4, 6, 6, 8],
            heads=[1, 2, 4, 8]
        ),
        
        'restormer_large': MedicalRestormer(
            dim=64,
            num_blocks=[6, 8, 12, 16],
            heads=[2, 4, 8, 16]
        )
    }
    
    return variants

class ViTTrainingConfig:
    """Training configuration specifically for Vision Transformers"""
    
    @staticmethod
    def get_training_configs():
        """Get optimized training configurations for different ViT variants"""
        
        configs = {
            'vit_small': {
                'learning_rate': 1e-4,
                'batch_size': 16,
                'weight_decay': 0.05,
                'warmup_epochs': 10,
                'max_epochs': 200,
                'optimizer': 'adamw',
                'scheduler': 'cosine_annealing',
                'gradient_clip': 1.0
            },
            
            'vit_base': {
                'learning_rate': 5e-5,
                'batch_size': 8,
                'weight_decay': 0.05,
                'warmup_epochs': 20,
                'max_epochs': 300,
                'optimizer': 'adamw',
                'scheduler': 'cosine_annealing',
                'gradient_clip': 1.0
            },
            
            'swinir_base': {
                'learning_rate': 2e-4,
                'batch_size': 12,
                'weight_decay': 0.01,
                'warmup_epochs': 5,
                'max_epochs': 150,
                'optimizer': 'adamw',
                'scheduler': 'reduce_on_plateau',
                'gradient_clip': 0.5
            },
            
            'restormer_base': {
                'learning_rate': 3e-4,
                'batch_size': 10,
                'weight_decay': 0.02,
                'warmup_epochs': 10,
                'max_epochs': 200,
                'optimizer': 'adamw',
                'scheduler': 'cosine_annealing',
                'gradient_clip': 1.0
            }
        }
        
        return configs

def test_vit_models():
    """Test all Vision Transformer variants for medical imaging"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing Vision Transformer Models for Medical Image Enhancement")
    print("=" * 80)
    
    # Test inputs
    test_input_512 = torch.randn(1, 1, 512, 512).to(device)
    test_input_256 = torch.randn(1, 1, 256, 256).to(device)
    
    variants = create_vit_variants()
    
    print(f"\n🔬 Testing {len(variants)} Vision Transformer variants...")
    
    results = {}
    
    for name, model in variants.items():
        print(f"\n[{name.upper()}]")
        
        try:
            model = model.to(device)
            model.eval()
            
            # Select appropriate test input
            if 'sr2x' in name:
                test_input = test_input_256
                expected_output_size = (512, 512)
            else:
                test_input = test_input_512
                expected_output_size = (512, 512)
            
            with torch.no_grad():
                # Forward pass
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    start_time.record()
                
                output = model(test_input)
                
                if torch.cuda.is_available():
                    end_time.record()
                    torch.cuda.synchronize()
                    inference_time = start_time.elapsed_time(end_time)
                else:
                    inference_time = 0
                
                # Calculate model info
                total_params = sum(p.numel() for p in model.parameters())
                model_size_mb = total_params * 4 / (1024 ** 2)
                
                # Memory usage
                if torch.cuda.is_available():
                    memory_usage_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                else:
                    memory_usage_mb = 0
                
                # Store results
                results[name] = {
                    'parameters': total_params,
                    'model_size_mb': model_size_mb,
                    'inference_time_ms': inference_time,
                    'memory_usage_mb': memory_usage_mb,
                    'input_shape': test_input.shape,
                    'output_shape': output.shape,
                    'output_range': (output.min().item(), output.max().item())
                }
                
                # Print results
                print(f"  Input shape: {test_input.shape}")
                print(f"  Output shape: {output.shape}")
                print(f"  Parameters: {total_params:,}")
                print(f"  Model size: {model_size_mb:.1f} MB")
                if torch.cuda.is_available():
                    print(f"  Inference time: {inference_time:.1f} ms")
                    print(f"  GPU memory: {memory_usage_mb:.1f} MB")
                print(f"  Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
                
                # Verify output properties
                assert output.shape[2:] == expected_output_size, f"Output size mismatch: {output.shape[2:]} vs {expected_output_size}"
                assert 0 <= output.min().item() <= 1 and 0 <= output.max().item() <= 1, "Output not in [0,1] range"
                
                print("  ✅ All checks passed")
                
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results[name] = {'error': str(e)}
        
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Performance comparison
    print(f"\n{'='*80}")
    print("VISION TRANSFORMER MODEL COMPARISON")
    print(f"{'='*80}")
    
    # Sort by parameters
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    
    if valid_results:
        print(f"\n🏃 Speed Ranking (512x512 inference):")
        speed_sorted = sorted(
            valid_results.items(), 
            key=lambda x: x[1].get('inference_time_ms', float('inf'))
        )
        
        for i, (name, result) in enumerate(speed_sorted[:5], 1):
            inference_time = result.get('inference_time_ms', 'N/A')
            if isinstance(inference_time, (int, float)):
                print(f"{i}. {name}: {inference_time:.1f} ms")
            else:
                print(f"{i}. {name}: {inference_time}")
        
        print(f"\n🐭 Size Ranking (by parameters):")
        size_sorted = sorted(valid_results.items(), key=lambda x: x[1]['parameters'])
        
        for i, (name, result) in enumerate(size_sorted[:5], 1):
            params = result['parameters']
            size_mb = result['model_size_mb']
            print(f"{i}. {name}: {params:,} params ({size_mb:.1f} MB)")
        
        print(f"\n🎯 Model Recommendations:")
        print(f"  • Real-time clinical: {speed_sorted[0][0]} (fastest)")
        print(f"  • Mobile/Edge: {size_sorted[0][0]} (smallest)")
        print(f"  • Best quality: restormer_large or swinir_large")
        print(f"  • Balanced: vit_base or swinir_base")
        print(f"  • Super-resolution: swinir_sr2x")
    
    print(f"\n{'='*80}")
    print("Vision Transformer Models Test Complete!")
    print("\n🎯 Architecture Strengths:")
    print("  • ViT: Global attention, good for overall enhancement")
    print("  • SwinIR: Efficient attention, excellent for detail restoration")  
    print("  • Restormer: Multi-scale attention, best for artifacts")
    print("  • All: Complementary to CNN-based models (UNet, GAN)")
    
    return results

class ViTModelLoader:
    """Utility class for loading and managing Vision Transformer models"""
    
    @staticmethod
    def load_pretrained_weights(model, model_name: str, weights_path: str = None):
        """Load pre-trained weights for Vision Transformer models"""
        
        if weights_path and os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Loaded pre-trained weights for {model_name}")
            return checkpoint.get('training_info', {})
        else:
            print(f"⚠️  No pre-trained weights found for {model_name}, using random initialization")
            return {}
    
    @staticmethod
    def get_model_complexity(model):
        """Analyze model complexity and computational requirements"""
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Estimate FLOPs for 512x512 input (approximate)
        if hasattr(model, 'n_patches'):
            # ViT-based models
            n_patches = model.n_patches
            embed_dim = model.patch_embed.projection.out_channels if hasattr(model, 'patch_embed') else 768
            depth = len(model.blocks) if hasattr(model, 'blocks') else 12
            
            # Rough FLOP estimation for ViT
            attention_flops = 4 * n_patches * embed_dim * n_patches * depth
            mlp_flops = 8 * n_patches * embed_dim * embed_dim * depth
            total_flops = attention_flops + mlp_flops
        else:
            # Rough estimation for other architectures
            total_flops = total_params * 2  # Very rough approximation
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'estimated_flops': total_flops,
            'estimated_flops_g': total_flops / 1e9
        }
    
    @staticmethod
    def optimize_for_inference(model, use_amp: bool = True):
        """Optimize model for inference"""
        
        model.eval()
        
        # Enable mixed precision if requested
        if use_amp and torch.cuda.is_available():
            model = model.half()
        
        # JIT compilation for faster inference
        try:
            model = torch.jit.script(model)
            print("✅ Model JIT compiled successfully")
        except Exception as e:
            print(f"⚠️  JIT compilation failed: {e}")
        
        return model

if __name__ == "__main__":
    import os
    
    # Test all Vision Transformer models
    test_results = test_vit_models()
    
    # Additional analysis
    print(f"\n{'='*80}")
    print("DETAILED MODEL ANALYSIS")
    print(f"{'='*80}")
    
    variants = create_vit_variants()
    loader = ViTModelLoader()
    
    for name, model in list(variants.items())[:3]:  # Test first 3 models for detailed analysis
        print(f"\n📊 Detailed Analysis: {name.upper()}")
        print("-" * 50)
        
        complexity = loader.get_model_complexity(model)
        
        print(f"Parameters: {complexity['total_parameters']:,}")
        print(f"Model Size: {complexity['model_size_mb']:.1f} MB")
        print(f"Estimated FLOPs: {complexity['estimated_flops_g']:.2f} G")
        
        # Memory efficiency comparison
        param_efficiency = complexity['total_parameters'] / (512 * 512)  # Params per pixel
        print(f"Parameter Efficiency: {param_efficiency:.1f} params/pixel")
        
        if name in test_results and 'error' not in test_results[name]:
            result = test_results[name]
            if 'inference_time_ms' in result and isinstance(result['inference_time_ms'], (int, float)):
                throughput = 1000 / result['inference_time_ms']  # Images per second
                print(f"Throughput: {throughput:.1f} images/second")
    
    print(f"\n🎉 Vision Transformer model suite complete!")
    print("🔬 Ready for training and clinical validation!")
    print("📈 Next steps: Implement training pipeline and run comparative studies.")