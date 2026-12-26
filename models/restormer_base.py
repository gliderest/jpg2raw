import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias

class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Attention (Channel-wise Attention)"""
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)

class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network"""
    def __init__(self, dim, ffn_expansion_factor=2.66):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, padding=1, groups=hidden_features * 2, bias=False)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, cam_dim=None):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim)
        
        # Cổng chờ cho FiLM/AdaIN modulation (Giai đoạn 2 - Hướng A)
        self.film = nn.Linear(cam_dim, dim * 2) if cam_dim is not None else None

    def forward(self, x, cam_embed=None):
        h = self.norm1(x)
        if self.film is not None and cam_embed is not None:
            gamma, beta = self.film(cam_embed).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
            h = h * (1 + gamma) + beta
        x = x + self.attn(h)
        x = x + self.ffn(self.norm2(x))
        return x

class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2)
        )
    def forward(self, x): return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
    def forward(self, x): return self.body(x)

class RestormerInverseISP(nn.Module):
    """
    Input: JPG (B, 3, H, W)
    Output: Packed RAW RGGB (B, 4, H/2, W/2)
    """
    def __init__(self, dim=48, num_blocks=[2, 3, 4], heads=[1, 2, 4], cam_dim=None):
        super().__init__()
        # Giảm độ phân giải không gian 2x ngay từ đầu để khớp với lưới RGGB (H/2, W/2)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, dim // 4, kernel_size=3, padding=1),
            nn.PixelUnshuffle(2) # (B, dim, H/2, W/2)
        )
        
        self.enc1 = nn.ModuleList([TransformerBlock(dim, heads[0], cam_dim) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        
        self.enc2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(dim * 2)
        
        self.latent = nn.ModuleList([TransformerBlock(dim * 4, heads[2], cam_dim) for _ in range(num_blocks[2])])
        
        self.up3_2 = Upsample(dim * 4)
        self.reduce_2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])
        
        self.up2_1 = Upsample(dim * 2)
        self.reduce_1 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.dec1 = nn.ModuleList([TransformerBlock(dim, heads[0], cam_dim) for _ in range(num_blocks[0])])
        
        self.output = nn.Conv2d(dim, 4, kernel_size=3, padding=1)

    def _run_stage(self, blocks, x, cam_embed):
        for blk in blocks:
            x = blk(x, cam_embed)
        return x

    def forward(self, x, cam_embed=None):
        f1 = self.patch_embed(x)
        e1 = self._run_stage(self.enc1, f1, cam_embed)
        
        e2 = self._run_stage(self.enc2, self.down1_2(e1), cam_embed)
        lat = self._run_stage(self.latent, self.down2_3(e2), cam_embed)
        
        d2 = self.reduce_2(torch.cat([self.up3_2(lat), e2], dim=1))
        d2 = self._run_stage(self.dec2, d2, cam_embed)
        
        d1 = self.reduce_1(torch.cat([self.up2_1(d2), e1], dim=1))
        d1 = self._run_stage(self.dec1, d1, cam_embed)
        
        return torch.sigmoid(self.output(d1))
