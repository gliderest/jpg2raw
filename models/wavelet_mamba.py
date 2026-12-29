import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wavelet_restormer import HaarDWT, WaveletDownsample, WaveletUpsample


class FiLMLayerNorm(nn.Module):
    def __init__(self, dim: int, cam_dim: int = None):
        super().__init__()
        self.norm = nn.GroupNorm(1, dim)
        self.cam_proj = nn.Linear(cam_dim, dim * 2) if cam_dim else None

    def forward(self, x: torch.Tensor, cam_embed: torch.Tensor = None) -> torch.Tensor:
        x = self.norm(x)
        if self.cam_proj is not None and cam_embed is not None:
            gamma, beta = self.cam_proj(cam_embed).chunk(2, dim=-1)
            x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return x


class SelectiveScan2D(nn.Module):
    """Pure-PyTorch 2D Selective Scan (4 hướng: L->R, R->L, T->B, B->T)."""
    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        hd = hidden_dim or dim
        self.proj_x = nn.Conv2d(dim, hd, kernel_size=1, bias=False)
        self.proj_gate = nn.Conv2d(dim, hd, kernel_size=1, bias=False)
        self.proj_decay = nn.Conv2d(dim, hd, kernel_size=1)
        self.dwconv = nn.Conv2d(hd, hd, kernel_size=3, padding=1, groups=hd, bias=False)
        self.out = nn.Conv2d(hd, dim, kernel_size=1, bias=False)

    def _scan_1d(self, u: torch.Tensor, decay: torch.Tensor, dim: int, reverse: bool = False) -> torch.Tensor:
        if reverse:
            u = torch.flip(u, dims=[dim])
            decay = torch.flip(decay, dims=[dim])

        # Exponential decay cumulative scan trên 1 trục không gian
        log_d = torch.log(decay.clamp(min=1e-4, max=1.0 - 1e-4))
        c = torch.cumsum(log_d, dim=dim).clamp(min=-20.0, max=0.0)
        c_shift = c - c.select(dim, 0).unsqueeze(dim)
        weights = torch.exp(c_shift)
        # Chunked/stable approximation bằng weighted cumsum
        y = torch.cumsum(u * torch.exp(-c_shift.clamp(min=-12.0)), dim=dim) * torch.exp(c_shift.clamp(min=-12.0))

        if reverse:
            y = torch.flip(y, dims=[dim])
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.silu(self.dwconv(self.proj_x(x)))
        gate = F.silu(self.proj_gate(x))
        decay = torch.sigmoid(self.proj_decay(x)) * 0.95 + 0.02

        y_lr = self._scan_1d(u, decay, dim=3, reverse=False)
        y_rl = self._scan_1d(u, decay, dim=3, reverse=True)
        y_tb = self._scan_1d(u, decay, dim=2, reverse=False)
        y_bt = self._scan_1d(u, decay, dim=2, reverse=True)

        y = 0.25 * (y_lr + y_rl + y_tb + y_bt)
        return self.out(y * gate)


class VSSBlock(nn.Module):
    def __init__(self, dim: int, cam_dim: int = None, expand: float = 1.5):
        super().__init__()
        self.norm1 = FiLMLayerNorm(dim, cam_dim)
        self.ss2d = SelectiveScan2D(dim, int(dim * expand))
        self.norm2 = FiLMLayerNorm(dim, cam_dim)
        hd = int(dim * 2)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hd, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hd, hd, kernel_size=3, padding=1, groups=hd, bias=False),
            nn.GELU(),
            nn.Conv2d(hd, dim, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor, cam_embed: torch.Tensor = None) -> torch.Tensor:
        x = x + self.ss2d(self.norm1(x, cam_embed))
        x = x + self.ffn(self.norm2(x, cam_embed))
        return x


class WaveletMambaInverseISP(nn.Module):
    """
    Haar DWT/IWT + 2D Selective Scan (Mamba-style) cho Inverse ISP.
    Input: JPG (B, 3, H, W)
    Output: Packed RAW RGGB (B, 4, H/2, W/2)
    """
    def __init__(self, dim=48, num_blocks=[2, 3, 4], cam_dim=None):
        super().__init__()
        self.patch_embed = nn.Sequential(
            HaarDWT(),
            nn.Conv2d(3 * 4, dim, kernel_size=3, padding=1, bias=False),
        )

        self.enc1 = nn.ModuleList([VSSBlock(dim, cam_dim) for _ in range(num_blocks[0])])
        self.down1_2 = WaveletDownsample(dim, dim * 2)

        self.enc2 = nn.ModuleList([VSSBlock(dim * 2, cam_dim) for _ in range(num_blocks[1])])
        self.down2_3 = WaveletDownsample(dim * 2, dim * 4)

        self.latent = nn.ModuleList([VSSBlock(dim * 4, cam_dim) for _ in range(num_blocks[2])])

        self.up3_2 = WaveletUpsample(dim * 4, dim * 2)
        self.reduce_2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.ModuleList([VSSBlock(dim * 2, cam_dim) for _ in range(num_blocks[1])])

        self.up2_1 = WaveletUpsample(dim * 2, dim)
        self.reduce_1 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.dec1 = nn.ModuleList([VSSBlock(dim, cam_dim) for _ in range(num_blocks[0])])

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

        return F.softplus(self.output(d1))
