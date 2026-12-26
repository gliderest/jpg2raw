import torch
import torch.nn as nn
import torch.nn.functional as F
from models.restormer_base import TransformerBlock


class HaarDWT(nn.Module):
    """2D Haar Discrete Wavelet Transform: (B, C, H, W) -> (B, 4*C, H/2, W/2) gồm [LL, LH, HL, HH]."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (-x00 - x01 + x10 + x11) * 0.5
        hl = (-x00 + x01 - x10 + x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return torch.cat([ll, lh, hl, hh], dim=1)


class HaarIWT(nn.Module):
    """2D Haar Inverse Wavelet Transform: (B, 4*C, H/2, W/2) -> (B, C, H, W)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1] // 4
        ll, lh, hl, hh = x[:, :c], x[:, c:2*c], x[:, 2*c:3*c], x[:, 3*c:]

        x00 = (ll - lh - hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll + lh + hl + hh) * 0.5

        b, _, h, w = ll.shape
        out = x.new_zeros((b, c, h * 2, w * 2))
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11
        return out


class WaveletDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dwt = HaarDWT()
        self.proj = nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dwt(x))


class WaveletUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=False)
        self.iwt = HaarIWT()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.iwt(self.proj(x))


class WaveletRestormerInverseISP(nn.Module):
    """
    Restormer + Haar DWT/IWT cho Inverse ISP.
    Input: JPG (B, 3, H, W)
    Output: Packed RAW RGGB (B, 4, H/2, W/2)
    """
    def __init__(self, dim=48, num_blocks=[2, 3, 4], heads=[1, 2, 4], cam_dim=None):
        super().__init__()
        self.patch_embed = nn.Sequential(
            HaarDWT(),
            nn.Conv2d(3 * 4, dim, kernel_size=3, padding=1, bias=False),
        )

        self.enc1 = nn.ModuleList([TransformerBlock(dim, heads[0], cam_dim) for _ in range(num_blocks[0])])
        self.down1_2 = WaveletDownsample(dim, dim * 2)

        self.enc2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])
        self.down2_3 = WaveletDownsample(dim * 2, dim * 4)

        self.latent = nn.ModuleList([TransformerBlock(dim * 4, heads[2], cam_dim) for _ in range(num_blocks[2])])

        self.up3_2 = WaveletUpsample(dim * 4, dim * 2)
        self.reduce_2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])

        self.up2_1 = WaveletUpsample(dim * 2, dim)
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

        return F.softplus(self.output(d1))

