import torch
import torch.nn as nn
import torch.nn.functional as F
from models.restormer_base import TransformerBlock


class ConvDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.op = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class ConvUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class RestormerOnlyInverseISP(nn.Module):
    """
    Baseline Transformer-only (không dùng Haar DWT/IWT).
    Input: JPG (B, 3, H, W)
    Output: Packed RAW RGGB (B, 4, H/2, W/2)
    """
    def __init__(self, dim=48, num_blocks=[2, 3, 4], heads=[1, 2, 4], cam_dim=None):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=3, stride=2, padding=1, bias=False)

        self.enc1 = nn.ModuleList([TransformerBlock(dim, heads[0], cam_dim) for _ in range(num_blocks[0])])
        self.down1_2 = ConvDownsample(dim, dim * 2)

        self.enc2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])
        self.down2_3 = ConvDownsample(dim * 2, dim * 4)

        self.latent = nn.ModuleList([TransformerBlock(dim * 4, heads[2], cam_dim) for _ in range(num_blocks[2])])

        self.up3_2 = ConvUpsample(dim * 4, dim * 2)
        self.reduce_2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.ModuleList([TransformerBlock(dim * 2, heads[1], cam_dim) for _ in range(num_blocks[1])])

        self.up2_1 = ConvUpsample(dim * 2, dim)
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
