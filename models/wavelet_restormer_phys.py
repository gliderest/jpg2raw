import torch
import torch.nn as nn
import torch.nn.functional as F

from models.restormer_base import TransformerBlock
from models.wavelet_restormer import HaarDWT, WaveletDownsample, WaveletUpsample


class PhysicsColorPrior(nn.Module):
    """
    v3.5: Dự đoán tham số ISP nghịch từ z_cam + thống kê phơi sáng của từng ảnh:
    - Camera prior (từ cam_embed): inverse gamma (quanh 2.2), CCM 3x3, log_gain (R, G, B)
    - Scene prior (từ x + cam_embed): delta_gamma và delta_exposure toàn cục theo từng cảnh
    """
    def __init__(self, cam_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(cam_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1 + 9 + 3),  # gamma_delta, ccm_delta(9), log_gain(3)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        # Thống kê ảnh đầu vào: mean(3) + std(3) + max(3) = 9
        self.scene_head = nn.Sequential(
            nn.Linear(cam_dim + 9, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # scene_gamma_delta, scene_log_exp
        )
        nn.init.zeros_(self.scene_head[-1].weight)
        nn.init.zeros_(self.scene_head[-1].bias)

        self.register_buffer("eye", torch.eye(3).view(1, 9))

    def forward(self, x: torch.Tensor, cam_embed: torch.Tensor):
        b = x.shape[0]
        p = self.head(cam_embed)

        # Thống kê độ sáng/tương phản của ảnh query (an toàn với nhiều độ phân giải)
        x_flat = x.flatten(2)
        x_mean = x_flat.mean(dim=-1)
        x_std = x_flat.std(dim=-1, unbiased=False)
        x_max = x_flat.amax(dim=-1)
        scene_feat = torch.cat([cam_embed, x_mean, x_std, x_max], dim=-1)
        sp = self.scene_head(scene_feat)

        gamma = (
            2.2
            + 0.8 * torch.tanh(p[:, 0:1])
            + 0.5 * torch.tanh(sp[:, 0:1])
        ).view(b, 1, 1, 1)

        ccm = (self.eye + 0.5 * torch.tanh(p[:, 1:10])).view(b, 3, 3)

        log_gain = (p[:, 10:13] + 0.7 * torch.tanh(sp[:, 1:2])).clamp(-2.0, 2.0)
        gain = torch.exp(log_gain).view(b, 3, 1, 1)

        x_lin = torch.pow(x.clamp(min=1e-6, max=1.0), gamma)
        x_ccm = torch.einsum("bij,bjhw->bihw", ccm, x_lin) * gain
        return x_ccm


class WaveletRestormerPhysInverseISP(nn.Module):
    """
    v3.5: Scene-Adaptive PhysicsColorPrior + HaarDWT/IWT + Restormer (MDTA).
    Input: JPG (B, 3, H, W)
    Output: Packed RAW RGGB (B, 4, H/2, W/2) (HDR, ReLU zero-floor, không chặn trần 1.0)
    """
    def __init__(self, dim=48, num_blocks=[2, 3, 4], heads=[1, 2, 4], cam_dim=128):
        super().__init__()
        self.phys_prior = PhysicsColorPrior(cam_dim=cam_dim)

        # Nhận cả JPG gốc (3ch) + x_ccm tuyến tính (3ch) = 6ch -> HaarDWT = 24ch
        self.patch_embed = nn.Sequential(
            HaarDWT(),
            nn.Conv2d(6 * 4, dim, kernel_size=3, padding=1, bias=False),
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

        # 8 kênh đầu ra: 4 kênh log_scale (nhân) + 4 kênh delta (cộng)
        self.output = nn.Conv2d(dim, 8, kernel_size=3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _run_stage(self, blocks, x, cam_embed):
        for blk in blocks:
            x = blk(x, cam_embed)
        return x

    def forward(self, x: torch.Tensor, cam_embed: torch.Tensor):
        x_ccm = self.phys_prior(x, cam_embed)

        # Tạo base RAW 4 kênh [R, G1, G2, B] từ x_ccm ở độ phân giải H/2 x W/2
        x_ccm_half = F.avg_pool2d(x_ccm, kernel_size=2, stride=2)
        raw_base = torch.cat([
            x_ccm_half[:, 0:1],
            x_ccm_half[:, 1:2],
            x_ccm_half[:, 1:2],
            x_ccm_half[:, 2:3],
        ], dim=1).clamp(min=0.0)

        f_in = torch.cat([x, x_ccm], dim=1)
        f1 = self.patch_embed(f_in)
        e1 = self._run_stage(self.enc1, f1, cam_embed)

        e2 = self._run_stage(self.enc2, self.down1_2(e1), cam_embed)
        lat = self._run_stage(self.latent, self.down2_3(e2), cam_embed)

        d2 = self.reduce_2(torch.cat([self.up3_2(lat), e2], dim=1))
        d2 = self._run_stage(self.dec2, d2, cam_embed)

        d1 = self.reduce_1(torch.cat([self.up2_1(d2), e1], dim=1))
        d1 = self._run_stage(self.dec1, d1, cam_embed)

        out_params = self.output(d1)
        log_scale = 1.5 * torch.tanh(out_params[:, :4])
        delta = out_params[:, 4:]

        # Nhân theo tỉ lệ exposure/tone trước, cộng residual sau, ReLU giữ đúng sàn 0
        raw_pred = raw_base * torch.exp(log_scale) + delta
        return F.relu(raw_pred)
