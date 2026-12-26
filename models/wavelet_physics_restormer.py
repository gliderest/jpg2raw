import torch
import torch.nn as nn
import torch.nn.functional as F
from models.wavelet_restormer import WaveletRestormerInverseISP


class PhysicsGlobalHead(nn.Module):
    """Từ cam_embed (B, cam_dim) dự đoán Gamma (B,3), CCM (B,4,3) và Bias (B,4)."""
    def __init__(self, cam_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cam_dim, 128),
            nn.GELU(),
            nn.Linear(128, 3 + 12 + 4),
        )
        # Khởi tạo gần với phép chiếu identity: sRGB gamma ~ 2.2, RGGB map từ RGB
        nn.init.zeros_(self.mlp[-1].weight)
        init_bias = torch.tensor([
            0.0, 0.0, 0.0,                  # delta gamma
            1.0, 0.0, 0.0,                  # R <- R
            0.0, 1.0, 0.0,                  # G1 <- G
            0.0, 1.0, 0.0,                  # G2 <- G
            0.0, 0.0, 1.0,                  # B <- B
            0.0, 0.0, 0.0, 0.0,             # bias
        ], dtype=torch.float32)
        self.mlp[-1].bias.data.copy_(init_bias)

    def forward(self, jpg: torch.Tensor, cam_embed: torch.Tensor) -> torch.Tensor:
        b, _, h, w = jpg.shape
        params = self.mlp(cam_embed)
        gamma = (2.2 + params[:, :3]).clamp(0.5, 4.0).view(b, 3, 1, 1)
        ccm = params[:, 3:15].view(b, 4, 3)
        bias = params[:, 15:].view(b, 4, 1, 1)

        # Downsample JPG về độ phân giải packed RAW (H/2, W/2) rồi linearize bằng gamma
        jpg_ds = F.avg_pool2d(jpg.clamp(1e-4, 1.0), kernel_size=2, stride=2)
        jpg_lin = torch.pow(jpg_ds, gamma)

        # Đơn giản & chuẩn tensor shape:
        coarse_raw = torch.einsum("brc,bchw->brhw", ccm, jpg_lin) + bias
        return coarse_raw.clamp(0.0, 1.0)


class PhysicsWaveletRestormer(nn.Module):
    def __init__(self, dim=48, num_blocks=[2, 3, 4], heads=[1, 2, 4], cam_dim=128):
        super().__init__()
        self.global_head = PhysicsGlobalHead(cam_dim=cam_dim)
        self.backbone = WaveletRestormerInverseISP(
            dim=dim, num_blocks=num_blocks, heads=heads, cam_dim=cam_dim
        )

    def forward(self, jpg: torch.Tensor, cam_embed: torch.Tensor) -> torch.Tensor:
        coarse_raw = self.global_head(jpg, cam_embed)
        # Giới hạn residual trong [-0.2, 0.2] để không phá vỡ ma trận màu & vùng tối
        residual = (self.backbone(jpg, cam_embed=cam_embed) - 0.5) * 0.4
        return (coarse_raw + residual).clamp(1e-5, 1.0)

