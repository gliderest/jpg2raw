import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# HƯỚNG A: ISP-Prior Encoder (Zero-tuning)
# ==========================================
class ISPPriorEncoder(nn.Module):
    """
    Nhận K cặp (JPG, RAW) của cùng 1 máy ảnh:
      support_jpg: (B, K, 3, H, W)
      support_raw: (B, K, 4, H/2, W/2)
    Trả về vector đặc trưng cảm biến/ISP:
      cam_embed: (B, cam_dim)
    """
    def __init__(self, cam_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, cam_dim),
        )

    def forward(self, support_jpg: torch.Tensor, support_raw: torch.Tensor) -> torch.Tensor:
        b, k, _, h, w = support_jpg.shape
        s_jpg = support_jpg.reshape(b * k, 3, h, w)
        s_raw = support_raw.reshape(b * k, 4, h // 2, w // 2)
        s_raw_up = F.interpolate(s_raw, size=(h, w), mode="bilinear", align_corners=False)

        pair = torch.cat([s_jpg, s_raw_up], dim=1)  # (B*K, 7, H, W)
        feats = self.net(pair).reshape(b, k, -1)    # (B, K, cam_dim)
        return feats.mean(dim=1)                    # Mean Pooling qua K shots


# ==========================================
# HƯỚNG B: LoRA cho Test-Time Adaptation
# ==========================================
class LoRAConv2d1x1(nn.Module):
    """Chèn nhánh Low-Rank Adaptation vào lớp Conv2d 1x1 (dùng cho QKV / project_out của MDTA)."""
    def __init__(self, base_conv: nn.Conv2d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_conv = base_conv
        for p in self.base_conv.parameters():
            p.requires_grad = False

        in_c = base_conv.in_channels
        out_c = base_conv.out_channels
        self.scaling = alpha / rank
        self.lora_a = nn.Conv2d(in_c, rank, kernel_size=1, bias=False)
        self.lora_b = nn.Conv2d(rank, out_c, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_conv(x) + self.lora_b(self.lora_a(x)) * self.scaling


def inject_lora_into_restormer(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    """Đóng băng toàn bộ model và gắn LoRA vào các lớp qkv / project_out trong MDTA."""
    for p in model.parameters():
        p.requires_grad = False

    trainable_params = []
    for module in model.modules():
        if module.__class__.__name__ == "MDTA":
            module.qkv = LoRAConv2d1x1(module.qkv, rank=rank, alpha=alpha)
            module.project_out = LoRAConv2d1x1(module.project_out, rank=rank, alpha=alpha)
            trainable_params.extend([
                module.qkv.lora_a.weight, module.qkv.lora_b.weight,
                module.project_out.lora_a.weight, module.project_out.lora_b.weight,
            ])
    return trainable_params


# ==========================================
# HƯỚNG C: In-Context Prompting (Channel Concat)
# ==========================================
class InContextAdapter(nn.Module):
    """
    Ghép trực tiếp đặc trưng tham chiếu (support_jpg, support_raw) vào đầu vào query
    để mạng tự đối chiếu ánh xạ màu ngay trong Forward Pass.
    """
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        # Hợp nhất 3 kênh query_jpg + 7 kênh trung bình từ support set -> 3 kênh đưa vào Restormer
        self.fuse = nn.Sequential(
            nn.Conv2d(3 + 7, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )

    def forward(self, query_jpg: torch.Tensor, support_jpg: torch.Tensor, support_raw: torch.Tensor):
        b, k, _, h, w = support_jpg.shape
        s_raw_up = F.interpolate(
            support_raw.reshape(b * k, 4, h // 2, w // 2),
            size=(query_jpg.shape[-2], query_jpg.shape[-1]),
            mode="bilinear", align_corners=False,
        ).reshape(b, k, 4, query_jpg.shape[-2], query_jpg.shape[-1])
        s_jpg = F.interpolate(
            support_jpg.reshape(b * k, 3, h, w),
            size=(query_jpg.shape[-2], query_jpg.shape[-1]),
            mode="bilinear", align_corners=False,
        ).reshape(b, k, 3, query_jpg.shape[-2], query_jpg.shape[-1])

        ref_feat = torch.cat([s_jpg.mean(dim=1), s_raw_up.mean(dim=1)], dim=1)  # (B, 7, H, W)
        x = query_jpg + self.fuse(torch.cat([query_jpg, ref_feat], dim=1))
        return self.base_model(x)


# ==========================================
# HƯỚNG D: Bổ sung thêm vào encoder (CNN, histogram...)
# ==========================================

def compute_color_stats(x: torch.Tensor, num_bins: int = 32) -> torch.Tensor:
    """
    Trích xuất thống kê không phụ thuộc nội dung trên tensor (N, C, H, W) trong [0, 1]:
      - mean, std (2*C)
      - quantiles: 0.05, 0.25, 0.5, 0.75, 0.95 (5*C)
      - soft histogram num_bins (num_bins*C)
    Trả về (N, C * (7 + num_bins)).
    """
    n, c, _, _ = x.shape
    flat = x.reshape(n, c, -1)  # (N, C, H*W)

    mean = flat.mean(dim=-1, keepdim=True)
    std = flat.std(dim=-1, keepdim=True)

    q_levels = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=x.device, dtype=x.dtype)
    quantiles = torch.quantile(flat, q_levels, dim=-1).permute(1, 2, 0)  # (N, C, 5)

    # Differentiable soft histogram dùng Gaussian kernel
    centers = torch.linspace(0.0, 1.0, num_bins, device=x.device, dtype=x.dtype).view(1, 1, 1, num_bins)
    sigma = 1.0 / num_bins
    # Giảm mẫu tối đa 4096 pixel để tiết kiệm VRAM & tăng tốc
    step = max(flat.shape[-1] // 4096, 1)
    sampled = flat[:, :, ::step].unsqueeze(-1)  # (N, C, M, 1)
    hist = torch.exp(-0.5 * ((sampled - centers) / sigma) ** 2).mean(dim=2)  # (N, C, num_bins)
    hist = hist / (hist.sum(dim=-1, keepdim=True) + 1e-6)

    stats = torch.cat([mean, std, quantiles, hist], dim=-1)  # (N, C, 7 + num_bins)
    return stats.reshape(n, -1)


class ISPPriorEncoderV2(nn.Module):
    """
    Encoder thế hệ 2 kết hợp:
      1. CNN Spatial Branch (cặp JPG + Upsample RAW -> 7 kênh)
      2. Histogram + Quantile + Moments Branch (content-invariant)
      3. EXIF Metadata Branch ([log_iso, log_exp, fnum])
    """
    def __init__(self, cam_dim: int = 128, num_bins: int = 32, exif_dim: int = 3):
        super().__init__()
        self.num_bins = num_bins
        self.cnn = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        stat_in_dim = (3 + 4) * (7 + num_bins)  # 7 kênh * (7 + 32) = 273
        self.stat_mlp = nn.Sequential(
            nn.Linear(stat_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.exif_mlp = nn.Sequential(
            nn.Linear(exif_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(128 + 128 + 32, cam_dim),
            nn.GELU(),
            nn.Linear(cam_dim, cam_dim),
        )

    def forward(
        self,
        support_jpg: torch.Tensor,
        support_raw: torch.Tensor,
        support_exif: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, k, _, h, w = support_jpg.shape
        s_jpg = support_jpg.reshape(b * k, 3, h, w)
        s_raw = support_raw.reshape(b * k, 4, h // 2, w // 2)
        s_raw_up = F.interpolate(s_raw, size=(h, w), mode="bilinear", align_corners=False)

        cnn_feat = self.cnn(torch.cat([s_jpg, s_raw_up], dim=1))
        stat_feat = self.stat_mlp(torch.cat([compute_color_stats(s_jpg, self.num_bins), compute_color_stats(s_raw, self.num_bins)], dim=-1))

        if support_exif is None:
            exif_in = torch.zeros((b * k, 3), device=s_jpg.device, dtype=s_jpg.dtype)
        else:
            exif_in = support_exif.reshape(b * k, 3)
        exif_feat = self.exif_mlp(exif_in)

        combined = self.fuse(torch.cat([cnn_feat, stat_feat, exif_feat], dim=-1))
        return combined.reshape(b, k, -1).mean(dim=1)  # (B, cam_dim)
