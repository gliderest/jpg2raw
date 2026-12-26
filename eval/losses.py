import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wavelet_restormer import HaarDWT


class InverseISPLoss(nn.Module):
    def __init__(self, log_weight=1.0, color_weight=1.0, eps=1e-3):
        super().__init__()
        self.log_weight = log_weight
        self.color_weight = color_weight
        self.eps = eps
        self.l1 = nn.L1Loss()

    def forward(self, pred_raw, gt_raw):
        pred_c = pred_raw.clamp(min=0.0)
        gt_c = gt_raw.clamp(min=0.0)

        # 1. L1 tuyến tính có trọng số cao hơn cho highlight
        hl_weight = 1.0 + 4.0 * (gt_c.clamp(max=2.5) ** 2)
        loss_lin = (torch.abs(pred_c - gt_c) * hl_weight).mean()

        # 2. L1 trên không gian Log (giữ nguyên chi tiết shadow)
        loss_log = self.l1(torch.log(pred_c + self.eps), torch.log(gt_c + self.eps))

        # 3. Angular Color Loss 3 kênh [R, G_avg, B] (giữ nguyên màu sạch của v3.1)
        p_rgb = torch.cat([pred_c[:, 0:1], 0.5 * (pred_c[:, 1:2] + pred_c[:, 2:3]), pred_c[:, 3:4]], dim=1)
        g_rgb = torch.cat([gt_c[:, 0:1], 0.5 * (gt_c[:, 1:2] + gt_c[:, 2:3]), gt_c[:, 3:4]], dim=1)

        mask = (g_rgb.mean(dim=1) > 0.005).float()
        cos_sim = F.cosine_similarity(p_rgb, g_rgb, dim=1, eps=1e-6).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        angle_rad = torch.acos(cos_sim)
        loss_color = (angle_rad * mask).sum() / mask.sum().clamp_min(1.0)

        return loss_lin + self.log_weight * loss_log + self.color_weight * loss_color



class WaveletInverseISPLoss(InverseISPLoss):
    def __init__(self, log_weight=1.0, color_weight=1.0, wavelet_weight=0.5, eps=1e-3):
        super().__init__(log_weight=log_weight, color_weight=color_weight, eps=eps)
        self.wavelet_weight = wavelet_weight
        self.dwt = HaarDWT()

    def forward(self, pred_raw, gt_raw):
        base_loss = super().forward(pred_raw, gt_raw)
        
        # Đổi từ clamp(0.0, 1.0) sang clamp(min=0.0)
        pred_w = self.dwt(pred_raw.clamp(min=0.0))
        gt_w = self.dwt(gt_raw.clamp(min=0.0))

        c = pred_raw.shape[1]
        loss_hf = self.l1(pred_w[:, c:], gt_w[:, c:])
        return base_loss + self.wavelet_weight * loss_hf
