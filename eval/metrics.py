import math
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """PSNR trên không gian tuyến tính RAW [0, 1]."""
    mse = F.mse_loss(pred, target).item()
    if mse < eps:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)

@torch.no_grad()
def compute_log_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> float:
    """PSNR trên không gian Log để đánh giá vùng tối (shadow)."""
    p_log = torch.log(pred.clamp(0.0, 1.0) + eps)
    t_log = torch.log(target.clamp(0.0, 1.0) + eps)
    max_val = math.log(1.0 + eps) - math.log(eps)
    mse = F.mse_loss(p_log, t_log).item()
    if mse < 1e-8:
        return 100.0
    return 20.0 * math.log10(max_val / math.sqrt(mse))

@torch.no_grad()
def compute_angular_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Sai số góc màu (độ) giữa vector 4 kênh RGGB dự đoán và thật."""
    cos_sim = F.cosine_similarity(pred, target, dim=1, eps=eps).clamp(-1.0 + eps, 1.0 - eps)
    angle_rad = torch.acos(cos_sim)
    return (angle_rad * (180.0 / math.pi)).mean().item()

def evaluate_batch(pred: torch.Tensor, target: torch.Tensor) -> dict:
    return {
        "psnr": compute_psnr(pred, target),
        "log_psnr": compute_log_psnr(pred, target),
        "angle_err": compute_angular_error(pred, target),
    }
