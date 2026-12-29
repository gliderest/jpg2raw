import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.episodic_dataset import CameraPairedDataset
from models.personalization import ISPPriorEncoderV2
from models.wavelet_restormer_phys import WaveletRestormerPhysInverseISP
from eval.metrics import evaluate_batch


# ==================== CONFIG ====================
DATA_ROOT = "dataset_root"
VAL_CAMS = ["LEICA_D_LUX_3"]
TRAIN_CAMS = None  # None = tự lấy tất cả folder trong DATA_ROOT trừ VAL_CAMS

SAVE_DIR = "checkpoints/sota_wavelet_v3_5_phys"
EPOCHS = 80
BATCH_SIZE = 2
LR = 2e-4
WEIGHT_DECAY = 1e-4
PATCH_SIZE = 256
K_SHOT = 3
Q_QUERY = 2
NUM_WORKERS = 4
CAM_DIM = 128
DIM = 48
SEED = 42
RESUME = None  # Ví dụ: "checkpoints/sota_wavelet_v3_5_phys/last.pt"
# ================================================


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_train_cams(data_root: str, val_cams: list, train_cams):
    if train_cams is not None:
        return train_cams
    val_set = set(val_cams)
    cams = [
        d for d in sorted(os.listdir(data_root))
        if os.path.isdir(os.path.join(data_root, d))
        and d not in val_set
        and os.path.isdir(os.path.join(data_root, d, "jpg"))
        and os.path.isdir(os.path.join(data_root, d, "raw"))
    ]
    return cams


def compute_support_exif(s_jpg: torch.Tensor, s_raw: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    j_mean = s_jpg.mean(dim=(-2, -1))
    r_mean = s_raw.mean(dim=(-2, -1))

    j_r, j_g, j_b = j_mean[..., 0], j_mean[..., 1], j_mean[..., 2]
    r_r = r_mean[..., 0]
    r_g = 0.5 * (r_mean[..., 1] + r_mean[..., 2])
    r_b = r_mean[..., 3]

    f0 = torch.log((r_r + eps) / (r_g + eps)) - torch.log((j_r + eps) / (j_g + eps))
    f1 = torch.log((r_b + eps) / (r_g + eps)) - torch.log((j_b + eps) / (j_g + eps))
    f2 = torch.log((r_g + eps) / (j_g + eps))
    return torch.stack([f0, f1, f2], dim=-1)


def compute_angle_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    p_rgb = torch.stack([pred[:, 0], 0.5 * (pred[:, 1] + pred[:, 2]), pred[:, 3]], dim=1)
    g_rgb = torch.stack([target[:, 0], 0.5 * (target[:, 1] + target[:, 2]), target[:, 3]], dim=1)

    p_norm = p_rgb.norm(dim=1, keepdim=True).clamp(min=eps)
    g_norm = g_rgb.norm(dim=1, keepdim=True).clamp(min=eps)
    cos_sim = ((p_rgb / p_norm) * (g_rgb / g_norm)).sum(dim=1).clamp(-1.0 + eps, 1.0 - eps)

    mask = (g_rgb.mean(dim=1) > 0.002).float()
    angle = torch.acos(cos_sim)
    return (angle * mask).sum() / (mask.sum() + 1e-6)


class WaveStormV35Loss(nn.Module):
    def __init__(self, w_l1: float = 1.0, w_log: float = 0.5, w_ang: float = 0.15, eps: float = 1e-3):
        super().__init__()
        self.w_l1 = w_l1
        self.w_log = w_log
        self.w_ang = w_ang
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l1 = F.l1_loss(pred, target)
        log_l1 = F.l1_loss(
            torch.log(pred.clamp(min=0.0) + self.eps),
            torch.log(target.clamp(min=0.0) + self.eps),
        )
        ang = compute_angle_loss(pred, target)
        total = self.w_l1 * l1 + self.w_log * log_l1 + self.w_ang * ang
        return total, l1.item(), log_l1.item(), ang.item()


@torch.no_grad()
def validate(encoder, model, val_loader, device):
    encoder.eval()
    model.eval()
    psnrs, log_psnrs, angles, aligned_psnrs = [], [], [], []

    for batch in tqdm(val_loader, desc="Val", leave=False):
        s_jpg = batch["support_jpg"].to(device)
        s_raw = batch["support_raw"].to(device)
        q_jpg = batch["query_jpg"].to(device)
        q_raw = batch["query_raw"].to(device)

        b, q, c, h, w = q_jpg.shape
        s_exif = compute_support_exif(s_jpg, s_raw)
        z_cam = encoder(s_jpg, s_raw, s_exif)
        z_exp = z_cam.unsqueeze(1).expand(-1, q, -1).reshape(b * q, -1)

        pred = model(q_jpg.reshape(b * q, c, h, w), cam_embed=z_exp)
        gt = q_raw.reshape(b * q, 4, h // 2, w // 2)

        m = evaluate_batch(pred, gt)
        psnrs.append(m["psnr"])
        log_psnrs.append(m["log_psnr"])
        angles.append(m["angle_err"])

        scale = (pred * gt).sum(dim=(1, 2, 3), keepdim=True) / ((pred * pred).sum(dim=(1, 2, 3), keepdim=True) + 1e-8)
        mse_aligned = ((pred * scale - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
        aligned_psnrs.append((-10.0 * torch.log10(mse_aligned)).mean().item())

    return {
        "psnr": float(np.mean(psnrs)),
        "log_psnr": float(np.mean(log_psnrs)),
        "angle_err": float(np.mean(angles)),
        "aligned_psnr": float(np.mean(aligned_psnrs)),
    }


def main():
    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_cams = get_train_cams(DATA_ROOT, VAL_CAMS, TRAIN_CAMS)
    print(f"Device: {device}")
    print(f"Train cams ({len(train_cams)}): {train_cams}")
    print(f"Val cams   ({len(VAL_CAMS)}): {VAL_CAMS}")

    if not train_cams:
        raise ValueError(f"Không tìm thấy thư mục camera train nào trong {DATA_ROOT}")

    train_ds = CameraPairedDataset(
        root_dir=DATA_ROOT,
        cameras=train_cams,
        patch_size=PATCH_SIZE,
        mode="episodic",
        k_shot=K_SHOT,
        q_query=Q_QUERY,
    )
    val_ds = CameraPairedDataset(
        root_dir=DATA_ROOT,
        cameras=VAL_CAMS,
        patch_size=PATCH_SIZE,
        mode="episodic",
        k_shot=K_SHOT,
        q_query=Q_QUERY,
    )
    val_subset = torch.utils.data.Subset(val_ds, range(min(len(val_ds), 40)))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=1, shuffle=False,
        num_workers=max(1, NUM_WORKERS // 2), pin_memory=True,
    )

    encoder = ISPPriorEncoderV2(cam_dim=CAM_DIM, num_bins=32, exif_dim=3).to(device)
    model = WaveletRestormerPhysInverseISP(dim=DIM, cam_dim=CAM_DIM).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = WaveStormV35Loss(w_l1=1.0, w_log=0.5, w_ang=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_epoch = 1
    best_psnr = -1e9
    best_angle = 1e9

    if RESUME and os.path.isfile(RESUME):
        ckpt = torch.load(RESUME, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", best_psnr)
        best_angle = ckpt.get("best_angle", best_angle)
        print(f"[Resume] Tiếp tục từ epoch {start_epoch} (best_psnr={best_psnr:.2f}, best_angle={best_angle:.2f})")

    for epoch in range(start_epoch, EPOCHS + 1):
        encoder.train()
        model.train()

        running_loss = 0.0
        running_l1 = 0.0
        running_log = 0.0
        running_ang = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{EPOCHS}", leave=True)
        for batch in pbar:
            s_jpg = batch["support_jpg"].to(device, non_blocking=True)
            s_raw = batch["support_raw"].to(device, non_blocking=True)
            q_jpg = batch["query_jpg"].to(device, non_blocking=True)
            q_raw = batch["query_raw"].to(device, non_blocking=True)

            b, q, c, h, w = q_jpg.shape
            s_exif = compute_support_exif(s_jpg, s_raw)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                if random.random() < 0.10:
                    z_cam = torch.zeros((b, CAM_DIM), device=device)
                else:
                    z_cam = encoder(s_jpg, s_raw, s_exif)

                z_exp = z_cam.unsqueeze(1).expand(-1, q, -1).reshape(b * q, -1)
                pred = model(q_jpg.reshape(b * q, c, h, w), cam_embed=z_exp)
                gt = q_raw.reshape(b * q, 4, h // 2, w // 2)

                loss, l1_v, log_v, ang_v = criterion(pred, gt)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(model.parameters()), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            running_l1 += l1_v
            running_log += log_v
            running_ang += ang_v

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "l1": f"{l1_v:.4f}",
                "ang": f"{ang_v:.4f}",
            })

        scheduler.step()
        n = len(train_loader)
        val_m = validate(encoder, model, val_loader, device)

        print(
            f"[Epoch {epoch:03d}/{EPOCHS}] "
            f"loss={running_loss/n:.4f} (l1={running_l1/n:.4f}, log={running_log/n:.4f}, ang={running_ang/n:.4f}) | "
            f"VAL PSNR={val_m['psnr']:.2f} dB | Aligned={val_m['aligned_psnr']:.2f} dB | "
            f"Log-PSNR={val_m['log_psnr']:.2f} dB | Angle={val_m['angle_err']:.2f}°"
        )

        ckpt_data = {
            "epoch": epoch,
            "encoder": encoder.state_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": best_psnr,
            "best_angle": best_angle,
        }

        torch.save(ckpt_data, os.path.join(SAVE_DIR, "last.pt"))
        if val_m["psnr"] > best_psnr:
            best_psnr = val_m["psnr"]
            ckpt_data["best_psnr"] = best_psnr
            torch.save(ckpt_data, os.path.join(SAVE_DIR, "best.pt"))
            print(f"  -> Đã lưu best.pt (PSNR={best_psnr:.2f} dB)")
        if val_m["angle_err"] < best_angle:
            best_angle = val_m["angle_err"]
            ckpt_data["best_angle"] = best_angle
            torch.save(ckpt_data, os.path.join(SAVE_DIR, "best_angle.pt"))
            print(f"  -> Đã lưu best_angle.pt (Angle={best_angle:.2f}°)")


if __name__ == "__main__":
    main()
