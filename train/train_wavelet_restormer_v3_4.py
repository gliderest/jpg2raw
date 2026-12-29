import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.episodic_dataset import CameraPairedDataset
from models.wavelet_restormer_phys import WaveletRestormerPhysInverseISP
from models.personalization import ISPPriorEncoderV2
from eval.losses import WaveletInverseISPLoss
from eval.metrics import evaluate_batch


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


def color_and_shadow_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    pred_c = pred.clamp(min=0.0)
    tgt_c = target.clamp(min=0.0)

    g_p = 0.5 * (pred_c[:, 1:2] + pred_c[:, 2:3])
    g_t = 0.5 * (tgt_c[:, 1:2] + tgt_c[:, 2:3])

    valid = (g_t > 0.005).float()
    denom = valid.sum().clamp_min(1.0)

    log_rg_p = torch.log(pred_c[:, 0:1] + eps) - torch.log(g_p + eps)
    log_rg_t = torch.log(tgt_c[:, 0:1] + eps) - torch.log(g_t + eps)
    log_bg_p = torch.log(pred_c[:, 3:4] + eps) - torch.log(g_p + eps)
    log_bg_t = torch.log(tgt_c[:, 3:4] + eps) - torch.log(g_t + eps)
    loss_chroma = ((log_rg_p - log_rg_t).abs() * valid).sum() / denom + ((log_bg_p - log_bg_t).abs() * valid).sum() / denom

    loss_gamma = F.l1_loss((pred_c + 1e-6).pow(1.0 / 2.2), (tgt_c + 1e-6).pow(1.0 / 2.2))

    shadow_mask = (tgt_c < 0.02).float()
    loss_shadow = ((pred_c - tgt_c).abs() * shadow_mask).sum() / shadow_mask.sum().clamp_min(1.0)

    return 0.3 * loss_chroma + 0.2 * loss_gamma + 0.15 * loss_shadow


def train_sota_wavelet_v3_4():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ROOT_DIR = "dataset_root"
    TRAIN_CAMERAS = [
        "Canon_EOS_DIGITAL_REBEL_XSi",
        "Canon_EOS_5D",
        "Canon_EOS_20D",
        "Canon_EOS_40D",
        "Canon_EOS_1D_Mark_II",
        "Canon_EOS_30D",
        "NIKON_CORPORATION_NIKON_D70s",
        "NIKON_CORPORATION_NIKON_D70",
        "NIKON_CORPORATION_NIKON_D100",
    ]
    VAL_CAMERAS = ["NIKON_CORPORATION_NIKON_D700"]

    K_SHOT = 1
    Q_QUERY = 2
    CAM_DIM = 128
    PATCH_SIZE = 256
    EPOCHS = 50
    STEPS_PER_EPOCH = 60
    LR = 2e-4
    SAVE_DIR = "checkpoints/sota_wavelet_v3_4_phys"

    os.makedirs(SAVE_DIR, exist_ok=True)

    train_ds = CameraPairedDataset(
        ROOT_DIR, TRAIN_CAMERAS, patch_size=PATCH_SIZE,
        mode="episodic", k_shot=K_SHOT, q_query=Q_QUERY
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    val_ds = CameraPairedDataset(ROOT_DIR, VAL_CAMERAS, patch_size=PATCH_SIZE, mode="standard")
    sup_jpg, sup_raw = zip(*[val_ds[i] for i in range(K_SHOT)])
    sup_jpg_val = torch.stack(sup_jpg).unsqueeze(0).to(device)
    sup_raw_val = torch.stack(sup_raw).unsqueeze(0).to(device)
    sup_exif_val = compute_support_exif(sup_jpg_val, sup_raw_val)
    qry_val = [val_ds[i] for i in range(K_SHOT, len(val_ds))]

    encoder = ISPPriorEncoderV2(cam_dim=CAM_DIM, num_bins=32, exif_dim=3).to(device)
    model = WaveletRestormerPhysInverseISP(dim=48, cam_dim=CAM_DIM).to(device)

    params = list(encoder.parameters()) + list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = WaveletInverseISPLoss()

    best_psnr = -1.0
    best_angle = 1e9
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(tqdm(train_loader, total=STEPS_PER_EPOCH, desc=f"Epoch {epoch}/{EPOCHS} [PHYS-V3.4]")):
            if step >= STEPS_PER_EPOCH:
                break
            s_jpg = batch["support_jpg"].to(device)
            s_raw = batch["support_raw"].to(device)
            q_jpg = batch["query_jpg"].to(device)
            q_raw = batch["query_raw"].to(device)

            b, q, _, h, w = q_jpg.shape
            s_exif = compute_support_exif(s_jpg, s_raw)
            optimizer.zero_grad()

            cam_embed = encoder(s_jpg, s_raw, s_exif)
            cam_embed_q = cam_embed.unsqueeze(1).expand(-1, q, -1).reshape(b * q, -1)

            pred = model(q_jpg.reshape(b * q, 3, h, w), cam_embed=cam_embed_q)
            target = q_raw.reshape(b * q, 4, h // 2, w // 2)
            loss = criterion(pred, target) + color_and_shadow_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        encoder.eval()
        model.eval()
        val_psnr, val_log_psnr, val_angle = 0.0, 0.0, 0.0
        with torch.no_grad():
            z_cam = encoder(sup_jpg_val, sup_raw_val, sup_exif_val)
            for j, r in qry_val:
                j = j.unsqueeze(0).to(device)
                r = r.unsqueeze(0).to(device)
                pred = model(j, cam_embed=z_cam)
                m = evaluate_batch(pred, r)
                val_psnr += m["psnr"]
                val_log_psnr += m["log_psnr"]
                val_angle += m["angle_err"]
        n_val = max(len(qry_val), 1)
        val_psnr /= n_val
        val_log_psnr /= n_val
        val_angle /= n_val

        print(
            f"Epoch {epoch:03d} | Loss: {total_loss/STEPS_PER_EPOCH:.4f} | "
            f"Nikon (K={K_SHOT}) PSNR: {val_psnr:.2f} dB | Log-PSNR: {val_log_psnr:.2f} dB | Angle Err: {val_angle:.2f}°"
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                {"encoder": encoder.state_dict(), "model": model.state_dict()},
                os.path.join(SAVE_DIR, "best.pt"),
            )
        if val_angle < best_angle:
            best_angle = val_angle
            torch.save(
                {"encoder": encoder.state_dict(), "model": model.state_dict()},
                os.path.join(SAVE_DIR, "best_angle.pt"),
            )


if __name__ == "__main__":
    train_sota_wavelet_v3_4()
