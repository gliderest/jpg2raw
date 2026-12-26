import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.episodic_dataset import CameraPairedDataset
from models.wavelet_restormer import WaveletRestormerInverseISP
from models.personalization import ISPPriorEncoder
from eval.losses import WaveletInverseISPLoss
from eval.metrics import evaluate_batch


def train_wavelet_isp_prior():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ROOT_DIR = "dataset_root"
    TRAIN_CAMERAS = [
        # Canon (539 ảnh)
        "Canon_EOS_DIGITAL_REBEL_XSi",
        "Canon_EOS_5D",
        "Canon_EOS_20D",
        "Canon_EOS_40D",
        "Canon_EOS_1D_Mark_II",
        "Canon_EOS_30D",
        # Nikon (156 ảnh)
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
    SAVE_DIR = f"checkpoints/wavelet_isp_prior_k{K_SHOT}_scaled"
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_ds = CameraPairedDataset(
        ROOT_DIR, TRAIN_CAMERAS, patch_size=PATCH_SIZE,
        mode="episodic", k_shot=K_SHOT, q_query=Q_QUERY
    )
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)

    val_ds = CameraPairedDataset(ROOT_DIR, VAL_CAMERAS, patch_size=PATCH_SIZE, mode="standard")
    sup_jpg, sup_raw = zip(*[val_ds[i] for i in range(K_SHOT)])
    sup_jpg_val = torch.stack(sup_jpg).unsqueeze(0).to(device)
    sup_raw_val = torch.stack(sup_raw).unsqueeze(0).to(device)
    qry_val = [val_ds[i] for i in range(K_SHOT, len(val_ds))]

    encoder = ISPPriorEncoder(cam_dim=CAM_DIM).to(device)
    model = WaveletRestormerInverseISP(dim=48, cam_dim=CAM_DIM).to(device)

    params = list(encoder.parameters()) + list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = WaveletInverseISPLoss()

    best_psnr = -1.0
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(tqdm(train_loader, total=STEPS_PER_EPOCH, desc=f"Epoch {epoch}/{EPOCHS} [Wavelet-ISP-Prior]")):
            if step >= STEPS_PER_EPOCH:
                break
            s_jpg = batch["support_jpg"].to(device)
            s_raw = batch["support_raw"].to(device)
            q_jpg = batch["query_jpg"].to(device)
            q_raw = batch["query_raw"].to(device)

            b, q, _, h, w = q_jpg.shape
            optimizer.zero_grad()

            cam_embed = encoder(s_jpg, s_raw)
            cam_embed_q = cam_embed.unsqueeze(1).expand(-1, q, -1).reshape(b * q, -1)

            pred = model(q_jpg.reshape(b * q, 3, h, w), cam_embed=cam_embed_q)
            loss = criterion(pred, q_raw.reshape(b * q, 4, h // 2, w // 2))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        encoder.eval()
        model.eval()
        val_psnr, val_log_psnr, val_angle = 0.0, 0.0, 0.0
        with torch.no_grad():
            z_cam = encoder(sup_jpg_val, sup_raw_val)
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


if __name__ == "__main__":
    train_wavelet_isp_prior()
