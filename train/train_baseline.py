import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.episodic_dataset import CameraPairedDataset
from models.restormer_base import RestormerInverseISP
from eval.losses import InverseISPLoss
from eval.metrics import evaluate_batch

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Cấu hình cơ bản
    ROOT_DIR = "dataset_root"
    TRAIN_CAMERAS = [
        "Canon_EOS_5D",
        "Canon_EOS_DIGITAL_REBEL_XSi",
        "Canon_EOS_20D",
        "Canon_EOS_40D",
    ]   # Thay bằng tên thư mục máy ảnh thật của bạn
    VAL_CAMERAS = [
    "NIKON_CORPORATION_NIKON_D700",
    ]   # Unseen camera để đo Exp 1.1 (Zero-shot)
    
    EPOCHS = 30         # ban dau 50
    BATCH_SIZE = 4
    PATCH_SIZE = 256
    LR = 2e-4
    SAVE_DIR = "checkpoints/baseline_exp1_1"
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_ds = CameraPairedDataset(ROOT_DIR, TRAIN_CAMERAS, patch_size=PATCH_SIZE, mode="standard")
    val_ds = CameraPairedDataset(ROOT_DIR, VAL_CAMERAS, patch_size=PATCH_SIZE, mode="standard")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    model = RestormerInverseISP(dim=48).to(device)
    criterion = InverseISPLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_psnr = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for jpg, raw in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
            jpg, raw = jpg.to(device), raw.to(device)
            optimizer.zero_grad()
            pred = model(jpg)
            loss = criterion(pred, raw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        avg_loss = total_loss / max(len(train_loader), 1)

        # Validation trên Unseen Camera
        model.eval()
        val_psnr, val_log_psnr, val_angle = 0.0, 0.0, 0.0
        with torch.no_grad():
            for jpg, raw in val_loader:
                jpg, raw = jpg.to(device), raw.to(device)
                pred = model(jpg)
                m = evaluate_batch(pred, raw)
                val_psnr += m["psnr"]
                val_log_psnr += m["log_psnr"]
                val_angle += m["angle_err"]
        n_val = max(len(val_loader), 1)
        val_psnr /= n_val
        val_log_psnr /= n_val
        val_angle /= n_val

        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Unseen PSNR: {val_psnr:.2f} dB | Log-PSNR: {val_log_psnr:.2f} dB | Angle Err: {val_angle:.2f}°")

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best.pt"))

if __name__ == "__main__":
    train()
