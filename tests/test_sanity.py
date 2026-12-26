import torch
from data.raw_processor import load_paired_sample
from models.restormer_base import RestormerInverseISP
from eval.losses import InverseISPLoss

device = "cuda" if torch.cuda.is_available() else "cpu"
JPG_PATH = "C:/Users/Son/Downloads/my_code/jpg2raw/jpg2raw/images/SUN_2505.JPG"  # Thay bằng đường dẫn thật của bạn
RAW_PATH = "C:/Users/Son/Downloads/my_code/jpg2raw/jpg2raw/images/SUN_2505.NEF"  # Thay bằng đường dẫn thật của bạn

jpg, raw = load_paired_sample(JPG_PATH, RAW_PATH, patch_size=256)
jpg, raw = jpg.unsqueeze(0).to(device), raw.unsqueeze(0).to(device)
print(f"JPG: {tuple(jpg.shape)} | RAW: {tuple(raw.shape)} | Range: [{raw.min():.4f}, {raw.max():.4f}]")

model = RestormerInverseISP(dim=48).to(device)
criterion = InverseISPLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(1, 51):
    optimizer.zero_grad()
    pred = model(jpg)
    loss = criterion(pred, raw)
    loss.backward()
    optimizer.step()
    if step % 10 == 0 or step == 1:
        print(f"Step {step:02d} | Loss: {loss.item():.5f}")
