import time
import torch
from models.restormer_base import RestormerInverseISP
from models.personalization import inject_lora_into_restormer
from data.episodic_dataset import CameraPairedDataset
from eval.losses import InverseISPLoss
from eval.metrics import evaluate_batch


def eval_lora_tta(
    root_dir: str = "dataset_root",
    unseen_cam: str = "NIKON_CORPORATION_NIKON_D700",
    ckpt_path: str = "checkpoints/baseline_exp1_1/best.pt",
    k_shot: int = 1,
    steps: int = 50,
    rank: int = 8,
    lr: float = 1e-3,
    patch_size: int = 256,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load toàn bộ ảnh của máy Nikon
    ds = CameraPairedDataset(root_dir, [unseen_cam], patch_size=patch_size, mode="standard")
    if len(ds) <= k_shot:
        raise RuntimeError(f"Cần nhiều hơn {k_shot} ảnh trong '{unseen_cam}', hiện có {len(ds)}.")

    # Tách cố định: k_shot ảnh đầu làm Support Set, phần còn lại làm Query Set
    sup_jpg, sup_raw = zip(*[ds[i] for i in range(k_shot)])
    sup_jpg = torch.stack(sup_jpg).to(device)
    sup_raw = torch.stack(sup_raw).to(device)

    qry_samples = [ds[i] for i in range(k_shot, len(ds))]

    # Load Base Model
    model = RestormerInverseISP(dim=48).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # Gắn LoRA & chuyển toàn bộ (gồm cả lora_a, lora_b mới tạo) lên GPU
    lora_params = inject_lora_into_restormer(model, rank=rank, alpha=rank * 2)
    model = model.to(device)
    optimizer = torch.optim.AdamW(lora_params, lr=lr)
    criterion = InverseISPLoss()

    # Test-Time Adaptation (TTA)
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        pred = model(sup_jpg)
        loss = criterion(pred, sup_raw)
        loss.backward()
        optimizer.step()
    adapt_time = time.time() - t0

    # Đánh giá trên Query Set
    model.eval()
    tot_psnr, tot_log_psnr, tot_angle = 0.0, 0.0, 0.0
    with torch.no_grad():
        for j, r in qry_samples:
            j = j.unsqueeze(0).to(device)
            r = r.unsqueeze(0).to(device)
            pred = model(j)
            m = evaluate_batch(pred, r)
            tot_psnr += m["psnr"]
            tot_log_psnr += m["log_psnr"]
            tot_angle += m["angle_err"]

    n = len(qry_samples)
    print(
        f"[LoRA TTA] K={k_shot} | steps={steps} | rank={rank} | "
        f"Adapt Time: {adapt_time:.2f}s | "
        f"PSNR: {tot_psnr/n:.2f} dB | Log-PSNR: {tot_log_psnr/n:.2f} dB | Angle Err: {tot_angle/n:.2f}°"
    )


if __name__ == "__main__":
    for k in [1, 3, 5]:
        eval_lora_tta(k_shot=k, steps=50, rank=8, lr=1e-3)
