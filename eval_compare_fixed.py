import os
import cv2
import numpy as np
import rawpy
import torch
import torch.nn as nn

from models.restormer_base import RestormerInverseISP
from models.wavelet_restormer import WaveletRestormerInverseISP
from models.personalization import ISPPriorEncoder, ISPPriorEncoderV2, InContextAdapter
from eval.losses import WaveletInverseISPLoss
from eval.metrics import evaluate_batch


def load_center_pair(jpg_path: str, raw_path: str, patch_size: int = 256):
    bgr = cv2.imread(jpg_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    with rawpy.imread(raw_path) as raw:
        raw_img = raw.raw_image_visible.astype(np.float32)
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
        raw_norm = np.clip((raw_img - black) / max(white - black, 1.0), 0.0, 1.0)
        pattern = raw.raw_pattern

    rh, rw = (raw_norm.shape[0] // 2) * 2, (raw_norm.shape[1] // 2) * 2
    raw_norm = raw_norm[:rh, :rw]
    if rgb.shape[0] != rh or rgb.shape[1] != rw:
        rgb = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)

    ph = (min(patch_size, rh) // 2) * 2
    pw = (min(patch_size, rw) // 2) * 2
    y0 = ((rh - ph) // 2) // 2 * 2
    x0 = ((rw - pw) // 2) // 2 * 2

    rgb_crop = rgb[y0:y0 + ph, x0:x0 + pw]
    raw_crop = raw_norm[y0:y0 + ph, x0:x0 + pw]

    c = {
        int(pattern[0, 0]): raw_crop[0::2, 0::2],
        int(pattern[0, 1]): raw_crop[0::2, 1::2],
        int(pattern[1, 0]): raw_crop[1::2, 0::2],
        int(pattern[1, 1]): raw_crop[1::2, 1::2],
    }
    packed = np.stack([c[0], c[1], c[3], c[2]], axis=0)

    jpg_t = torch.from_numpy(rgb_crop).permute(2, 0, 1).contiguous()
    raw_t = torch.from_numpy(packed).contiguous()
    return jpg_t, raw_t


def load_camera_pairs(root_dir: str, cam: str, patch_size: int = 256):
    jpg_dir = os.path.join(root_dir, cam, "jpg")
    raw_dir = os.path.join(root_dir, cam, "raw")
    raw_files = sorted(os.listdir(raw_dir))
    pairs = []
    for rf in raw_files:
        stem = os.path.splitext(rf)[0]
        jpg_path = os.path.join(jpg_dir, stem + ".jpg")
        raw_path = os.path.join(raw_dir, rf)
        if os.path.exists(jpg_path) and os.path.exists(raw_path):
            pairs.append(load_center_pair(jpg_path, raw_path, patch_size))
    return pairs


def eval_pairs(model_fn, pairs, k_shot: int, device: str):
    sup_jpg = torch.stack([pairs[i][0] for i in range(k_shot)]).unsqueeze(0).to(device)
    sup_raw = torch.stack([pairs[i][1] for i in range(k_shot)]).unsqueeze(0).to(device)

    psnr, log_psnr, angle = 0.0, 0.0, 0.0
    n = len(pairs) - k_shot
    with torch.no_grad():
        for i in range(k_shot, len(pairs)):
            j = pairs[i][0].unsqueeze(0).to(device)
            r = pairs[i][1].unsqueeze(0).to(device)
            pred = model_fn(j, sup_jpg, sup_raw)
            m = evaluate_batch(pred, r)
            psnr += m["psnr"]
            log_psnr += m["log_psnr"]
            angle += m["angle_err"]
    return psnr / n, log_psnr / n, angle / n


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / rank
        self.lora_a = nn.Conv2d(base.in_channels, rank, kernel_size=1, bias=False)
        self.lora_b = nn.Conv2d(rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def inject_lora_1x1(model: nn.Module, rank: int = 4):
    lora_params = []
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1) and child.groups == 1:
                wrapped = LoRAConv2d(child, rank=rank).to(child.weight.device)
                setattr(module, child_name, wrapped)
                lora_params.extend(list(wrapped.lora_a.parameters()) + list(wrapped.lora_b.parameters()))
    return lora_params


def eval_sota_v2_with_lora_tta(pairs, k_shot: int, device: str, steps: int = 20, lr: float = 1e-4, rank: int = 4):
    enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    model = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/sota_wavelet_v2_scaled/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    model.load_state_dict(ckpt["model"])
    enc.eval()

    sup_jpg = torch.stack([pairs[i][0] for i in range(k_shot)]).unsqueeze(0).to(device)
    sup_raw = torch.stack([pairs[i][1] for i in range(k_shot)]).unsqueeze(0).to(device)
    sup_exif = torch.zeros((1, k_shot, 3), device=device)

    with torch.no_grad():
        z_cam = enc(sup_jpg, sup_raw, sup_exif).detach()

    for p in model.parameters():
        p.requires_grad = False
    lora_params = inject_lora_1x1(model, rank=rank)
    opt = torch.optim.AdamW(lora_params, lr=lr)
    crit = WaveletInverseISPLoss()

    model.train()
    sj_b = sup_jpg.squeeze(0)
    sr_b = sup_raw.squeeze(0)
    z_b = z_cam.expand(k_shot, -1)
    for _ in range(steps):
        opt.zero_grad()
        pred = model(sj_b, cam_embed=z_b)
        loss = crit(pred, sr_b)
        loss.backward()
        opt.step()

    model.eval()
    psnr, log_psnr, angle = 0.0, 0.0, 0.0
    n = len(pairs) - k_shot
    with torch.no_grad():
        for i in range(k_shot, len(pairs)):
            j = pairs[i][0].unsqueeze(0).to(device)
            r = pairs[i][1].unsqueeze(0).to(device)
            pred = model(j, cam_embed=z_cam)
            m = evaluate_batch(pred, r)
            psnr += m["psnr"]
            log_psnr += m["log_psnr"]
            angle += m["angle_err"]
    return psnr / n, log_psnr / n, angle / n


def load_baseline(device):
    m = RestormerInverseISP(dim=48).to(device)
    m.load_state_dict(torch.load("checkpoints/baseline_exp1_1/best.pt", map_location=device))
    m.eval()
    return lambda j, sj, sr: m(j)


def load_incontext(device):
    m = InContextAdapter(RestormerInverseISP(dim=48)).to(device)
    m.load_state_dict(torch.load("checkpoints/incontext_k1/best.pt", map_location=device))
    m.eval()
    return lambda j, sj, sr: m(j, sj, sr)


def load_isp_prior(device):
    enc = ISPPriorEncoder(cam_dim=128).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/isp_prior_k1/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr))


def load_sota_v2(device):
    enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/sota_physics_wavelet_k1/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr, torch.zeros((sj.shape[0], sj.shape[1], 3), device=device)))


def load_wavelet_scaled(device):
    enc = ISPPriorEncoder(cam_dim=128).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/wavelet_isp_prior_k1_scaled/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr))


def load_sota_v2_scaled(device):
    enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/sota_wavelet_v2_scaled/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr, torch.zeros((sj.shape[0], sj.shape[1], 3), device=device)))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [
        ("baseline_exp1_1 (0-shot)", load_baseline),
        ("incontext_k1", load_incontext),
        ("isp_prior_k1", load_isp_prior),
        ("sota_physics_wavelet_k1", load_sota_v2),
        ("wavelet_isp_prior_scaled", load_wavelet_scaled),
        ("sota_wavelet_v2_scaled", load_sota_v2_scaled),
    ]

    for cam in ["NIKON_CORPORATION_NIKON_D700", "LEICA_D_LUX_3"]:
        print(f"\n=== Camera (CENTER-CROP): {cam} ===")
        pairs = load_camera_pairs("dataset_root", cam, patch_size=256)
        print(f"Loaded {len(pairs)} center-crop pairs")
        for k in [1, 3, 5]:
            print(f"--- K={k} ---")
            for name, loader in models:
                try:
                    fn = loader(device)
                    p, lp, a = eval_pairs(fn, pairs, k_shot=k, device=device)
                    print(f"{name:28s} | PSNR: {p:.2f} dB | Log-PSNR: {lp:.2f} dB | Angle Err: {a:.2f}°")
                except Exception as e:
                    print(f"{name:28s} | Lỗi: {e}")
            p, lp, a = eval_sota_v2_with_lora_tta(pairs, k_shot=k, device=device, steps=20, lr=1e-4, rank=4)
            print(f"{'sota_v2_scaled + LoRA TTA':28s} | PSNR: {p:.2f} dB | Log-PSNR: {lp:.2f} dB | Angle Err: {a:.2f}°")
