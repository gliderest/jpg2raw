import argparse
import os
import cv2
import numpy as np
import torch

from eval_compare_fixed import load_center_pair
from models.wavelet_restormer import WaveletRestormerInverseISP
from models.personalization import ISPPriorEncoder, ISPPriorEncoderV2
from eval.metrics import evaluate_batch


def packed_rggb_to_preview(packed: np.ndarray) -> np.ndarray:
    """Chuyển (4, H/2, W/2) -> ảnh RGB uint8 để xem bằng mắt (gamma 2.2 + simple white balance)."""
    r, g1, g2, b = packed[0], packed[1], packed[2], packed[3]
    g = 0.5 * (g1 + g2)
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (np.clip(rgb_gamma, 0.0, 1.0) * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=str, default="LEICA_D_LUX_3")
    parser.add_argument("--ckpt", type=str, default="checkpoints/sota_wavelet_v2_scaled/best.pt")
    parser.add_argument("--arch", type=str, choices=["v1", "v2"], default="v2")
    parser.add_argument("--k_shot", type=int, default=3)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # Load model
    if args.arch == "v2":
        enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    else:
        enc = ISPPriorEncoder(cam_dim=128).to(device)
    model = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    model.load_state_dict(ckpt["model"])
    enc.eval()
    model.eval()

    # Load ảnh từ dataset_root/<cam>
    jpg_dir = os.path.join("dataset_root", args.cam, "jpg")
    raw_dir = os.path.join("dataset_root", args.cam, "raw")
    raw_files = sorted(os.listdir(raw_dir))
    pairs = []
    for rf in raw_files:
        stem = os.path.splitext(rf)[0]
        jp = os.path.join(jpg_dir, stem + ".jpg")
        rp = os.path.join(raw_dir, rf)
        if os.path.exists(jp) and os.path.exists(rp):
            pairs.append((stem, *load_center_pair(jp, rp, patch_size=args.patch_size)))

    sup_jpg = torch.stack([p[1] for p in pairs[:args.k_shot]]).unsqueeze(0).to(device)
    sup_raw = torch.stack([p[2] for p in pairs[:args.k_shot]]).unsqueeze(0).to(device)

    with torch.no_grad():
        if args.arch == "v2":
            exif = torch.zeros((1, args.k_shot, 3), device=device)
            z_cam = enc(sup_jpg, sup_raw, exif)
        else:
            z_cam = enc(sup_jpg, sup_raw)

        for stem, j, r in pairs[args.k_shot:args.k_shot + args.num_samples]:
            pred = model(j.unsqueeze(0).to(device), cam_embed=z_cam)
            m = evaluate_batch(pred, r.unsqueeze(0).to(device))

            pred_np = pred.squeeze(0).cpu().numpy()
            gt_np = r.numpy()
            jpg_np = (j.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

            # Lưu file RAW dự đoán dạng .npy
            np.save(os.path.join(args.out_dir, f"{args.cam}_{stem}_pred_raw.npy"), pred_np)

            # Ghép ảnh so sánh 3 cột: JPG | Pred | GT
            pred_vis = cv2.resize(packed_rggb_to_preview(pred_np), (jpg_np.shape[1], jpg_np.shape[0]))
            gt_vis = cv2.resize(packed_rggb_to_preview(gt_np), (jpg_np.shape[1], jpg_np.shape[0]))
            strip = np.concatenate([jpg_np, pred_vis, gt_vis], axis=1)
            cv2.imwrite(
                os.path.join(args.out_dir, f"{args.cam}_{stem}_compare.png"),
                cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
            )
            print(f"{stem} | PSNR: {m['psnr']:.2f} dB | Log-PSNR: {m['log_psnr']:.2f} dB | Angle Err: {m['angle_err']:.2f}°")


if __name__ == "__main__":
    main()
