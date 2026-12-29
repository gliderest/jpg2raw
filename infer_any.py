import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data.raw_processor import _read_raw_and_meta
from models.wavelet_restormer_phys import WaveletRestormerPhysInverseISP
from models.personalization import ISPPriorEncoderV2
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


def apply_flip_np(arr: np.ndarray, flip: int) -> np.ndarray:
    if flip == 3:
        return np.rot90(arr, 2)
    if flip == 5:
        return np.rot90(arr, 1)
    if flip == 6:
        return np.rot90(arr, -1)
    return arr


def load_jpg_tensor(path: str, max_side: int = None, ref_flip: int = None, ref_hw=None) -> torch.Tensor:
    if ref_flip is not None and ref_hw is not None:
        img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    else:
        img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if ref_flip is not None and ref_hw is not None:
        h_raw, w_raw = ref_hw
        if (img.shape[0] > img.shape[1]) != (h_raw > w_raw):
            if ref_flip == 5:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif ref_flip == 6:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif ref_flip == 3:
            img = cv2.rotate(img, cv2.ROTATE_180)
        img = cv2.resize(img, (w_raw * 2, h_raw * 2), interpolation=cv2.INTER_AREA)

    if max_side is not None:
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            nh = (int(h * scale) // 16) * 16
            nw = (int(w * scale) // 16) * 16
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def load_support_pair(jpg_path: str, raw_path: str, size: int = 256):
    # Giống hệt export_dng_v3.py: resize toàn ảnh bằng mode="area"
    rggb_np, flip, _ = _read_raw_and_meta(raw_path, normalize_wb=True)
    _, h_raw, w_raw = rggb_np.shape

    s_jpg = load_jpg_tensor(jpg_path, ref_flip=flip, ref_hw=(h_raw, w_raw)).unsqueeze(0)
    s_raw = torch.from_numpy(rggb_np).float().unsqueeze(0)

    s_jpg = F.interpolate(s_jpg, size=(size, size), mode="area").squeeze(0)
    s_raw = F.interpolate(s_raw, size=(size // 2, size // 2), mode="area").squeeze(0)
    return s_jpg, s_raw


def pad_to_multiple(x: torch.Tensor, mult: int = 16):
    _, _, h, w = x.shape
    pad_h = (mult - h % mult) % mult
    pad_w = (mult - w % mult) % mult
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def rggb_to_preview_rgb(raw4: np.ndarray, gamma: float = 2.2, flip: int = 0) -> np.ndarray:
    r = raw4[0]
    g = 0.5 * (raw4[1] + raw4[2])
    b = raw4[3]
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb = np.power(rgb + 1e-6, 1.0 / gamma)
    vis = (rgb * 255.0).astype(np.uint8)
    return apply_flip_np(vis, flip).copy()


def save_compare_image(input_rgb_t: torch.Tensor, pred_np: np.ndarray, gt_np: np.ndarray, out_path: str, flip: int = 0):
    pred_vis = rggb_to_preview_rgb(pred_np, gamma=2.2, flip=flip)
    gt_vis = rggb_to_preview_rgb(gt_np, gamma=2.2, flip=flip)
    h, w = pred_vis.shape[:2]

    inp_vis = (input_rgb_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    inp_vis = apply_flip_np(inp_vis, flip).copy()
    inp_vis = cv2.resize(inp_vis, (w, h), interpolation=cv2.INTER_AREA)

    gap = np.full((h, 8, 3), 255, dtype=np.uint8)
    grid = np.concatenate([inp_vis, gap, pred_vis, gap, gt_vis], axis=1)
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description="WaveStorm Inference (khớp logic export_dng_v3.py)")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--gt", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default="checkpoints/sota_wavelet_v3_4_phys/best.pt")
    parser.add_argument("--mode", type=str, choices=["zero-shot", "few-shot"], default="zero-shot")
    parser.add_argument("--support-jpg", type=str, nargs="*", default=[])
    parser.add_argument("--support-raw", type=str, nargs="*", default=[])
    parser.add_argument("--use-global-gain", action="store_true", help="Bù sáng từ support set giống export_dng_v3.py")
    parser.add_argument("--out-dir", type=str, default="outputs_infer")
    parser.add_argument("--max-side", type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cam_dim = 128

    encoder = ISPPriorEncoderV2(cam_dim=cam_dim, num_bins=32, exif_dim=3).to(device)
    model = WaveletRestormerPhysInverseISP(dim=48, cam_dim=cam_dim).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    model.load_state_dict(ckpt["model"])
    encoder.eval()
    model.eval()

    with torch.no_grad():
        global_gain = 1.0
        if args.mode == "few-shot":
            if len(args.support_jpg) == 0 or len(args.support_jpg) != len(args.support_raw):
                raise ValueError("Chế độ few-shot cần truyền số lượng --support-jpg và --support-raw bằng nhau (>= 1).")

            s_jpgs, s_raws = zip(*[
                load_support_pair(j, r, size=256)
                for j, r in zip(args.support_jpg, args.support_raw)
            ])
            s_jpg_t = torch.stack(s_jpgs).unsqueeze(0).to(device)
            s_raw_t = torch.stack(s_raws).unsqueeze(0).to(device)
            s_exif_t = compute_support_exif(s_jpg_t, s_raw_t)
            z_cam = encoder(s_jpg_t, s_raw_t, s_exif_t)
            print(f"[Few-shot] Đã trích xuất z_cam từ K={len(s_jpgs)} cặp support (resize area).")

            if args.use_global_gain:
                sup_in = s_jpg_t.squeeze(0)
                sup_pred = model(sup_in, cam_embed=z_cam.expand(sup_in.size(0), -1))
                sup_raw_rs = F.interpolate(s_raw_t.squeeze(0), size=sup_pred.shape[-2:], mode="area")
                global_gain = float((sup_raw_rs.mean() / (sup_pred.mean() + 1e-6)).clamp(0.5, 3.0).item())
                print(f"[Global Gain] support global_gain = {global_gain:.3f}")
        else:
            z_cam = torch.zeros((1, cam_dim), device=device)
            print("[Zero-shot] Dùng vector z_cam = 0 (neutral camera prior).")

        gt_np = None
        gt_flip = 0
        ref_hw = None
        if args.gt is not None:
            gt_np, gt_flip, _ = _read_raw_and_meta(args.gt, normalize_wb=True)
            ref_hw = gt_np.shape[1:]

        q_jpg = load_jpg_tensor(
            args.input,
            max_side=args.max_side,
            ref_flip=gt_flip if args.gt is not None else None,
            ref_hw=ref_hw,
        ).unsqueeze(0).to(device)
        q_pad, orig_h, orig_w = pad_to_multiple(q_jpg, mult=16)

        pred = model(q_pad, cam_embed=z_cam)
        pred = (pred[:, :, :orig_h // 2, :orig_w // 2] * global_gain).clamp(min=0.0)

        if gt_np is not None:
            gt_t = torch.from_numpy(gt_np).float().unsqueeze(0).to(device)
            if gt_t.shape[-2:] != pred.shape[-2:]:
                gt_t = F.interpolate(gt_t, size=pred.shape[-2:], mode="bilinear", align_corners=False)

            metrics = evaluate_batch(pred, gt_t)
            print(
                f"[So sánh GT] PSNR: {metrics['psnr']:.2f} dB | "
                f"Log-PSNR: {metrics['log_psnr']:.2f} dB | "
                f"Angle Err: {metrics['angle_err']:.2f}°"
            )
            gt_np = gt_t.squeeze(0).cpu().numpy().astype(np.float32)

    pred_np = pred.squeeze(0).cpu().numpy().astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.input))[0]
    npy_path = os.path.join(args.out_dir, f"{stem}_{args.mode}_raw4.npy")
    png_path = os.path.join(args.out_dir, f"{stem}_{args.mode}_preview.png")

    np.save(npy_path, pred_np)
    cv2.imwrite(
        png_path,
        cv2.cvtColor(rggb_to_preview_rgb(pred_np, gamma=2.2, flip=gt_flip), cv2.COLOR_RGB2BGR),
    )

    print(f"Đã lưu RAW (4 kênh RGGB): {npy_path} | shape={pred_np.shape}")
    print(f"Đã lưu ảnh preview:       {png_path}")

    if gt_np is not None:
        cmp_path = os.path.join(args.out_dir, f"{stem}_{args.mode}_compare.png")
        save_compare_image(q_jpg, pred_np, gt_np, cmp_path, flip=gt_flip)
        print(f"Đã lưu ảnh so sánh GT:    {cmp_path}")


if __name__ == "__main__":
    main()
