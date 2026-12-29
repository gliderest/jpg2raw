import argparse
import os
import shutil
import struct
import cv2
import numpy as np
import rawpy
import torch
import torch.nn.functional as F

from models.wavelet_restormer import WaveletRestormerInverseISP
from models.personalization import ISPPriorEncoder, ISPPriorEncoderV2
from models.wavelet_restormer_phys import WaveletRestormerPhysInverseISP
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


def read_dng_tags(raw_path: str) -> dict:
    tags = {}
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    wanted = {
        271, 272, 274,
        50708, 50721, 50722, 50727, 50728, 50730, 50734,
        50778, 50779, 50932, 50936, 50964, 50965,
    }
    raw_copy_tags = {700, 50731, 50732, 50739, 50941, 50942, 50981, 50982}

    try:
        with open(raw_path, "rb") as f:
            data = f.read()
        if data[:2] == b"II":
            endian = "<"
        elif data[:2] == b"MM":
            endian = ">"
        else:
            return tags

        magic, ifd_offset = struct.unpack(endian + "HI", data[2:8])
        if magic != 42:
            return tags

        num_entries = struct.unpack(endian + "H", data[ifd_offset:ifd_offset + 2])[0]
        base = ifd_offset + 2
        for i in range(num_entries):
            pos = base + i * 12
            tag, t_id, count = struct.unpack(endian + "HHI", data[pos:pos + 8])
            if (tag not in wanted and tag not in raw_copy_tags) or t_id not in type_sizes:
                continue
            byte_len = count * type_sizes[t_id]
            val_bytes = data[pos + 8:pos + 12] if byte_len <= 4 else None
            if val_bytes is None:
                val_off = struct.unpack(endian + "I", data[pos + 8:pos + 12])[0]
                val_bytes = data[val_off:val_off + byte_len]

            if tag in raw_copy_tags:
                tags[tag] = (t_id, count, val_bytes[:byte_len])
            elif t_id == 2:
                tags[tag] = val_bytes[:byte_len]
            elif t_id == 3:
                tags[tag] = struct.unpack(endian + f"{count}H", val_bytes[:byte_len])
            elif t_id == 5:
                vals = struct.unpack(endian + f"{count * 2}I", val_bytes[:byte_len])
                tags[tag] = [(vals[j], vals[j + 1]) for j in range(0, len(vals), 2)]
            elif t_id == 10:
                vals = struct.unpack(endian + f"{count * 2}i", val_bytes[:byte_len])
                tags[tag] = [(vals[j], vals[j + 1]) for j in range(0, len(vals), 2)]
    except Exception:
        pass
    return tags


def align_jpg_to_raw(rgb: np.ndarray, rh: int, rw: int, orientation: int) -> np.ndarray:
    if (rgb.shape[0] > rgb.shape[1]) != (rh > rw):
        if orientation == 8:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 6:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif orientation == 3:
        rgb = cv2.rotate(rgb, cv2.ROTATE_180)
    return rgb


def get_wb_gains(meta: dict):
    asn = meta["as_shot_neutral"]
    g_n = asn[1][0] / max(asn[1][1], 1)
    r_n = asn[0][0] / max(asn[0][1], 1)
    b_n = asn[2][0] / max(asn[2][1], 1)
    r_gain = float(g_n / max(r_n, 1e-6))
    b_gain = float(g_n / max(b_n, 1e-6))
    return r_gain, b_gain


def load_full_pair(jpg_path: str, raw_path: str):
    bgr = cv2.imread(jpg_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    orig_tags = read_dng_tags(raw_path)

    with rawpy.imread(raw_path) as raw:
        raw_img = raw.raw_image_visible.astype(np.float32)
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
        sensor_max = max(white, 4095.0 if white <= 4095 else (16383.0 if white <= 16383 else 65535.0))
        pattern = raw.raw_pattern.copy()
        wb = raw.camera_whitebalance[:3]
        raw_norm = np.clip((raw_img - black) / max(sensor_max - black, 1.0), 0.0, 1.0)

        flip_to_orient = {0: 1, 3: 3, 5: 8, 6: 6}
        fallback_orient = flip_to_orient.get(int(raw.sizes.flip), 1)
        cm_fallback = raw.rgb_xyz_matrix[:3, :3].copy()
        if np.allclose(cm_fallback, 0):
            cm_fallback = np.eye(3, dtype=np.float32)

    orientation = int(orig_tags[274][0]) if 274 in orig_tags else fallback_orient

    rh = (raw_norm.shape[0] // 16) * 16
    rw = (raw_norm.shape[1] // 16) * 16
    raw_norm = raw_norm[:rh, :rw]
    rgb = align_jpg_to_raw(rgb, rh, rw, orientation)
    if rgb.shape[0] != rh or rgb.shape[1] != rw:
        rgb = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)

    c = {
        int(pattern[0, 0]): raw_norm[0::2, 0::2],
        int(pattern[0, 1]): raw_norm[0::2, 1::2],
        int(pattern[1, 0]): raw_norm[1::2, 0::2],
        int(pattern[1, 1]): raw_norm[1::2, 1::2],
    }
    packed = np.stack([c[0], c[1], c[3], c[2]], axis=0).astype(np.float32)

    if 50721 in orig_tags and len(orig_tags[50721]) == 9:
        color_matrix1 = orig_tags[50721]
    else:
        color_matrix1 = [(int(round(float(v) * 10000)), 10000) for v in cm_fallback.reshape(-1)]

    if 50728 in orig_tags and len(orig_tags[50728]) == 3:
        as_shot_neutral = orig_tags[50728]
    else:
        g_wb = float(wb[1]) if wb[1] > 0 else 1.0
        as_shot_neutral = [
            (int(round(g_wb * 10000)), int(round(max(float(wb[0]), 1e-4) * 10000))),
            (10000, 10000),
            (int(round(g_wb * 10000)), int(round(max(float(wb[2]), 1e-4) * 10000))),
        ]

    calib1 = int(orig_tags[50778][0]) if 50778 in orig_tags else 21
    color_matrix2 = orig_tags.get(50722)
    calib2 = int(orig_tags[50779][0]) if 50779 in orig_tags else None

    jpg_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    raw_t = torch.from_numpy(packed).contiguous()
    meta = {
        "black": black,
        "white": white,
        "sensor_max": sensor_max,
        "pattern": pattern,
        "width": rw,
        "height": rh,
        "orientation": orientation,
        "color_matrix1": color_matrix1,
        "color_matrix2": color_matrix2,
        "as_shot_neutral": as_shot_neutral,
        "calib1": calib1,
        "calib2": calib2,
        "make": orig_tags.get(271),
        "model": orig_tags.get(272),
        "unique_camera_model": orig_tags.get(50708),
        "analog_balance": orig_tags.get(50727),
        "baseline_exposure": orig_tags.get(50730),
        "linear_response_limit": orig_tags.get(50734),
        "profile_calib_sig": orig_tags.get(50932),
        "profile_name": orig_tags.get(50936),
        "forward_matrix1": orig_tags.get(50964),
        "forward_matrix2": orig_tags.get(50965),
        "extra_tags": {t: orig_tags[t] for t in (700, 50731, 50732, 50739, 50941, 50942, 50981, 50982) if t in orig_tags},
    }
    return jpg_t, raw_t, meta


def unpack_to_bayer(packed: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    h2, w2 = packed.shape[1], packed.shape[2]
    bayer = np.zeros((h2 * 2, w2 * 2), dtype=np.float32)
    channel_map = {0: packed[0], 1: packed[1], 3: packed[2], 2: packed[3]}
    bayer[0::2, 0::2] = channel_map[int(pattern[0, 0])]
    bayer[0::2, 1::2] = channel_map[int(pattern[0, 1])]
    bayer[1::2, 0::2] = channel_map[int(pattern[1, 0])]
    bayer[1::2, 1::2] = channel_map[int(pattern[1, 1])]
    return bayer


def pattern_to_dng_cfa(pattern: np.ndarray) -> bytes:
    mapping = {0: 0, 1: 1, 2: 2, 3: 1}
    return bytes(mapping[int(x)] for x in pattern.reshape(-1))


def save_dng(bayer_norm: np.ndarray, meta: dict, out_path: str, cam_name: str):
    black = meta["black"]
    white = meta["white"]
    sensor_max = meta.get("sensor_max", white)
    bayer_u16 = np.clip(bayer_norm * (sensor_max - black) + black, 0, 65535).astype("<u2")
    h, w = bayer_u16.shape
    pixel_bytes = bayer_u16.tobytes()

    make_bytes = meta["make"] if meta.get("make") else (cam_name.split("_")[0] + "\x00").encode("ascii")
    model_bytes = meta["model"] if meta.get("model") else (cam_name + "\x00").encode("ascii")
    unique_model_bytes = meta["unique_camera_model"] if meta.get("unique_camera_model") else model_bytes

    entries = [
        (254, 4, 1, struct.pack("<I", 0)),
        (256, 4, 1, struct.pack("<I", w)),
        (257, 4, 1, struct.pack("<I", h)),
        (258, 3, 1, struct.pack("<HH", 16, 0)),
        (259, 3, 1, struct.pack("<HH", 1, 0)),
        (262, 3, 1, struct.pack("<HH", 32803, 0)),
        (271, 2, len(make_bytes), make_bytes),
        (272, 2, len(model_bytes), model_bytes),
        (273, 4, 1, None),
        (274, 3, 1, struct.pack("<HH", int(meta["orientation"]), 0)),
        (277, 3, 1, struct.pack("<HH", 1, 0)),
        (278, 4, 1, struct.pack("<I", h)),
        (279, 4, 1, struct.pack("<I", len(pixel_bytes))),
        (284, 3, 1, struct.pack("<HH", 1, 0)),
        (33421, 3, 2, struct.pack("<HH", 2, 2)),
        (33422, 1, 4, pattern_to_dng_cfa(meta["pattern"])),
        (50706, 1, 4, bytes([1, 4, 0, 0])),
        (50707, 1, 4, bytes([1, 1, 0, 0])),
        (50708, 2, len(unique_model_bytes), unique_model_bytes),
        (50714, 3, 1, struct.pack("<HH", int(round(black)), 0)),
        (50717, 4, 1, struct.pack("<I", int(round(white)))),
        (50721, 10, 9, b"".join(struct.pack("<ii", n, d) for n, d in meta["color_matrix1"])),
        (50728, 5, 3, b"".join(struct.pack("<II", n, d) for n, d in meta["as_shot_neutral"])),
        (50778, 3, 1, struct.pack("<HH", int(meta["calib1"]), 0)),
    ]
    if meta["color_matrix2"] is not None and len(meta["color_matrix2"]) == 9:
        entries.append((50722, 10, 9, b"".join(struct.pack("<ii", n, d) for n, d in meta["color_matrix2"])))
    if meta.get("analog_balance") is not None and len(meta["analog_balance"]) == 3:
        entries.append((50727, 5, 3, b"".join(struct.pack("<II", n, d) for n, d in meta["analog_balance"])))
    if meta.get("baseline_exposure") is not None and len(meta["baseline_exposure"]) == 1:
        n, d = meta["baseline_exposure"][0]
        entries.append((50730, 10, 1, struct.pack("<ii", n, d)))
    if meta.get("linear_response_limit") is not None and len(meta["linear_response_limit"]) == 1:
        n, d = meta["linear_response_limit"][0]
        entries.append((50734, 5, 1, struct.pack("<II", n, d)))
    if meta["calib2"] is not None:
        entries.append((50779, 3, 1, struct.pack("<HH", int(meta["calib2"]), 0)))
    if meta.get("profile_calib_sig"):
        b_val = meta["profile_calib_sig"]
        entries.append((50932, 2, len(b_val), b_val))
    if meta.get("profile_name"):
        b_val = meta["profile_name"]
        entries.append((50936, 2, len(b_val), b_val))
    if meta.get("forward_matrix1") is not None and len(meta["forward_matrix1"]) == 9:
        entries.append((50964, 10, 9, b"".join(struct.pack("<ii", n, d) for n, d in meta["forward_matrix1"])))
    if meta.get("forward_matrix2") is not None and len(meta["forward_matrix2"]) == 9:
        entries.append((50965, 10, 9, b"".join(struct.pack("<ii", n, d) for n, d in meta["forward_matrix2"])))
    for tag, (t_id, count, raw_val) in meta.get("extra_tags", {}).items():
        entries.append((tag, t_id, count, raw_val))
    entries.sort(key=lambda x: x[0])

    ifd_offset = 8
    ifd_size = 2 + 12 * len(entries) + 4
    extra_data = bytearray()
    extra_base = ifd_offset + ifd_size

    temp_offsets = {}
    for tag, t_id, count, val in entries:
        if val is not None and len(val) > 4:
            temp_offsets[tag] = extra_base + len(extra_data)
            extra_data.extend(val)
            if len(val) % 2 == 1:
                extra_data.append(0)
    strip_offset = extra_base + len(extra_data)

    ifd = bytearray(struct.pack("<H", len(entries)))
    for tag, t_id, count, val in entries:
        if tag == 273:
            field = struct.pack("<I", strip_offset)
        elif tag in temp_offsets:
            field = struct.pack("<I", temp_offsets[tag])
        else:
            field = val.ljust(4, b"\x00")
        ifd.extend(struct.pack("<HHI", tag, t_id, count) + field)
    ifd.extend(struct.pack("<I", 0))

    with open(out_path, "wb") as f:
        f.write(b"II" + struct.pack("<HI", 42, ifd_offset))
        f.write(ifd)
        f.write(extra_data)
        f.write(pixel_bytes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=str, default="LEICA_D_LUX_3")
    parser.add_argument("--ckpt", type=str, default="checkpoints/sota_wavelet_v3_1_wb/best_angle.pt")
    parser.add_argument("--arch", type=str, choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--k_shot", type=int, default=3)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--use_global_gain", action="store_true")
    parser.add_argument("--floor_pct", type=float, default=0.0)
    parser.add_argument("--no_wb_norm", action="store_true")
    parser.add_argument("--out_dir", type=str, default="outputs_dng_v3_1")
    args = parser.parse_args()

    use_wb_norm = not args.no_wb_norm
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    enc = (
        ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
        if args.arch in ("v2", "v3")
        else ISPPriorEncoder(cam_dim=128).to(device)
    )
    ckpt = torch.load(args.ckpt, map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    if any(k.startswith("phys_prior.") for k in ckpt["model"].keys()):
        model = WaveletRestormerPhysInverseISP(dim=48, cam_dim=128).to(device)
    else:
        model = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    model.load_state_dict(ckpt["model"])
    enc.eval()
    model.eval()

    jpg_dir = os.path.join("dataset_root", args.cam, "jpg")
    raw_dir = os.path.join("dataset_root", args.cam, "raw")
    raw_files = sorted(os.listdir(raw_dir))

    pairs = []
    for rf in raw_files:
        stem = os.path.splitext(rf)[0]
        jp = os.path.join(jpg_dir, stem + ".jpg")
        rp = os.path.join(raw_dir, rf)
        if os.path.exists(jp) and os.path.exists(rp):
            pairs.append((stem, jp, rp))

    sup_jpg, sup_raw = [], []
    for _, jp, rp in pairs[:args.k_shot]:
        j, r, s_meta = load_full_pair(jp, rp)
        if use_wb_norm:
            sr_gain, sb_gain = get_wb_gains(s_meta)
            r = r.clone()
            r[0] = r[0] * sr_gain
            r[3] = r[3] * sb_gain

        j = F.interpolate(j.unsqueeze(0), size=(256, 256), mode="area").squeeze(0)
        r = F.interpolate(r.unsqueeze(0), size=(128, 128), mode="area").squeeze(0)
        sup_jpg.append(j)
        sup_raw.append(r)
    sup_jpg_t = torch.stack(sup_jpg).unsqueeze(0).to(device)
    sup_raw_t = torch.stack(sup_raw).unsqueeze(0).to(device)

    with torch.no_grad():
        if args.arch == "v3":
            sup_exif = compute_support_exif(sup_jpg_t, sup_raw_t)
            z_cam = enc(sup_jpg_t, sup_raw_t, sup_exif)
        elif args.arch == "v2":
            z_cam = enc(sup_jpg_t, sup_raw_t, torch.zeros((1, args.k_shot, 3), device=device))
        else:
            z_cam = enc(sup_jpg_t, sup_raw_t)

        global_gain = 1.0
        if args.use_global_gain:
            sup_in = sup_jpg_t.squeeze(0)
            sup_pred = model(sup_in, cam_embed=z_cam.expand(sup_in.size(0), -1))
            sup_raw_rs = F.interpolate(sup_raw_t.squeeze(0), size=sup_pred.shape[-2:], mode="area")
            global_gain = float((sup_raw_rs.mean() / (sup_pred.mean() + 1e-6)).clamp(0.5, 3.0).item())
            print(f"Support global_gain: {global_gain:.3f}")

        for stem, jp, rp in pairs[args.k_shot:args.k_shot + args.num_samples]:
            j, r, meta = load_full_pair(jp, rp)
            pred_t = model(j.unsqueeze(0).to(device), cam_embed=z_cam)
            pred_t = pred_t * global_gain  # không clamp sớm tại đây
            pred = pred_t.squeeze(0).cpu().numpy()

            if use_wb_norm:
                r_gain, b_gain = get_wb_gains(meta)
                pred[0] = pred[0] / r_gain
                pred[3] = pred[3] / b_gain
            pred = np.clip(pred, 0.0, 1.0)

            # Kéo mượt lõi đèn (nơi JPG gốc cháy trắng cả 3 kênh) lên sát 1.0
            jpg_np = j.numpy()
            jpg_min = jpg_np.min(axis=0)  # (H, W)
            jpg_min_half = cv2.resize(jpg_min, (pred.shape[2], pred.shape[1]), interpolation=cv2.INTER_AREA)
            hl_alpha = np.clip((jpg_min_half - 0.95) / 0.05, 0.0, 1.0) ** 1.5
            pred = pred * (1.0 - hl_alpha) + 1.0 * hl_alpha

            if args.floor_pct > 0.0:
                for idx in range(4):
                    floor = float(np.percentile(pred[idx], args.floor_pct))
                    pred[idx] = np.clip((pred[idx] - floor) / max(1.0 - floor, 1e-6), 0.0, 1.0)

            r_np = r.numpy()
            for idx, name in enumerate(["R", "G1", "G2", "B"]):
                print(f"  {name}: gt={r_np[idx].mean():.4f} | pred={pred[idx].mean():.4f} | ratio={r_np[idx].mean()/(pred[idx].mean()+1e-6):.3f}")
            for idx, name in enumerate(["R", "G1", "G2", "B"]):
                print(f"    p1: gt={np.percentile(r_np[idx], 1):.4f} | pred={np.percentile(pred[idx], 1):.4f}")

            p_rgb = np.stack([pred[0], 0.5 * (pred[1] + pred[2]), pred[3]], axis=0)
            g_rgb = np.stack([r_np[0], 0.5 * (r_np[1] + r_np[2]), r_np[3]], axis=0)
            mask = g_rgb.mean(axis=0) > 0.005
            dot = (p_rgb * g_rgb).sum(axis=0)
            denom = np.linalg.norm(p_rgb, axis=0) * np.linalg.norm(g_rgb, axis=0) + 1e-6
            ang = np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0)))[mask].mean()
            print(f"  => Angle Err (R,G,B): {ang:.2f}°")

            pred_eval_t = torch.from_numpy(pred).float().unsqueeze(0).to(device)
            gt_eval_t = torch.from_numpy(r_np).float().unsqueeze(0).to(device)
            metrics = evaluate_batch(pred_eval_t, gt_eval_t)
            print(
                f"  => [eval/metrics] PSNR: {metrics['psnr']:.2f} dB | "
                f"Log-PSNR: {metrics['log_psnr']:.2f} dB | "
                f"Angle Err: {metrics['angle_err']:.2f}°"
            )


            g_avg = 0.5 * (pred[1] + pred[2])
            pred[1] = g_avg
            pred[2] = g_avg

            pred_bayer = unpack_to_bayer(pred, meta["pattern"])
            gt_bayer = unpack_to_bayer(r_np, meta["pattern"])

            jpg_ext = os.path.splitext(jp)[1]
            orig_ext = os.path.splitext(rp)[1]

            jpg_out = os.path.join(args.out_dir, f"{args.cam}_{stem}_input{jpg_ext}")
            orig_out = os.path.join(args.out_dir, f"{args.cam}_{stem}_orig{orig_ext}")
            gt_out = os.path.join(args.out_dir, f"{args.cam}_{stem}_gt.dng")
            pred_out = os.path.join(args.out_dir, f"{args.cam}_{stem}_pred.dng")

            shutil.copy2(jp, jpg_out)
            shutil.copy2(rp, orig_out)
            save_dng(gt_bayer, meta, gt_out, args.cam)
            save_dng(pred_bayer, meta, pred_out, args.cam)

            for idx, name in enumerate(["R", "G1", "G2", "B"]):
                print(f"    p99.9 {name}: gt={np.percentile(r_np[idx], 99.9):.4f} | pred={np.percentile(pred[idx], 99.9):.4f}")

            print(f"Saved 4 full-res files ({meta['width']}x{meta['height']}) for {stem}")


if __name__ == "__main__":
    main()
