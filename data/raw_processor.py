import rawpy
import numpy as np
import torch
import cv2


def _read_raw_and_meta(raw_path: str, normalize_wb: bool = True):
    with rawpy.imread(raw_path) as raw:
        raw_img = raw.raw_image_visible.astype(np.float32)
        black_level = float(np.mean(raw.black_level_per_channel))
        white_level = float(raw.white_level)
        sensor_max = max(
            white_level,
            4095.0 if white_level <= 4095 else (16383.0 if white_level <= 16383 else 65535.0),
        )
        pattern = raw.raw_pattern.copy()
        flip = int(raw.sizes.flip)
        wb = raw.camera_whitebalance[:3]

    raw_norm = np.clip((raw_img - black_level) / max(sensor_max - black_level, 1.0), 0.0, 1.0)
    H, W = (raw_norm.shape[0] // 2) * 2, (raw_norm.shape[1] // 2) * 2
    raw_norm = raw_norm[:H, :W]

    c = {
        int(pattern[0, 0]): raw_norm[0::2, 0::2],
        int(pattern[0, 1]): raw_norm[0::2, 1::2],
        int(pattern[1, 0]): raw_norm[1::2, 0::2],
        int(pattern[1, 1]): raw_norm[1::2, 1::2],
    }
    rggb = np.stack([c[0], c[1], c[3], c[2]], axis=0).astype(np.float32)

    g_wb = float(wb[1]) if wb[1] > 0 else 1.0
    r_gain = float(wb[0] / g_wb) if wb[0] > 0 else 1.0
    b_gain = float(wb[2] / g_wb) if wb[2] > 0 else 1.0

    if normalize_wb:
        rggb[0] = rggb[0] * r_gain
        rggb[3] = rggb[3] * b_gain

    return rggb, flip, (r_gain, b_gain)


def process_raw_to_rggb(raw_path: str, normalize_wb: bool = True) -> torch.Tensor:
    rggb, _, _ = _read_raw_and_meta(raw_path, normalize_wb=normalize_wb)
    return torch.from_numpy(rggb).float()


def load_paired_sample(
    jpg_path: str,
    raw_path: str,
    patch_size: int = 256,
    normalize_wb: bool = True,
):
    rggb_np, flip, _ = _read_raw_and_meta(raw_path, normalize_wb=normalize_wb)
    rggb = torch.from_numpy(rggb_np).float()

    jpg = cv2.imread(jpg_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    jpg = cv2.cvtColor(jpg, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    _, h_raw, w_raw = rggb.shape
    if (jpg.shape[0] > jpg.shape[1]) != (h_raw > w_raw):
        if flip == 5:
            jpg = cv2.rotate(jpg, cv2.ROTATE_90_CLOCKWISE)
        elif flip == 6:
            jpg = cv2.rotate(jpg, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif flip == 3:
        jpg = cv2.rotate(jpg, cv2.ROTATE_180)

    jpg = cv2.resize(jpg, (w_raw * 2, h_raw * 2), interpolation=cv2.INTER_AREA)
    jpg_tensor = torch.from_numpy(jpg).permute(2, 0, 1).float()

    p_raw = patch_size // 2
    top = np.random.randint(0, h_raw - p_raw + 1)
    left = np.random.randint(0, w_raw - p_raw + 1)

    raw_patch = rggb[:, top:top + p_raw, left:left + p_raw]
    jpg_patch = jpg_tensor[:, top * 2:(top + p_raw) * 2, left * 2:(left + p_raw) * 2]

    return jpg_patch, raw_patch
