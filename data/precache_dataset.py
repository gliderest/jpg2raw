import os
import json
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
import rawpy
from tqdm import tqdm


def read_dng_orientation_and_wb(raw_path: str):
    orientation = None
    as_shot_neutral = None
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    try:
        with open(raw_path, "rb") as f:
            data = f.read()
        endian = "<" if data[:2] == b"II" else (">" if data[:2] == b"MM" else None)
        if endian is None:
            return orientation, as_shot_neutral
        magic, ifd_offset = struct.unpack(endian + "HI", data[2:8])
        if magic != 42:
            return orientation, as_shot_neutral
        num_entries = struct.unpack(endian + "H", data[ifd_offset:ifd_offset + 2])[0]
        base = ifd_offset + 2
        for i in range(num_entries):
            pos = base + i * 12
            tag, t_id, count = struct.unpack(endian + "HHI", data[pos:pos + 8])
            if tag not in (274, 50728) or t_id not in type_sizes:
                continue
            byte_len = count * type_sizes[t_id]
            val_bytes = data[pos + 8:pos + 12] if byte_len <= 4 else None
            if val_bytes is None:
                val_off = struct.unpack(endian + "I", data[pos + 8:pos + 12])[0]
                val_bytes = data[val_off:val_off + byte_len]
            if tag == 274 and t_id == 3:
                orientation = int(struct.unpack(endian + "H", val_bytes[:2])[0])
            elif tag == 50728 and t_id == 5 and count == 3:
                vals = struct.unpack(endian + "6I", val_bytes[:24])
                as_shot_neutral = [vals[j] / max(vals[j + 1], 1) for j in range(0, 6, 2)]
    except Exception:
        pass
    return orientation, as_shot_neutral


def align_jpg_to_raw(rgb: np.ndarray, rh: int, rw: int, orientation: int) -> np.ndarray:
    if (rgb.shape[0] > rgb.shape[1]) != (rh > rw):
        if orientation == 8:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 6:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif orientation == 3:
        rgb = cv2.rotate(rgb, cv2.ROTATE_180)
    return rgb


def process_one(args):
    jpg_path, raw_path, out_stem = args
    os.makedirs(os.path.dirname(out_stem), exist_ok=True)
    if (
        os.path.exists(out_stem + "_jpg.npy")
        and os.path.exists(out_stem + "_raw.npy")
        and os.path.exists(out_stem + "_meta.json")
    ):
        return True

    bgr = cv2.imread(jpg_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        return False
    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    tag_orient, tag_asn = read_dng_orientation_and_wb(raw_path)

    with rawpy.imread(raw_path) as raw:
        raw_img = raw.raw_image_visible.astype(np.uint16)
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
        sensor_max = max(white, 4095.0 if white <= 4095 else (16383.0 if white <= 16383 else 65535.0))
        pattern = raw.raw_pattern.copy()
        wb = raw.camera_whitebalance[:3]
        flip_to_orient = {0: 1, 3: 3, 5: 8, 6: 6}
        orientation = tag_orient if tag_orient is not None else flip_to_orient.get(int(raw.sizes.flip), 1)

    rh = (raw_img.shape[0] // 16) * 16
    rw = (raw_img.shape[1] // 16) * 16
    raw_img = raw_img[:rh, :rw]
    rgb_u8 = align_jpg_to_raw(rgb_u8, rh, rw, orientation)
    if rgb_u8.shape[0] != rh or rgb_u8.shape[1] != rw:
        rgb_u8 = cv2.resize(rgb_u8, (rw, rh), interpolation=cv2.INTER_AREA)

    c = {
        int(pattern[0, 0]): raw_img[0::2, 0::2],
        int(pattern[0, 1]): raw_img[0::2, 1::2],
        int(pattern[1, 0]): raw_img[1::2, 0::2],
        int(pattern[1, 1]): raw_img[1::2, 1::2],
    }
    packed = np.stack([c[0], c[1], c[3], c[2]], axis=0).astype(np.uint16)
    jpg_chw = np.transpose(rgb_u8, (2, 0, 1)).astype(np.uint8)

    if tag_asn is not None and tag_asn[1] > 0:
        r_gain = float(tag_asn[1] / max(tag_asn[0], 1e-6))
        b_gain = float(tag_asn[1] / max(tag_asn[2], 1e-6))
    else:
        g_wb = float(wb[1]) if wb[1] > 0 else 1.0
        r_gain = float(wb[0] / g_wb)
        b_gain = float(wb[2] / g_wb)

    np.save(out_stem + "_jpg.npy", jpg_chw)
    np.save(out_stem + "_raw.npy", packed)
    with open(out_stem + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "black": black,
                "white": white,
                "sensor_max": sensor_max,
                "orientation": orientation,
                "r_gain": r_gain,
                "b_gain": b_gain,
                "height": rh,
                "width": rw,
            },
            f,
        )
    return True


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_root = os.path.join(root_dir, "dataset_root")
    dst_root = os.path.join(root_dir, "dataset_cache")
    tasks = []
    for cam in sorted(os.listdir(src_root)):
        jpg_dir = os.path.join(src_root, cam, "jpg")
        raw_dir = os.path.join(src_root, cam, "raw")
        if not (os.path.isdir(jpg_dir) and os.path.isdir(raw_dir)):
            continue
        for rf in sorted(os.listdir(raw_dir)):
            stem = os.path.splitext(rf)[0]
            jp = os.path.join(jpg_dir, stem + ".jpg")
            rp = os.path.join(raw_dir, rf)
            if os.path.exists(jp) and os.path.exists(rp):
                tasks.append((jp, rp, os.path.join(dst_root, cam, stem)))

    print(f"Caching {len(tasks)} pairs (lossless uint8/uint16) -> {dst_root}")
    ok = 0
    with ProcessPoolExecutor(max_workers=max((os.cpu_count() or 4) - 1, 1)) as ex:
        futures = [ex.submit(process_one, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            if fut.result():
                ok += 1
    print(f"Done: {ok}/{len(tasks)} pairs cached.")


if __name__ == "__main__":
    main()
