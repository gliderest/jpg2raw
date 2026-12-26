import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import exifread
import rawpy
import requests
from tqdm import tqdm

BASE_URL = "https://data.csail.mit.edu/graphics/fivek/img/dng/"
LIST_URLS = [
    "https://data.csail.mit.edu/graphics/fivek/filesAdobe.txt",
    "https://data.csail.mit.edu/graphics/fivek/",
]
DOWNLOAD_DIR = Path("downloads/fivek_raw")
OUT_ROOT = Path("dataset_root")

MAX_DOWNLOAD_IMAGES = 1000   # Đổi lên 5000 nếu muốn tải toàn bộ
NUM_WORKERS = 6
MIN_IMAGES_PER_CAM = 15
MAX_IMAGES_PER_CAM = 200
JPEG_QUALITY = 92


def get_dng_filenames(max_images: int = 150) -> list[str]:
    for url in LIST_URLS:
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                continue
            # Bắt cả dạng "a0001-jmac_DSC1459.dng" trong HTML lẫn dạng basename "a0001-jmac_DSC1459" trong txt
            dng_matches = re.findall(r"(a\d{4}-[A-Za-z0-9_\-]+\.dng)", r.text, flags=re.IGNORECASE)
            if not dng_matches:
                raw_lines = [line.strip() for line in r.text.splitlines() if line.strip().startswith("a")]
                dng_matches = [f"{line}.dng" if not line.lower().endswith(".dng") else line for line in raw_lines]

            if dng_matches:
                return sorted(set(dng_matches))[:max_images]
        except Exception:
            continue
    raise RuntimeError("Không lấy được danh sách file từ MIT.")


def download_dng_files(out_dir: Path, max_images: int = 150):
    dng_names = get_dng_filenames(max_images)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Lấy được {len(dng_names)} tên file (vd: {dng_names[0]}). Bắt đầu tải...")

    def _fetch(name: str):
        dst = out_dir / name
        if dst.exists() and dst.stat().st_size > 0:
            return
        try:
            with requests.get(BASE_URL + name, stream=True, timeout=60) as resp:
                if resp.status_code == 200:
                    with open(dst, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
        except Exception as e:
            print(f"Lỗi tải {name}: {e}")

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        list(tqdm(ex.map(_fetch, dng_names), total=len(dng_names), desc="Downloading DNG"))


def get_camera_name(dng_path: str) -> str:
    with open(dng_path, "rb") as f:
        tags = exifread.process_file(f, details=False, stop_tag="Image Model")
    make = str(tags.get("Image Make", "Unknown")).strip()
    model = str(tags.get("Image Model", "Unknown")).strip()
    cam_name = model if model.lower().startswith(make.lower()) else f"{make}_{model}"
    for ch in [" ", "/", "\\", ":", "*", "?", '"', "<", ">", "|", "-"]:
        cam_name = cam_name.replace(ch, "_")
    return "_".join(filter(None, cam_name.split("_")))


def render_dng_to_jpg(dng_path: str, jpg_out_path: str, quality: int = 92):
    with rawpy.imread(dng_path) as raw:
        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(jpg_out_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def main():
    download_dng_files(DOWNLOAD_DIR, max_images=MAX_DOWNLOAD_IMAGES)

    dng_files = list(DOWNLOAD_DIR.rglob("*.dng"))
    print(f"\nTìm thấy {len(dng_files)} file .dng. Đang phân loại theo EXIF...")

    cam_map = {}
    for p in tqdm(dng_files, desc="Scanning EXIF"):
        try:
            cam = get_camera_name(str(p))
            cam_map.setdefault(cam, []).append(p)
        except Exception:
            continue

    print("\n--- Thống kê các dòng máy ---")
    counts = Counter({k: len(v) for k, v in cam_map.items()})
    for cam, cnt in counts.most_common(15):
        print(f"  {cam:30s}: {cnt} ảnh")

    for cam, files in cam_map.items():
        if len(files) < MIN_IMAGES_PER_CAM:
            continue
        selected = files[:MAX_IMAGES_PER_CAM]
        raw_dir = OUT_ROOT / cam / "raw"
        jpg_dir = OUT_ROOT / cam / "jpg"
        raw_dir.mkdir(parents=True, exist_ok=True)
        jpg_dir.mkdir(parents=True, exist_ok=True)

        for p in tqdm(selected, desc=f"Processing {cam}"):
            dst_raw = raw_dir / p.name
            dst_jpg = jpg_dir / f"{p.stem}.jpg"
            if not dst_raw.exists():
                shutil.copy2(str(p), str(dst_raw))
            if not dst_jpg.exists():
                try:
                    render_dng_to_jpg(str(dst_raw), str(dst_jpg), quality=JPEG_QUALITY)
                except Exception as e:
                    print(f"Lỗi render {p.name}: {e}")

    print(f"\nHoàn tất! Kiểm tra các thư mục máy ảnh trong '{OUT_ROOT}/'.")


if __name__ == "__main__":
    main()
