import os
import cv2
import rawpy
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "outputs_dng_v3_4"
OUT_DIR = "figures"

SCENES = [
    "LEICA_D_LUX_3_a0278-Ja_Pe-11",
    "LEICA_D_LUX_3_a0295-Ja_Pe-57",
    "LEICA_D_LUX_3_a0320-Ja_Pe-13",
]


def load_jpeg_luminance(path):
    img = cv2.imread(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def apply_flip(arr, flip):
    if flip == 3:
        return np.rot90(arr, 2)
    if flip == 5:
        return np.rot90(arr, 1)
    if flip == 6:
        return np.rot90(arr, -1)
    return arr


def load_dng_luminance(dng_path):
    with rawpy.imread(dng_path) as raw:
        arr = raw.raw_image_visible.astype(np.float32)
        bl = np.array(raw.black_level_per_channel, dtype=np.float32)
        wl = float(raw.white_level)
        flip = raw.sizes.flip

        h, w = arr.shape
        h, w = h - (h % 2), w - (w % 2)
        arr = arr[:h, :w]

        r = (arr[0::2, 0::2] - bl[0]) / max(wl - bl[0], 1.0)
        g1 = (arr[0::2, 1::2] - bl[1]) / max(wl - bl[1], 1.0)
        g2 = (arr[1::2, 0::2] - bl[2]) / max(wl - bl[2], 1.0)
        b = (arr[1::2, 1::2] - bl[3]) / max(wl - bl[3], 1.0)
        g = 0.5 * (g1 + g2)

        lum = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, None)
        return apply_flip(lum, flip)


def make_log_lum_heatmap(prefix, cmap="turbo"):
    jpg_path = os.path.join(DATA_DIR, f"{prefix}_input.jpg")
    pred_path = os.path.join(DATA_DIR, f"{prefix}_pred.dng")
    gt_path = os.path.join(DATA_DIR, f"{prefix}_gt.dng")

    lum_jpg = load_jpeg_luminance(jpg_path)
    lum_pred = load_dng_luminance(pred_path)
    lum_gt = load_dng_luminance(gt_path)

    h, w = lum_gt.shape
    lum_jpg = cv2.resize(lum_jpg, (w, h), interpolation=cv2.INTER_AREA)

    eps = 1e-3
    maps = [np.log10(lum_jpg + eps), np.log10(lum_pred + eps), np.log10(lum_gt + eps)]
    vmin, vmax = -3.0, float(np.max(maps[2]))

    col_w = 3.0
    fig_h = col_w * (h / w) + 0.45
    fig, axes = plt.subplots(1, 3, figsize=(col_w * 3 + 0.8, fig_h))

    titles = ["Input JPEG", "WaveStorm (Ours)", "Ground Truth"]
    for ax, m, title in zip(axes, maps, titles):
        im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=12, fontweight="normal", pad=5)
        ax.axis("off")

    plt.subplots_adjust(wspace=0.04, right=0.90)
    cax = fig.add_axes([0.915, 0.12, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"$\log_{10}(\mathrm{Luminance})$", fontsize=9)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{prefix}_log_lum_heatmap.pdf")
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    for prefix in SCENES:
        make_log_lum_heatmap(prefix, cmap="turbo")
