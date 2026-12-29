import os
import cv2
import rawpy
import imageio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec

DATA_DIR = "outputs_dng_v3_4"
OUT_DIR = "figures"
PNG_DIR = os.path.join(OUT_DIR, "converted_png")

SCENES = [
    {
        "prefix": "LEICA_D_LUX_3_a0278-Ja_Pe-11",
        "rois": [
            (0.28, 0.25, 0.12, 0.15, "#ff2a2a"),
            (0.55, 0.55, 0.12, 0.15, "#ffcc00"),
        ],
    },
    {
        "prefix": "LEICA_D_LUX_3_a0295-Ja_Pe-57",
        "rois": [
            (0.28, 0.25, 0.12, 0.15, "#ff2a2a"),
            (0.55, 0.55, 0.12, 0.15, "#ffcc00"),
        ],
    },
    {
        "prefix": "LEICA_D_LUX_3_a0320-Ja_Pe-13",
        "rois": [
            (0.28, 0.25, 0.12, 0.15, "#ff2a2a"),
            (0.55, 0.55, 0.12, 0.15, "#ffcc00"),
        ],
    },
]


def load_display_rgb(path, save_png_dir=PNG_DIR):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dng":
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=8,
            )
        if save_png_dir:
            os.makedirs(save_png_dir, exist_ok=True)
            name = os.path.splitext(os.path.basename(path))[0] + ".png"
            imageio.imwrite(os.path.join(save_png_dir, name), rgb)
        return rgb
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_raw_rggb(dng_path):
    if not os.path.exists(dng_path):
        raise FileNotFoundError(f"Không tìm thấy file: {dng_path}")
    with rawpy.imread(dng_path) as raw:
        arr = raw.raw_image_visible.astype(np.float32)
        bl = np.array(raw.black_level_per_channel, dtype=np.float32)
        wl = float(raw.white_level)

        h, w = arr.shape
        h, w = h - (h % 2), w - (w % 2)
        arr = arr[:h, :w]

        c00 = (arr[0::2, 0::2] - bl[0]) / max(wl - bl[0], 1.0)
        c01 = (arr[0::2, 1::2] - bl[1]) / max(wl - bl[1], 1.0)
        c10 = (arr[1::2, 0::2] - bl[2]) / max(wl - bl[2], 1.0)
        c11 = (arr[1::2, 1::2] - bl[3]) / max(wl - bl[3], 1.0)
        return np.clip(np.stack([c00, c01, c10, c11], axis=0), 0.0, None)


def to_rgb_linear(raw4):
    return np.stack([raw4[0], 0.5 * (raw4[1] + raw4[2]), raw4[3]], axis=-1)


def make_roi_figure(images_dict, rois, out_path):
    names = list(images_dict.keys())
    imgs = [load_display_rgb(p) for p in images_dict.values()]
    n_cols = len(imgs)

    H0, W0 = imgs[0].shape[:2]
    full_aspect = H0 / W0

    rx0, ry0, rw0, rh0, _ = rois[0]
    crop_aspect = (rh0 * H0) / max(1e-6, rw0 * W0)

    col_w = 3.2
    inner_gap = 0.02
    outer_gap = 0.06
    row_gap = 0.02
    title_h = 0.42

    zoom_w = (col_w - inner_gap) / 2.0
    full_h = col_w * full_aspect
    zoom_h = zoom_w * crop_aspect

    fig_w = n_cols * col_w + (n_cols - 1) * outer_gap
    fig_h = full_h + row_gap + zoom_h + title_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        2, n_cols,
        figure=fig,
        height_ratios=[full_h, zoom_h],
        wspace=outer_gap / col_w,
        hspace=row_gap / ((full_h + zoom_h) / 2.0),
        left=0, right=1,
        bottom=0, top=1 - title_h / fig_h,
    )

    for col, (name, img) in enumerate(zip(names, imgs)):
        ax = fig.add_subplot(outer[0, col])
        ax.imshow(img)
        ax.set_title(name, fontsize=15, fontweight="normal", pad=6)
        ax.axis("off")

        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2,
            subplot_spec=outer[1, col],
            wspace=inner_gap / zoom_w,
        )

        H, W = img.shape[:2]
        for r_idx, (rx, ry, rw, rh, color) in enumerate(rois[:2]):
            x = int(np.clip(rx * W, 0, W - 1))
            y = int(np.clip(ry * H, 0, H - 1))
            w = max(1, min(int(rw * W), W - x))
            h = max(1, min(int(rh * H), H - y))

            if col == 0:
                ax.add_patch(patches.Rectangle((x, y), w, h, lw=1.6, edgecolor=color, facecolor="none"))

            c_ax = fig.add_subplot(inner[0, r_idx])
            c_ax.imshow(img[y:y+h, x:x+w])
            for spine in c_ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(1.6)
            c_ax.set_xticks([])
            c_ax.set_yticks([])

    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close()


def make_angular_error_figure(gt_dng, pred_dngs_dict, vmax=15.0, out_path="fig_ang_error.pdf"):
    gt_rgb = to_rgb_linear(load_raw_rggb(gt_dng))
    maps = {}
    for name, path in pred_dngs_dict.items():
        p_rgb = to_rgb_linear(load_raw_rggb(path))
        dot = np.sum(p_rgb * gt_rgb, axis=-1)
        norm = np.linalg.norm(p_rgb, axis=-1) * np.linalg.norm(gt_rgb, axis=-1) + 1e-6
        maps[name] = np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))

    fig, axes = plt.subplots(1, len(maps), figsize=(4.2 * len(maps), 3.0))
    if len(maps) == 1:
        axes = [axes]

    for ax, (name, err) in zip(axes, maps.items()):
        im = ax.imshow(err, cmap="inferno", vmin=0.0, vmax=vmax)
        ax.set_title(name, fontsize=13, fontweight="normal", pad=5)
        ax.axis("off")

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Angular Error (°)", fontsize=10)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    for s in SCENES:
        prefix = s["prefix"]
        input_jpg = os.path.join(DATA_DIR, f"{prefix}_input.jpg")
        pred_dng = os.path.join(DATA_DIR, f"{prefix}_pred.dng")
        gt_dng = os.path.join(DATA_DIR, f"{prefix}_gt.dng")

        images = {
            "Input JPEG": input_jpg,
            "WaveStorm (Ours)": pred_dng,
            "Ground Truth": gt_dng,
        }

        make_roi_figure(
            images,
            s["rois"],
            out_path=os.path.join(OUT_DIR, f"{prefix}_roi.pdf"),
        )
        make_angular_error_figure(
            gt_dng,
            {"WaveStorm (Ours)": pred_dng},
            vmax=15.0,
            out_path=os.path.join(OUT_DIR, f"{prefix}_ang_error.pdf"),
        )
        print(f"Done: {prefix}")
