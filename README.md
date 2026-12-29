# jpg2raw — Few-Shot sRGB-to-RAW Inverse ISP (v3.2 HDR)

Pipeline tái tạo ảnh **RAW Bayer (DNG 16-bit)** từ ảnh **sRGB JPG**, hỗ trợ thích nghi đa máy ảnh theo cơ chế **few-shot (1–5 cặp ảnh mẫu)** bằng `ISPPriorEncoderV2` kết hợp `WaveletRestormerInverseISP`.

Phiên bản **`v3.2`** giải quyết đồng thời hai vấn đề lớn của các bản trước:
1. **Triệt tiêu lỗi ám màu / ám hồng** nhờ chuẩn hóa dữ liệu RAW theo không gian White Balance (**WB-normalized RAW**) và **3-channel Angular Color Loss** `[R, G_avg, B]`.
2. **Mở khóa headroom vùng sáng (highlight)** khi kéo phơi sáng `-4 EV` bằng cách bỏ giới hạn `clip/clamp(max=1.0)` xuyên suốt từ `data → model → loss → export` và dùng hàm kích hoạt `F.softplus`.

---

## 1. Cấu trúc dự án

```text
jpg2raw/
├── data/
│   ├── episodic_dataset.py        # CameraPairedDataset (episodic / standard)
│   └── raw_processor.py           # Đọc RAW, chuẩn hóa WB-normalized (không clip > 1.0)
├── eval/
│   ├── losses.py                  # InverseISPLoss (Highlight-weighted L1 + Log + Angular 3ch) & WaveletInverseISPLoss
│   └── metrics.py                 # Đánh giá PSNR, Log-PSNR, Angle Error
├── models/
│   ├── personalization.py         # ISPPriorEncoder, ISPPriorEncoderV2
│   ├── restormer_base.py          # TransformerBlock
│   └── wavelet_restormer.py       # HaarDWT/IWT & WaveletRestormerInverseISP (F.softplus output)
├── train/
│   └── train_sota_wavelet_v3_2.py # Script huấn luyện chính cho v3.2
├── export_dng_v3.py               # Xuất file DNG full-res (kèm WB un-norm & metadata gốc)
├── dataset_root/                  # Dữ liệu theo cấu trúc dataset_root/<CAM>/{jpg,raw}
└── checkpoints/
    └── sota_wavelet_v3_2_hdr/     # best.pt (max PSNR), best_angle.pt (min Angle Err)
```

---

## 2. Kiến trúc & Cải tiến cốt lõi (`v3.2`)

| Thành phần | Chi tiết |
| :--- | :--- |
| **Camera Prior Encoder** | `ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3)` dùng `support_jpg`, `support_raw` (đã WB-normalized) và 3 đặc trưng EXIF ước lượng từ `log(R/G)`, `log(B/G)`, `log(G/J_G)`. |
| **Backbone** | `WaveletRestormerInverseISP(dim=48, cam_dim=128)` sử dụng `HaarDWT`/`HaarIWT` cho downsample/upsample. |
| **Output Activation** | `F.softplus` thay cho `torch.sigmoid` để đầu ra tuyến tính không bị chặn trần cứng ở `1.0` (cho phép `R, B > 1.0` ở vùng highlight trong không gian WB-normalized). |
| **WB Normalization** | Nhân `R * r_gain`, `B * b_gain` khi đọc dữ liệu train và tạo support embedding; **không clip về `1.0`**. Khi xuất DNG, chia ngược `r_gain`, `b_gain` của ảnh query để khớp tag `AsShotNeutral`. |
| **Hàm Loss** | `WaveletInverseISPLoss` (`hl_weight = 1 + 4 * gt^2` trên L1 tuyến tính + Log L1 + Angular Color Loss 3 kênh `[R, G_avg, B]` + Haar DWT high-frequency L1) cộng `color_and_shadow_loss`. |

---

## 3. Dữ liệu & Cấu hình huấn luyện

- **Train cameras (9):**
  - `Canon_EOS_DIGITAL_REBEL_XSi`
  - `Canon_EOS_5D`
  - `Canon_EOS_20D`
  - `Canon_EOS_40D`
  - `Canon_EOS_1D_Mark_II`
  - `Canon_EOS_30D`
  - `NIKON_CORPORATION_NIKON_D70s`
  - `NIKON_CORPORATION_NIKON_D70`
  - `NIKON_CORPORATION_NIKON_D100`
- **Validation camera:** `NIKON_CORPORATION_NIKON_D700`
- **Cross-camera test:** `LEICA_D_LUX_3`

**Hyperparameters** (`train/train_sota_wavelet_v3_2.py`):
- `K_SHOT = 1`, `Q_QUERY = 2`, `PATCH_SIZE = 256`
- `EPOCHS = 50`, `STEPS_PER_EPOCH = 60`, `batch_size = 2`
- Optimizer: `AdamW`, `LR = 2e-4`, `weight_decay = 1e-4`, `CosineAnnealingLR(eta_min=1e-6)`
- Gradient clipping: `1.0`

---

## 4. Cách chạy

### 4.1. Huấn luyện `v3.2`

```powershell
py -m train.train_sota_wavelet_v3_2
```

Checkpoint được lưu tại `checkpoints/sota_wavelet_v3_2_hdr/`:
- `best.pt`: PSNR cao nhất trên tập validation Nikon D700.
- `best_angle.pt`: Angle Error thấp nhất trên tập validation Nikon D700.

### 4.2. Xuất DNG full-resolution (kiểm thử cross-camera)

```powershell
py export_dng_v3.py `
  --cam LEICA_D_LUX_3 `
  --ckpt checkpoints/sota_wavelet_v3_2_hdr/best_angle.pt `
  --arch v3 `
  --k_shot 3 `
  --num_samples 3 `
  --use_global_gain `
  --out_dir outputs_dng_v3_2
```

**Các cờ quan trọng:**
- `--use_global_gain`: Ước lượng hệ số scale độ sáng toàn cục từ support set (khuyến nghị bật để đồng nhất độ phơi sáng).
- `--floor_pct`: Trừ mức sàn đen theo phân vị (mặc định `0.0` để ưu tiên sai số màu Angle Err thấp nhất; không khuyến nghị bật nếu muốn giữ cân bằng màu tối ưu).
- `--no_wb_norm`: Tắt WB-normalized RAW (chỉ dùng khi test lại checkpoint cũ trước bản `v3.1`).

Mỗi ảnh test sẽ xuất 4 file trong `--out_dir`: `*_input.jpg`, `*_orig.<ext>`, `*_gt.dng`, `*_pred.dng`.

---

## 5. Kết quả ghi nhận

### Validation — `NIKON_CORPORATION_NIKON_D700` (`K=1`)

| Checkpoint | Epoch | PSNR | Log-PSNR | Angle Err |
| :--- | :---: | :---: | :---: | :---: |
| `best.pt` | `39` | `30.88 dB` | `26.92 dB` | `5.13°` |
| `best_angle.pt` | `31 / 41 / 42 / 46` | `30.41–30.80 dB` | `26.59–27.57 dB` | `5.07°` |

### Cross-camera Test — `LEICA_D_LUX_3` (`K=3`, `--use_global_gain`, `best_angle.pt`)

So sánh headroom vùng sáng (`p99.9` kênh `R` / `B`) giữa `v3.1` (bị `sigmoid` + `clamp`) và `v3.2` (HDR):

| Ảnh | Angle Err (`v3.2`) | `p99.9 R` (`v3.1` → `v3.2` / `GT`) | `p99.9 B` (`v3.1` → `v3.2` / `GT`) |
| :--- | :---: | :---: | :---: |
| `a0278-Ja_Pe-11` | `9.71°` | `0.4537 → 0.5271 / 1.0000` | `0.6514 → 0.7940 / 1.0000` |
| `a0295-Ja_Pe-57` | `4.52°` | `0.5688 → 0.8312 / 0.9924` | `0.6373 → 0.9275 / 0.9924` |
| `a0320-Ja_Pe-13` | `9.69°` | `0.4619 → 0.5200 / 0.4347` | `0.6767 → 0.7652 / 0.6525` |

---

## 6. Lưu ý kỹ thuật

> **Quan trọng:** Không fine-tune trực tiếp từ checkpoint `v3.1` lên `v3.2` do khác biệt hàm kích hoạt đầu ra (`sigmoid` vs `softplus`).

- Các điểm ảnh JPG bị cháy trắng hoàn toàn `(255, 255, 255)` bị mất thông tin cường độ tuyệt đối; trong trường hợp cần lõi đèn sáng trưng sát `1.0` ở `-4 EV`, có thể bật hậu xử lý **Clipped Highlight Lift** trong `export_dng_v3.py` (chỉ tác động vào pixel có `min(R, G, B) > 0.95`).

## Cách chạy

### 1. Zero-shot với ảnh bất kỳ (không cần GT)

```bash
python infer_any.py --input test.jpg --mode zero-shot

```

### 2. Zero-shot có so sánh GT (.nef / .dng / .cr2 / .arw)

```bash
python infer_any.py --input test.jpg --gt test.nef --mode zero-shot
```

### 3. Few-shot (K=1) có so sánh GT
```bash
python infer_any.py --input query.jpg --gt query.nef --mode few-shot --support-jpg C:\Users\Son\Downloads\my_code\jpg2raw\jpg2raw\test_img\SUN_2912.JPG --support-raw C:\Users\Son\Downloads\my_code\jpg2raw\jpg2raw\test_img\SUN_2912.NEF

```