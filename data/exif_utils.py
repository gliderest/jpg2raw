import math
import exifread
import torch


def _parse_ratio(tag) -> float | None:
    if tag is None:
        return None
    val = tag.values[0] if isinstance(tag.values, list) else tag.values
    try:
        if hasattr(val, "num") and hasattr(val, "den"):
            return float(val.num) / float(val.den) if val.den != 0 else None
        return float(val)
    except Exception:
        return None


def extract_exif_vector(img_path: str) -> torch.Tensor:
    """
    Trả về Tensor (3,) đã chuẩn hóa: [log_iso, log_exposure_time, f_number].
    """
    iso, exp_time, f_num = 100.0, 1.0 / 125.0, 4.0
    try:
        with open(img_path, "rb") as f:
            tags = exifread.process_file(f, details=False)
        parsed_iso = _parse_ratio(tags.get("EXIF ISOSpeedRatings"))
        parsed_exp = _parse_ratio(tags.get("EXIF ExposureTime"))
        parsed_f = _parse_ratio(tags.get("EXIF FNumber"))
        if parsed_iso and parsed_iso > 0:
            iso = parsed_iso
        if parsed_exp and parsed_exp > 0:
            exp_time = parsed_exp
        if parsed_f and parsed_f > 0:
            f_num = parsed_f
    except Exception:
        pass

    # Chuẩn hóa về dải gần [-1, 1] để MLP học ổn định
    iso_norm = (math.log2(max(iso, 25.0) / 100.0)) / 5.0
    exp_norm = (math.log2(max(exp_time, 1e-5)) + 7.0) / 5.0
    fnum_norm = (f_num - 4.0) / 8.0
    return torch.tensor([iso_norm, exp_norm, fnum_norm], dtype=torch.float32)
