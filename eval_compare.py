import torch
from data.episodic_dataset import CameraPairedDataset
from models.restormer_base import RestormerInverseISP
from models.wavelet_restormer import WaveletRestormerInverseISP
from models.personalization import ISPPriorEncoder, ISPPriorEncoderV2, InContextAdapter
from eval.metrics import evaluate_batch


def run_eval(model_fn, val_ds, k_shot, device):
    sup_jpg, sup_raw = zip(*[val_ds[i] for i in range(k_shot)])
    sup_jpg = torch.stack(sup_jpg).unsqueeze(0).to(device)
    sup_raw = torch.stack(sup_raw).unsqueeze(0).to(device)

    psnr, log_psnr, angle = 0.0, 0.0, 0.0
    n = len(val_ds) - k_shot
    with torch.no_grad():
        for i in range(k_shot, len(val_ds)):
            j, r = val_ds[i]
            j = j.unsqueeze(0).to(device)
            r = r.unsqueeze(0).to(device)
            pred = model_fn(j, sup_jpg, sup_raw)
            m = evaluate_batch(pred, r)
            psnr += m["psnr"]
            log_psnr += m["log_psnr"]
            angle += m["angle_err"]
    return psnr / n, log_psnr / n, angle / n


def load_baseline(device):
    m = RestormerInverseISP(dim=48).to(device)
    m.load_state_dict(torch.load("checkpoints/baseline_exp1_1/best.pt", map_location=device))
    m.eval()
    return lambda j, sj, sr: m(j)


def load_incontext(device):
    m = InContextAdapter(RestormerInverseISP(dim=48)).to(device)
    m.load_state_dict(torch.load("checkpoints/incontext_k1/best.pt", map_location=device))
    m.eval()
    return lambda j, sj, sr: m(j, sj, sr)


def load_isp_prior(device):
    enc = ISPPriorEncoder(cam_dim=128).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/isp_prior_k1/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr))



def load_wavelet_scaled(device):
    enc = ISPPriorEncoder(cam_dim=128).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/wavelet_isp_prior_k1_scaled/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    return lambda j, sj, sr: m(j, cam_embed=enc(sj, sr))


def load_sota_v2(device):
    enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/sota_physics_wavelet_k1/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    def fn(j, sj, sr):
        exif = torch.zeros((sj.shape[0], sj.shape[1], 3), device=device)
        return m(j, cam_embed=enc(sj, sr, exif))
    return fn

def load_sota_v2_scaled(device):
    enc = ISPPriorEncoderV2(cam_dim=128, num_bins=32, exif_dim=3).to(device)
    m = WaveletRestormerInverseISP(dim=48, cam_dim=128).to(device)
    ckpt = torch.load("checkpoints/sota_wavelet_v2_scaled/best.pt", map_location=device)
    enc.load_state_dict(ckpt["encoder"])
    m.load_state_dict(ckpt["model"])
    enc.eval()
    m.eval()
    def fn(j, sj, sr):
        exif = torch.zeros((sj.shape[0], sj.shape[1], 3), device=device)
        return m(j, cam_embed=enc(sj, sr, exif))
    return fn



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [
        ("baseline_exp1_1 (0-shot)", load_baseline),
        ("incontext_k1", load_incontext),
        ("isp_prior_k1", load_isp_prior),
        ("sota_physics_wavelet_k1", load_sota_v2),
        ("wavelet_isp_prior_scaled", load_wavelet_scaled),
        ("sota_wavelet_v2_scaled", load_sota_v2_scaled),
    ]


    for cam in ["NIKON_CORPORATION_NIKON_D700", "LEICA_D_LUX_3"]:
        print(f"\n=== Camera: {cam} ===")
        for k in [1, 3, 5]:
            print(f"--- K={k} ---")
            for name, loader in models:
                torch.manual_seed(42)
                val_ds = CameraPairedDataset("dataset_root", [cam], patch_size=256, mode="standard")
                try:
                    fn = loader(device)
                    p, lp, a = run_eval(fn, val_ds, k_shot=k, device=device)
                    print(f"{name:26s} | PSNR: {p:.2f} dB | Log-PSNR: {lp:.2f} dB | Angle Err: {a:.2f}°")
                except Exception as e:
                    print(f"{name:26s} | Lỗi: {e}")
