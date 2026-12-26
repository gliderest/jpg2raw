import os
import random
import torch
from torch.utils.data import Dataset
from data.raw_processor import load_paired_sample

class CameraPairedDataset(Dataset):
    """
    Cấu trúc thư mục mong đợi:
    dataset_root/
    ├── Sony_A7R2/
    │   ├── jpg/  (001.jpg, 002.jpg...)
    │   └── raw/  (001.arw, 002.arw...)
    ├── Canon_5D4/
    │   ├── jpg/
    │   └── raw/
    └── Nikon_D750/
        ├── jpg/
        └── raw/
    """
    def __init__(self, root_dir, cameras, patch_size=256, mode="standard", k_shot=1, q_query=2):
        self.root_dir = root_dir
        self.cameras = cameras
        self.patch_size = patch_size
        self.mode = mode
        self.k_shot = k_shot
        self.q_query = q_query
        
        self.cam_pairs = {}
        self.all_pairs = []
        
        raw_exts = {".arw", ".nef", ".cr2", ".cr3", ".dng", ".raf"}
        for cam in cameras:
            jpg_dir = os.path.join(root_dir, cam, "jpg")
            raw_dir = os.path.join(root_dir, cam, "raw")
            if not os.path.isdir(jpg_dir) or not os.path.isdir(raw_dir):
                continue
                
            pairs = []
            raw_files = {os.path.splitext(f)[0]: os.path.join(raw_dir, f) 
                         for f in os.listdir(raw_dir) if os.path.splitext(f)[1].lower() in raw_exts}
            
            for f in os.listdir(jpg_dir):
                name, ext = os.path.splitext(f)
                if ext.lower() in {".jpg", ".jpeg"} and name in raw_files:
                    pairs.append((os.path.join(jpg_dir, f), raw_files[name]))
            
            if pairs:
                self.cam_pairs[cam] = pairs
                self.all_pairs.extend(pairs)

    def __len__(self):
        return len(self.all_pairs) if self.mode == "standard" else 1000 # Số episode mỗi epoch

    def __getitem__(self, idx):
        if self.mode == "standard":
            jpg_path, raw_path = self.all_pairs[idx]
            return load_paired_sample(jpg_path, raw_path, self.patch_size)
        
        # Episodic mode: chọn ngẫu nhiên 1 camera, bốc (k_shot + q_query) cặp khác nhau
        cam = random.choice(list(self.cam_pairs.keys()))
        pairs = self.cam_pairs[cam]
        chosen = random.sample(pairs, k=min(len(pairs), self.k_shot + self.q_query))
        
        sup_jpg, sup_raw, qry_jpg, qry_raw = [], [], [], []
        for i, (jp, rp) in enumerate(chosen):
            j, r = load_paired_sample(jp, rp, self.patch_size)
            if i < self.k_shot:
                sup_jpg.append(j)
                sup_raw.append(r)
            else:
                qry_jpg.append(j)
                qry_raw.append(r)
                
        return {
            "camera": cam,
            "support_jpg": torch.stack(sup_jpg), # (K, 3, H, W)
            "support_raw": torch.stack(sup_raw), # (K, 4, H/2, W/2)
            "query_jpg": torch.stack(qry_jpg),     # (Q, 3, H, W)
            "query_raw": torch.stack(qry_raw),     # (Q, 4, H/2, W/2)
        }
