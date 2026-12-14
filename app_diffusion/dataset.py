"""Dataset Super-Resolution: menghasilkan pasangan (LR, HR).

HR (high resolution) = potongan gambar asli.
LR (low resolution)  = HR yang diperkecil 4x dengan bicubic.
Model belajar mengubah LR kembali menjadi HR.
"""
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class SRDataset(Dataset):
    def __init__(self, folder: str, hr_size: int = 96, scale: int = 4, train: bool = True):
        self.paths = sorted(Path(folder).glob("*.png"))
        if not self.paths:
            raise FileNotFoundError(
                f"Tidak ada gambar .png di '{folder}'. Jalankan prepare_data.py terlebih dahulu.")
        assert hr_size % scale == 0, "hr_size harus kelipatan scale"
        self.hr_size, self.scale, self.train = hr_size, scale, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        w, h = img.size
        s = self.hr_size
        if self.train:
            # Potong di posisi acak + augmentasi (flip & rotasi) agar data lebih bervariasi
            left, top = random.randint(0, w - s), random.randint(0, h - s)
            hr = img.crop((left, top, left + s, top + s))
            if random.random() < 0.5:
                hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
            hr = hr.rotate(90 * random.randint(0, 3))
        else:
            # Validasi: selalu potong di tengah supaya hasilnya konsisten
            left, top = (w - s) // 2, (h - s) // 2
            hr = img.crop((left, top, left + s, top + s))
        lr = hr.resize((s // self.scale, s // self.scale), Image.BICUBIC)
        return to_tensor(lr), to_tensor(hr)  # tensor bernilai 0..1
