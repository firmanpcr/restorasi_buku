"""Dataset Super-Resolution: menghasilkan pasangan (LR, HR).

HR (high resolution) = potongan gambar asli (target bersih).
LR (low resolution)  = HR yang diperkecil 4x.

Dua mode:
- Normal    : LR = HR diperkecil dengan bicubic (foto biasa).
- Buku lama : LR = HR yang dirusak seperti scan buku lama (abu-abu, pudar,
              menguning, buram, noise, pola halftone, JPEG), lalu diperkecil.
              Aktifkan dengan SR_DEGRADE=1, contoh:
                  SR_DEGRADE=1 python train.py --out-dir buku
"""
import io
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

DEGRADE = os.environ.get("SR_DEGRADE") == "1"


def degrade_lr(hr, scale, rng):
    """HR (PIL, persegi) -> LR yang dirusak seperti scan buku lama."""
    s = hr.size[0] // scale
    lr = hr.resize((s, s), rng.choice([Image.BICUBIC, Image.BILINEAR, Image.BOX]))

    blur = rng.uniform(0, 1.2)  # buram
    if blur > 0.1:
        lr = lr.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(lr, dtype=np.float32) / 255.0

    if rng.random() < 0.4:  # pola halftone sederhana (kisi halus)
        period, amp = rng.uniform(2.5, 4.5), rng.uniform(0.04, 0.15)
        ys, xs = np.mgrid[0:s, 0:s].astype(np.float32)
        grid = (0.5 + 0.5 * np.sin(2 * np.pi * xs / period)) * \
               (0.5 + 0.5 * np.sin(2 * np.pi * ys / period))
        a = a * (1 - amp * grid)[..., None]

    contrast = rng.uniform(0.75, 1.0)  # tinta pudar
    a = a * contrast + (1 - contrast) * rng.uniform(0.3, 0.6)
    # kertas menguning
    a = a * np.array([1.0, rng.uniform(0.9, 0.99), rng.uniform(0.7, 0.92)], dtype=np.float32)

    noise = np.random.default_rng(rng.getrandbits(32))  # noise (derau)
    a = a + noise.normal(0, rng.uniform(0, 0.05), a.shape)
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

    buf = io.BytesIO()  # kompresi JPEG
    img.save(buf, format="JPEG", quality=rng.randint(30, 90))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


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
            left, top = random.randint(0, w - s), random.randint(0, h - s)
            hr = img.crop((left, top, left + s, top + s))
            if random.random() < 0.5:
                hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
            hr = hr.rotate(90 * random.randint(0, 3))
        else:
            left, top = (w - s) // 2, (h - s) // 2
            hr = img.crop((left, top, left + s, top + s))

        if DEGRADE:
            # validasi memakai seed tetap supaya perbandingan antar model adil
            rng = random.Random() if self.train else random.Random(i)
            if rng.random() < 0.7:  # foto buku lama umumnya hitam-putih
                hr = hr.convert("L").convert("RGB")
            lr = degrade_lr(hr, self.scale, rng)
        else:
            lr = hr.resize((s // self.scale, s // self.scale), Image.BICUBIC)
        return to_tensor(lr), to_tensor(hr)
