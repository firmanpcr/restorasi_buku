"""Fungsi bantu kecil yang dipakai train.py, evaluate.py, dan app.py."""
import random
import sys

import numpy as np
import torch


def get_device(allow_cpu: bool = False) -> torch.device:
    """Tugas mewajibkan GPU, jadi program berhenti jika CUDA tidak tersedia."""
    if torch.cuda.is_available():
        print("Memakai GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    if allow_cpu:
        print("PERINGATAN: berjalan di CPU (hanya untuk uji coba kode).")
        return torch.device("cpu")
    sys.exit("GPU (CUDA) tidak terdeteksi. Jalankan `python cek_gpu.py` di folder utama untuk diagnosis.")


def set_seed(seed: int):
    """Menyamakan angka acak supaya hasil eksperimen bisa diulang (reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cycle(loader):
    """Membuat DataLoader berulang tanpa henti, sehingga training dihitung per iterasi."""
    while True:
        for batch in loader:
            yield batch


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """PSNR (dB) untuk gambar bernilai 0..1. Makin tinggi = makin mirip gambar asli."""
    mse = torch.mean((pred.clamp(0, 1) - target) ** 2).item()
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
