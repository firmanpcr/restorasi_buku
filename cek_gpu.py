"""Langkah 1: memastikan PyTorch bisa memakai GPU (CUDA) di WSL.

Jalankan:  python cek_gpu.py
"""
import torch

print("Versi PyTorch :", torch.__version__)
print("CUDA tersedia :", torch.cuda.is_available())

if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    print("Nama GPU      :", torch.cuda.get_device_name(idx))
    print(f"Total VRAM    : {total:.1f} GB")
    # Uji kecil: operasi matriks benar-benar dijalankan di GPU
    x = torch.randn(2000, 2000, device="cuda")
    y = (x @ x).sum().item()
    print("Uji komputasi di GPU: BERHASIL")
else:
    print("GPU TIDAK terdeteksi. Cek `nvidia-smi` di terminal WSL dan driver NVIDIA di Windows.")
