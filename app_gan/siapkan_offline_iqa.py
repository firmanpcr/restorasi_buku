"""Mengunduh SEKALI semua bobot metrik IQA-PyTorch (saat masih online).

Jalankan di environment srgenai, dari folder app_gan:
    python siapkan_offline_iqa.py

Bobot disimpan di ~/.cache/torch/hub/ (pyiqa dan torchvision). Setelah itu metrik
bisa dimuat tanpa internet. Cek dengan: python cek_offline.py
"""
import torch

import iqa_core

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ok = True
for name in list(iqa_core.NR_METRICS) + list(iqa_core.FR_METRICS):
    try:
        m = iqa_core.create_pyiqa_metric(name, device)
        x = torch.rand(1, 3, 256, 256, device=device)
        s = m(x, x) if m.metric_mode == "FR" else m(x)
        print(f"[OK]    {name:<9} siap (uji skor {float(s.flatten()[0]):.3f})")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[GAGAL] {name:<9} {e}")
print("\nSelesai." if ok else "\nAda yang gagal. Pastikan internet tersambung lalu ulangi.")
