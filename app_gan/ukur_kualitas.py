"""Mengukur kualitas hasil restorasi dengan IQA-PyTorch (pyiqa).

Input  : "paket evaluasi" ZIP dari tab Ekspor aplikasi (atau folder hasil ekstraknya):
           sebelum/   gambar input yang masuk ke model
           sesudah/   hasil restorasi SRGAN (4x lebih besar)
           referensi/ (hanya ada jika Mode uji aktif) gambar bersih
Output : hasil_iqa.csv (per halaman) + ringkasan di terminal.

Cara pakai (di folder app_gan, environment srgenai):
    pip install pyiqa
    python ukur_kualitas.py paket_evaluasi.zip
    python ukur_kualitas.py paket_evaluasi.zip --nr niqe,brisque,musiq,clipiqa --fr psnr,ssim,lpips

Catatan:
- "Sebelum" diperbesar bicubic ke ukuran "sesudah" agar dibandingkan pada ukuran yang sama.
- Metrik no-reference (NR) tidak butuh gambar bersih -> cocok untuk scan buku asli.
- Metrik full-reference (FR) hanya dihitung bila folder referensi/ ada (Mode uji).
- Bobot metrik diunduh SEKALI saat pertama dipakai (butuh internet), lalu disimpan di
  ~/.cache/torch/hub/pyiqa sehingga pengukuran berikutnya bisa offline.
"""
from __future__ import annotations

import argparse
import csv
import io
import statistics
import time
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def load_pack(src: Path) -> dict[str, dict[str, Image.Image]]:
    """Mengembalikan {nama_halaman: {"sebelum": img, "sesudah": img, "referensi": img?}}."""
    pack: dict[str, dict[str, Image.Image]] = {}

    def add(kind, name, data):
        stem = Path(name).stem
        pack.setdefault(stem, {})[kind] = Image.open(io.BytesIO(data)).convert("RGB")

    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                parts = Path(n).parts
                if len(parts) >= 2 and parts[-2] in ("sebelum", "sesudah", "referensi") \
                        and n.lower().endswith(EXT):
                    add(parts[-2], parts[-1], z.read(n))
    else:
        for kind in ("sebelum", "sesudah", "referensi"):
            for f in sorted((src / kind).glob("*")):
                if f.suffix.lower() in EXT:
                    add(kind, f.name, f.read_bytes())
    pack = {k: v for k, v in sorted(pack.items()) if "sebelum" in v and "sesudah" in v}
    if not pack:
        raise SystemExit("Tidak ditemukan pasangan sebelum/sesudah. Gunakan 'Paket evaluasi' dari tab Ekspor.")
    return pack


def fit(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.LANCZOS)
    return out


def tensor(img: Image.Image, device) -> torch.Tensor:
    return to_tensor(img).unsqueeze(0).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paket", help="paket_evaluasi.zip atau folder hasil ekstrak")
    ap.add_argument("--nr", default="niqe,brisque,musiq,clipiqa",
                    help="metrik tanpa referensi (pisahkan dengan koma)")
    ap.add_argument("--fr", default="psnr,ssim,lpips", help="metrik dengan referensi (Mode uji)")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="gambar diperkecil ke ukuran ini sebelum diukur (hemat VRAM, hasil konsisten)")
    ap.add_argument("--out", default="hasil_iqa.csv")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    import pyiqa

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise SystemExit("GPU tidak terdeteksi. Tambahkan --allow-cpu untuk tetap berjalan di CPU.")

    pack = load_pack(Path(args.paket).expanduser())
    has_ref = any("referensi" in v for v in pack.values())
    nr_names = [m.strip() for m in args.nr.split(",") if m.strip()]
    fr_names = [m.strip() for m in args.fr.split(",") if m.strip()] if has_ref else []

    metrics = {}
    for name in nr_names + fr_names:
        try:
            metrics[name] = pyiqa.create_metric(name, device=device)
        except Exception as e:  # noqa: BLE001
            print(f"[lewati] {name}: {e}")
    print(f"{len(pack)} halaman · perangkat {device} · referensi: {'ada' if has_ref else 'tidak ada'}")

    rows = []
    for page, imgs in pack.items():
        after = fit(imgs["sesudah"], args.max_side)
        before = fit(imgs["sebelum"].resize(imgs["sesudah"].size, Image.BICUBIC), args.max_side)
        ref = fit(imgs["referensi"].resize(imgs["sesudah"].size, Image.BICUBIC), args.max_side) \
            if "referensi" in imgs else None
        row = {"halaman": page}
        t0 = time.perf_counter()
        with torch.no_grad():
            for name, m in metrics.items():
                if m.metric_mode == "FR":
                    if ref is None:
                        continue
                    r = tensor(ref, device)
                    row[f"{name}_sebelum"] = float(m(tensor(before, device), r))
                    row[f"{name}_sesudah"] = float(m(tensor(after, device), r))
                else:
                    row[f"{name}_sebelum"] = float(m(tensor(before, device)))
                    row[f"{name}_sesudah"] = float(m(tensor(after, device)))
        row["detik_ukur"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        print(f"  {page}: selesai ({row['detik_ukur']} s)")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\nRingkasan (rata-rata {len(rows)} halaman) -> {args.out}")
    print(f"{'Metrik':<10}{'Arah':>8}{'Sebelum':>11}{'Sesudah':>11}{'Membaik':>11}")
    for name, m in metrics.items():
        pairs = [(r[f'{name}_sebelum'], r[f'{name}_sesudah']) for r in rows if f'{name}_sebelum' in r]
        if not pairs:
            continue
        lower = bool(m.lower_better)
        better = sum((a < b) if lower else (a > b) for b, a in pairs)
        print(f"{name:<10}{('rendah' if lower else 'tinggi'):>8}"
              f"{statistics.mean(p[0] for p in pairs):>11.4f}{statistics.mean(p[1] for p in pairs):>11.4f}"
              f"{f'{better}/{len(pairs)}':>11}")
    print("\nArah: 'tinggi' = makin tinggi makin baik, 'rendah' = makin rendah makin baik.")
    print("Membaik = jumlah halaman yang skornya lebih baik sesudah restorasi.")


if __name__ == "__main__":
    main()
