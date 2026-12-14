"""Menyiapkan dataset untuk kedua aplikasi (GAN dan Diffusion).

Yang dilakukan script ini:
1. Mengunduh dataset DIV2K (foto resolusi tinggi / HR) dan mengekstraknya.
2. Memotong setiap foto besar menjadi potongan 480x480 piksel, supaya saat
   training gambar bisa dibaca dengan cepat (foto 2K utuh lambat di-decode).
3. Memisahkan data training dan data validasi ke folder berbeda agar tidak
   terjadi data leakage (gambar validasi tidak pernah dipakai untuk training).

Hasil akhir:
    data/train/*.png   -> potongan gambar untuk training
    data/valid/*.png   -> potongan gambar untuk validasi/evaluasi

Cara pakai (jalankan dari folder sr-genai):
    python prepare_data.py --quick          # unduh +-450 MB (100 foto) -> untuk mencoba
    python prepare_data.py                  # unduh +-4 GB (900 foto)  -> hasil lebih baik
    python prepare_data.py --from-folder /path/foto_sendiri   # pakai foto sendiri
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

URLS = {
    "train": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "valid": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def download_and_extract(name: str, raw_dir: Path) -> Path:
    """Unduh zip DIV2K (jika belum ada) lalu ekstrak. Mengembalikan folder gambar."""
    url = URLS[name]
    zip_path = raw_dir / Path(url).name
    out_dir = raw_dir / zip_path.stem
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[lewati] {out_dir} sudah ada")
        return out_dir
    if not zip_path.exists():
        print(f"Mengunduh {url}")
        tmp = zip_path.with_suffix(".part")
        with tqdm(unit="B", unit_scale=True, unit_divisor=1024) as bar:
            def hook(blocks, block_size, total):
                bar.total = total
                bar.update(blocks * block_size - bar.n)
            urllib.request.urlretrieve(url, tmp, reporthook=hook)
        tmp.rename(zip_path)
    print(f"Mengekstrak {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    return out_dir


def list_images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def make_train_patches(paths, out_dir: Path, patch: int):
    """Potong tiap gambar menjadi kotak-kotak patch x patch yang tidak saling tumpang tindih."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in tqdm(paths, desc="Potong data train"):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        for top in range(0, h - patch + 1, patch):
            for left in range(0, w - patch + 1, patch):
                img.crop((left, top, left + patch, top + patch)).save(
                    out_dir / f"{p.stem}_{top}_{left}.png")
                count += 1
    return count


def make_valid_patches(paths, out_dir: Path, patch: int):
    """Untuk validasi cukup satu potongan di tengah gambar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in tqdm(paths, desc="Potong data valid"):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        if w < patch or h < patch:
            continue
        left, top = (w - patch) // 2, (h - patch) // 2
        img.crop((left, top, left + patch, top + patch)).save(out_dir / f"{p.stem}.png")
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="hanya unduh DIV2K valid (100 foto): 90 untuk train, 10 untuk valid")
    ap.add_argument("--from-folder", type=str, default=None,
                    help="pakai folder foto sendiri (10%% terakhir dijadikan data valid)")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--patch", type=int, default=480, help="ukuran potongan (piksel)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.from_folder:
        paths = list_images(Path(args.from_folder))
        n_valid = max(1, len(paths) // 10)
        train_paths, valid_paths = paths[:-n_valid], paths[-n_valid:]
    elif args.quick:
        paths = list_images(download_and_extract("valid", raw_dir))
        train_paths, valid_paths = paths[:90], paths[90:]
    else:
        train_paths = list_images(download_and_extract("train", raw_dir))
        valid_paths = list_images(download_and_extract("valid", raw_dir))

    if not train_paths or not valid_paths:
        raise SystemExit("Tidak ada gambar yang ditemukan. Periksa folder sumbernya.")

    n_train = make_train_patches(train_paths, data_dir / "train", args.patch)
    n_valid = make_valid_patches(valid_paths, data_dir / "valid", args.patch)
    print(f"\nSelesai. {n_train} potongan train -> {data_dir/'train'}")
    print(f"         {n_valid} potongan valid -> {data_dir/'valid'}")
    if n_train == 0:
        print(f"PERINGATAN: tidak ada gambar yang cukup besar (minimal {args.patch}x{args.patch}).")


if __name__ == "__main__":
    main()
