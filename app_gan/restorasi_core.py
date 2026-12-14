"""Logika inti aplikasi Restorasi Buku Kuno (tanpa Streamlit).

Dipisah dari tampilan supaya mudah diuji dan dijelaskan:
- membaca input (gambar dan PDF, urutan tetap seperti urutan unggah)
- restorasi dengan generator SRGAN per potongan (tile) agar VRAM cukup
- sentuhan akhir klasik (opsional, bukan bagian model)
- metrik kualitas dengan dan tanpa gambar referensi
- ekspor PNG / JPG / TIFF / PDF multi-halaman / ZIP

Semua proses berjalan lokal. Tidak ada pemanggilan internet di file ini.
"""
from __future__ import annotations

import io
import math
import random
import time
import zipfile
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torchvision.transforms.functional import to_pil_image, to_tensor

try:  # PyMuPDF versi baru memakai nama "pymupdf", versi lama "fitz"
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

SCALE = 4
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# 1. Input
# --------------------------------------------------------------------------- #
@dataclass
class Page:
    source: str          # nama file asal
    label: str           # contoh: "buku.pdf · hal. 3"
    image: Image.Image   # gambar input (RGB)
    pdf_dpi: int | None = None  # DPI render jika berasal dari PDF


def pdf_page_count(data: bytes) -> int:
    with fitz.open(stream=data, filetype="pdf") as doc:
        return len(doc)


def pdf_page_info(data: bytes) -> str:
    """Ringkasan halaman 1: ukuran halaman, ukuran scan, dan DPI otomatis."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        p = doc[0]
        imgs = p.get_images(full=True)
        size = f"halaman {p.rect.width/72:.1f}×{p.rect.height/72:.1f} inci"
        if not imgs:
            return size + " · tanpa gambar scan"
        big = max(imgs, key=lambda x: x[2] * x[3])
        return f"{size} · scan {big[2]}×{big[3]} px · DPI otomatis {native_dpi(p)}"


def parse_page_range(text: str, total: int) -> list[int]:
    """'1-3,5' -> [0,1,2,4] (indeks mulai 0). Kosong = semua halaman."""
    text = (text or "").strip()
    if not text:
        return list(range(total))
    pages: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            pages += list(range(min(a, b), max(a, b) + 1))
        else:
            pages.append(int(part))
    seen, result = set(), []
    for p in pages:  # urutan dijaga, duplikat dan angka di luar batas dibuang
        if 1 <= p <= total and p not in seen:
            seen.add(p)
            result.append(p - 1)
    return result


def native_dpi(page, fallback: int = 200, lo: int = 72, hi: int = 600) -> int:
    """DPI yang membuat halaman dirender seukuran gambar scan di dalam PDF.
    Penting untuk PDF yang ukuran halamannya kecil (contoh: 1,6 x 2,3 inci) padahal
    scan di dalamnya 970 x 1371 px. Kalau dirender 100 DPI, hasilnya hanya 162 x 228 px."""
    w_in, h_in = page.rect.width / 72, page.rect.height / 72
    best = 0.0
    for img in page.get_images(full=True):
        iw, ih = img[2], img[3]
        best = max(best, iw / max(w_in, 1e-6), ih / max(h_in, 1e-6))
    if best <= 0:  # PDF tanpa gambar (teks/vektor)
        return fallback
    return int(min(hi, max(lo, round(best))))


def load_pages(files: list[tuple[str, bytes]], dpi: int | str = "auto",
               ranges: dict[str, str] | None = None) -> list[Page]:
    """Mengubah daftar file (urutan unggah) menjadi daftar halaman berurutan.
    dpi="auto" merender tiap halaman PDF pada resolusi asli scan-nya."""
    ranges = ranges or {}
    pages: list[Page] = []
    for name, data in files:
        if name.lower().endswith(".pdf"):
            with fitz.open(stream=data, filetype="pdf") as doc:
                for i in parse_page_range(ranges.get(name, ""), len(doc)):
                    d = native_dpi(doc[i]) if dpi == "auto" else int(dpi)
                    pix = doc[i].get_pixmap(dpi=d, alpha=False)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    pages.append(Page(name, f"{name} · hal. {i + 1}", img, d))
        else:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("RGB")  # foto HP: putar sesuai EXIF
            pages.append(Page(name, name, img))
    return pages


def limit_size(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.LANCZOS)
    return out


# --------------------------------------------------------------------------- #
# 2. Simulasi kerusakan (Mode Uji: punya gambar referensi bersih)
# --------------------------------------------------------------------------- #
def simulate_damage(img: Image.Image, seed: int = 0, scratches: bool = True) -> Image.Image:
    """Membuat versi rusak seperti scan buku lama, lalu diperkecil 4x.
    Dipakai hanya untuk pengujian, karena gambar aslinya bisa jadi referensi."""
    rng = random.Random(seed)
    w, h = img.size
    lr = img.resize((max(1, w // SCALE), max(1, h // SCALE)), Image.BICUBIC)
    lr = lr.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    a = np.asarray(lr, dtype=np.float32) / 255.0
    c = rng.uniform(0.75, 0.9)                                   # tinta pudar
    a = a * c + (1 - c) * 0.45
    a = a * np.array([1.0, 0.95, 0.82], dtype=np.float32)        # kertas menguning
    a = a + np.random.default_rng(seed).normal(0, 0.03, a.shape)  # bintik/noise
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if scratches:                                                # goresan tipis
        d = ImageDraw.Draw(out)
        for _ in range(3):
            x0, y0 = rng.randint(0, out.width), rng.randint(0, out.height)
            x1, y1 = x0 + rng.randint(-40, 40), y0 + rng.randint(-40, 40)
            d.line((x0, y0, x1, y1), fill=(235, 228, 205), width=1)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=55)                     # artefak kompresi
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


# --------------------------------------------------------------------------- #
# 3. Restorasi dengan model
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def _run_tile(model, tile: Image.Image, device) -> Image.Image:
    x = to_tensor(tile).unsqueeze(0).to(device)
    return to_pil_image(model(x).clamp(0, 1)[0].cpu())


def restore_image(model, img: Image.Image, device, tile: int = 192, overlap: int = 16,
                  progress=None) -> Image.Image:
    """Memperbesar 4x per potongan. Tepi tiap potongan (overlap) dibuang setelah
    diproses supaya tidak muncul garis sambungan."""
    w, h = img.size
    if w <= tile and h <= tile:
        out = _run_tile(model, img, device)
        if progress:
            progress(1.0)
        return out
    step = max(8, tile - 2 * overlap)
    total = math.ceil(w / step) * math.ceil(h / step)
    out = Image.new("RGB", (w * SCALE, h * SCALE))
    done = 0
    for top in range(0, h, step):
        for left in range(0, w, step):
            x0, y0 = max(left - overlap, 0), max(top - overlap, 0)
            x1, y1 = min(left + step + overlap, w), min(top + step + overlap, h)
            sr = _run_tile(model, img.crop((x0, y0, x1, y1)), device)
            cx, cy = (left - x0) * SCALE, (top - y0) * SCALE
            cw, ch = min(step, w - left) * SCALE, min(step, h - top) * SCALE
            out.paste(sr.crop((cx, cy, cx + cw, cy + ch)), (left * SCALE, top * SCALE))
            done += 1
            if progress:
                progress(done / total)
    return out


def timed_restore(model, img, device, tile, overlap, progress=None):
    """Restorasi + waktu (detik). Sinkronisasi CUDA agar waktu GPU terukur benar."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = restore_image(model, img, device, tile, overlap, progress)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# 4. Sentuhan akhir klasik (opsional, BUKAN hasil model)
# --------------------------------------------------------------------------- #
@dataclass
class Finish:
    denoise: int = 0          # 0 = mati, 3 / 5 = ukuran filter median
    despeckle: float = 0.0    # 0..1 campuran median (bintik kecil)
    contrast: float = 1.0
    brightness: float = 1.0
    sharpen: int = 0          # persen unsharp mask
    tone: str = "Asli"        # Asli / Hitam-putih / Sepia lembut / Kertas bersih


PRESETS = {
    "Tanpa sentuhan (hasil model murni)": Finish(),
    "Ilustrasi & foto (seimbang)": Finish(despeckle=0.35, contrast=1.05, sharpen=40),
    "Tulisan tajam (renyah)": Finish(despeckle=0.5, contrast=1.2, sharpen=80, tone="Kertas bersih"),
    "Arsip hitam-putih": Finish(denoise=3, contrast=1.1, sharpen=30, tone="Hitam-putih"),
    "Nuansa antik (sepia)": Finish(despeckle=0.3, sharpen=20, tone="Sepia lembut"),
}


def apply_finish(img: Image.Image, f: Finish) -> Image.Image:
    out = img
    if f.denoise:
        out = out.filter(ImageFilter.MedianFilter(f.denoise))
    if f.despeckle > 0:
        out = Image.blend(out, out.filter(ImageFilter.MedianFilter(3)), f.despeckle)
    if f.tone == "Kertas bersih":  # putihkan kertas, gelapkan tinta
        out = ImageOps.autocontrast(out.convert("L"), cutoff=1).convert("RGB")
    elif f.tone == "Hitam-putih":
        out = out.convert("L").convert("RGB")
    elif f.tone == "Sepia lembut":
        out = ImageOps.colorize(out.convert("L"), black="#2b1b12", white="#f6ecd6")
    if f.brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(f.brightness)
    if f.contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(f.contrast)
    if f.sharpen:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=f.sharpen, threshold=2))
    return out


def is_identity(f: Finish) -> bool:
    return f == Finish()


# --------------------------------------------------------------------------- #
# 5. Metrik kualitas
# --------------------------------------------------------------------------- #
def _gray(img: Image.Image, max_side: int = 1024) -> np.ndarray:
    g = limit_size(img, max_side).convert("L")
    return np.asarray(g, dtype=np.float64)


def sharpness(img: Image.Image) -> float:
    """Varians Laplacian: makin besar = tepi makin tegas (tanpa referensi)."""
    g = _gray(img)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def noise_sigma(img: Image.Image) -> float:
    """Perkiraan noise (metode Immerkaer, 1996). Makin kecil = makin bersih.
    Catatan: penajaman juga menaikkan nilai ini, jadi baca bersama nilai ketajaman."""
    g = _gray(img)
    m = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
         - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    h, w = g.shape
    return float(math.sqrt(math.pi / 2) * np.abs(m).sum() / (6 * (w - 2) * (h - 2)))


def contrast_rms(img: Image.Image) -> float:
    return float(_gray(img).std())


def no_reference_metrics(img: Image.Image) -> dict:
    return {"Ketajaman": sharpness(img), "Noise": noise_sigma(img), "Kontras": contrast_rms(img)}


def reference_metrics(img: Image.Image, ref: Image.Image) -> dict:
    """PSNR dan SSIM terhadap gambar referensi bersih (hanya ada di Mode Uji)."""
    from skimage.metrics import structural_similarity
    if img.size != ref.size:
        img = img.resize(ref.size, Image.BICUBIC)
    a = np.asarray(limit_size(img, 1024), dtype=np.float64)
    b = np.asarray(limit_size(ref, 1024), dtype=np.float64)
    mse = np.mean((a - b) ** 2)
    psnr = float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    ssim = structural_similarity(a.astype(np.uint8), b.astype(np.uint8),
                                 channel_axis=2, data_range=255)
    return {"PSNR (dB)": psnr, "SSIM": float(ssim)}


def zoom_crop(img: Image.Image, cx: float, cy: float, frac: float) -> Image.Image:
    """Potongan kecil di titik (cx, cy) dalam persen, ukuran frac dari sisi terpendek."""
    w, h = img.size
    s = max(8, int(min(w, h) * frac))
    x = int(cx / 100 * w) - s // 2
    y = int(cy / 100 * h) - s // 2
    x, y = min(max(0, x), w - s), min(max(0, y), h - s)
    return img.crop((x, y, x + s, y + s))


# --------------------------------------------------------------------------- #
# 6. Ekspor
# --------------------------------------------------------------------------- #
FORMATS = {"PNG": ("png", "image/png"), "JPG": ("jpg", "image/jpeg"),
           "TIFF": ("tiff", "image/tiff")}


def image_bytes(img: Image.Image, fmt: str, jpg_quality: int = 92, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    if fmt == "JPG":
        img.convert("RGB").save(buf, format="JPEG", quality=jpg_quality, dpi=(dpi, dpi),
                                optimize=True)
    elif fmt == "TIFF":
        try:
            img.save(buf, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        except Exception:  # libtiff tidak tersedia -> TIFF tanpa kompresi
            buf = io.BytesIO()
            img.save(buf, format="TIFF", dpi=(dpi, dpi))
    else:
        img.save(buf, format="PNG", dpi=(dpi, dpi), optimize=False)
    return buf.getvalue()


def safe_name(label: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    return "_".join(filter(None, keep.split("_")))[:80] or "halaman"


def pdf_bytes(images: list[Image.Image], dpi: int = 300) -> bytes:
    """Satu PDF, satu gambar per halaman, urutan sesuai daftar."""
    if not images:
        raise ValueError("Tidak ada halaman untuk dijadikan PDF.")
    imgs = [im.convert("RGB") for im in images]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:],
                 resolution=float(dpi))
    return buf.getvalue()


def comparison_sheet(before: Image.Image, after: Image.Image, title: str,
                     width: int = 1600) -> Image.Image:
    """Lembar 'Sebelum | Sesudah' untuk laporan."""
    half = width // 2 - 30
    b = before.resize((half, max(1, int(before.height * half / before.width))), Image.BICUBIC)
    a = after.resize((half, max(1, int(after.height * half / after.width))), Image.LANCZOS)
    h = max(a.height, b.height)
    sheet = Image.new("RGB", (width, h + 110), "#f6ecd6")
    d = ImageDraw.Draw(sheet)
    d.text((20, 15), title, fill="#2b1b12")
    d.text((20, 50), "SEBELUM (input)", fill="#7c2d12")
    d.text((width // 2 + 10, 50), "SESUDAH (restorasi SRGAN 4x)", fill="#7c2d12")
    sheet.paste(b, (20, 90))
    sheet.paste(a, (width // 2 + 10, 90))
    return sheet


def zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            z.writestr(name, data)
    return buf.getvalue()


@dataclass
class Result:
    label: str
    model_name: str
    input_img: Image.Image          # gambar yang masuk ke model (setelah batas ukuran)
    raw: Image.Image                # keluaran model murni
    final: Image.Image              # setelah sentuhan akhir
    seconds: float
    reference: Image.Image | None = None   # hanya di Mode Uji
    metrics: dict = field(default_factory=dict)
