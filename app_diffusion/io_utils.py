"""Fungsi bantu input/output: membaca gambar atau PDF, memperbesar per potongan (tile), menyimpan PDF."""
import io
import math

import fitz  # PyMuPDF
from PIL import Image


def load_inputs(data: bytes, is_pdf: bool, dpi: int = 72, max_pages: int = 3):
    """Mengembalikan (daftar gambar PIL, jumlah halaman asli)."""
    if not is_pdf:
        return [Image.open(io.BytesIO(data)).convert("RGB")], 1
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for i in range(min(len(doc), max_pages)):
        pix = doc[i].get_pixmap(dpi=dpi)
        pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return pages, len(doc)


def upscale_tiled(fn, img, tile=128, overlap=16, scale=4, progress=None):
    """Memperbesar gambar besar per potongan agar VRAM cukup."""
    w, h = img.size
    if w <= tile and h <= tile:
        if progress:
            progress(1.0)
        return fn(img)
    step = tile - 2 * overlap
    total = math.ceil(w / step) * math.ceil(h / step)
    out = Image.new("RGB", (w * scale, h * scale))
    done = 0
    for top in range(0, h, step):
        for left in range(0, w, step):
            x0, y0 = max(left - overlap, 0), max(top - overlap, 0)
            x1, y1 = min(left + step + overlap, w), min(top + step + overlap, h)
            sr = fn(img.crop((x0, y0, x1, y1)))
            cx0, cy0 = (left - x0) * scale, (top - y0) * scale
            cx1 = cx0 + min(step, w - left) * scale
            cy1 = cy0 + min(step, h - top) * scale
            out.paste(sr.crop((cx0, cy0, cx1, cy1)), (left * scale, top * scale))
            done += 1
            if progress:
                progress(done / total)
    return out


def images_to_pdf_bytes(images, resolution=300.0):
    """Menggabungkan beberapa gambar menjadi satu file PDF."""
    imgs = [im.convert("RGB") for im in images]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:], resolution=resolution)
    return buf.getvalue()
