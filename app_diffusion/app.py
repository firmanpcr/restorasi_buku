"""Aplikasi 2: Image Super-Resolution berbasis Diffusion Model.
Input: gambar (PNG/JPG/WEBP/BMP) atau PDF.

Jalankan dari folder app_diffusion:
    streamlit run app.py --server.port 8502
"""
import io
import os
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from diffusion import load_unet, upscale_image
from io_utils import images_to_pdf_bytes, load_inputs, upscale_tiled

WEIGHTS = Path(__file__).parent / "checkpoints" / "unet_ema.pth"
SCALE = 4

st.set_page_config(page_title="Super-Resolution Diffusion", layout="wide")
st.title("Image Super-Resolution berbasis Diffusion Model")
st.caption("Memperbesar gambar atau halaman PDF 4x: mulai dari noise, lalu dibersihkan bertahap "
           "dengan panduan gambar input.")

# --- Wajib GPU (sesuai instruksi tugas) ---
if torch.cuda.is_available():
    device = torch.device("cuda")
    st.sidebar.success(f"GPU: {torch.cuda.get_device_name(0)}")
elif os.environ.get("SR_ALLOW_CPU") == "1":
    device = torch.device("cpu")
    st.sidebar.warning("Berjalan di CPU (mode uji coba)")
else:
    st.error("GPU (CUDA) tidak terdeteksi. Aplikasi ini harus dijalankan dengan GPU.")
    st.stop()

if not WEIGHTS.exists():
    st.error("Belum ada bobot model (checkpoints/unet_ema.pth). Jalankan `python train.py` dulu.")
    st.stop()

steps = st.sidebar.slider("Jumlah langkah sampling (DDIM)", 10, 200, 50, 10,
                          help="Lebih banyak langkah = lebih lama, biasanya lebih halus.")
seed = st.sidebar.number_input("Seed noise awal", min_value=0, value=0, step=1,
                               help="Seed berbeda menghasilkan detail yang sedikit berbeda.")
max_side = st.sidebar.slider("Batas sisi terpanjang gambar input (px)", 32, 256, 128, 32,
                             help="Diffusion berjalan berkali-kali pada resolusi output, "
                                  "jadi makin besar input makin lama prosesnya.")
demo_mode = st.sidebar.checkbox(
    "Mode demo: perkecil gambar 4x dulu", value=False,
    help="Unggah gambar tajam, aplikasi memperkecilnya 4x lalu mencoba mengembalikannya.")


@st.cache_resource
def get_model(path: str, device_name: str):
    return load_unet(path, torch.device(device_name))


model = get_model(str(WEIGHTS), device.type)

# --- Input: gambar atau PDF ---
file = st.file_uploader("Unggah gambar atau PDF", type=["png", "jpg", "jpeg", "webp", "bmp", "pdf"])
if file is None:
    st.info("Unggah gambar atau PDF untuk memulai.")
    st.stop()

is_pdf = file.name.lower().endswith(".pdf")
dpi, max_pages = 48, 1
if is_pdf:
    dpi = st.sidebar.slider("Resolusi render PDF (DPI)", 24, 100, 48, 6,
                            help="Diffusion jauh lebih lambat dari GAN, jadi mulai dari DPI rendah.")
    max_pages = st.sidebar.slider("Jumlah halaman maksimal", 1, 5, 1)

pages, total_pages = load_inputs(file.getvalue(), is_pdf, dpi, max_pages)
if is_pdf:
    st.write(f"PDF memiliki **{total_pages}** halaman, diproses **{len(pages)}** halaman.")

# --- Proses tiap halaman/gambar ---
results = []
start = time.time()
for i, original in enumerate(pages):
    lr_img = original
    if demo_mode:
        lr_img = original.resize((max(1, original.width // SCALE), max(1, original.height // SCALE)),
                                 Image.BICUBIC)
    if max(lr_img.size) > max_side:
        lr_img.thumbnail((max_side, max_side), Image.BICUBIC)

    bar = st.progress(0.0, text=f"Halaman {i + 1} dari {len(pages)}: proses denoising...")
    sr_img = upscale_tiled(
        lambda im: upscale_image(model, im, device, steps=steps, seed=int(seed)),
        lr_img, tile=64, overlap=8,
        progress=lambda f: bar.progress(f, text=f"Halaman {i + 1} dari {len(pages)}: {int(f * 100)}%"))
    bar.empty()
    results.append(sr_img)

    if is_pdf:
        st.subheader(f"Halaman {i + 1}")
    st.write(f"Input: **{lr_img.width}x{lr_img.height}** px → Output: **{sr_img.width}x{sr_img.height}** px "
             f"| {steps} langkah")
    cols = st.columns(3 if demo_mode else 2)
    cols[0].image(lr_img.resize(sr_img.size, Image.BICUBIC), caption="Bicubic 4x (pembanding)",
                  use_container_width=True)
    cols[1].image(sr_img, caption="Hasil Diffusion 4x", use_container_width=True)
    if demo_mode:
        cols[2].image(original, caption="Gambar asli", use_container_width=True)

if device.type == "cuda":
    torch.cuda.synchronize()
st.success(f"Selesai dalam {time.time() - start:.2f} detik di {device.type.upper()}")

# --- Unduh hasil ---
if is_pdf:
    st.download_button("Unduh hasil (PDF)", images_to_pdf_bytes(results, resolution=dpi * SCALE),
                       file_name="hasil_diffusion.pdf", mime="application/pdf")
else:
    buf = io.BytesIO()
    results[0].save(buf, format="PNG")
    st.download_button("Unduh hasil (PNG)", buf.getvalue(), file_name="hasil_diffusion.png", mime="image/png")