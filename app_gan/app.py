"""Aplikasi Web Restorasi Buku Kuno berbasis SRGAN (Mode Offline Lokal).
Input: gambar (PNG/JPG/JPEG/WEBP/BMP/TIFF) atau PDF.
Ekspor: JPG, PNG, TIFF, serta PDF per halaman maupun PDF multi-halaman terurut.

Jalankan dari folder app_gan (di WSL, offline):
    streamlit run app.py
"""

import inspect
import io
import os
import time
from pathlib import Path
from typing import List, Tuple

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from io_utils import images_to_pdf_bytes, load_inputs, upscale_tiled
from model import load_generator, upscale_image

# ==============================================================================
# Konfigurasi Halaman & Gaya Visual
# ==============================================================================
CKPT_DIR = Path(__file__).parent / "checkpoints"
SCALE = 4

st.set_page_config(
    page_title="Restorasi Buku Kuno — SRGAN (Offline)",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(180, 120, 60, 0.16), rgba(60, 110, 165, 0.14));
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            opacity: 0.85;
            font-size: 0.95rem;
        }
        .section-card {
            padding: 1rem 1.2rem;
            border-radius: 10px;
            border: 1px solid rgba(150, 150, 150, 0.2);
            background: rgba(255, 255, 255, 0.02);
            margin-bottom: 1rem;
        }
        .stDownloadButton > button {
            width: 100%;
            border-radius: 8px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# Fungsi Utilitas Model, Post-Processing Buku & Ekspor (JPG, PNG, TIFF, PDF)
# ==============================================================================
@st.cache_resource
def get_model(path: str, device_name: str):
    """Memuat bobot generator SRGAN lokal sekali ke memori/VRAM (tanpa internet)."""
    return load_generator(path, torch.device(device_name))


def _get_font(size: int = 20):
    """Mengambil font lokal di Linux/WSL dengan fallback ke default PIL."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def apply_book_postprocess(
    img: Image.Image,
    denoise_strength: float = 0.0,
    contrast_factor: float = 1.0,
    unsharp_percent: int = 0,
    unsharp_radius: float = 1.2,
    unsharp_threshold: int = 3,
) -> Image.Image:
    """Sentuhan akhir opsional untuk dokumen/buku kuno setelah upscaling SRGAN."""
    out = img.convert("RGB")

    if denoise_strength > 0.0:
        if denoise_strength <= 0.45:
            soft = out.filter(ImageFilter.SMOOTH_MORE)
            out = Image.blend(out, soft, alpha=min(1.0, denoise_strength * 1.2))
        else:
            med = out.filter(ImageFilter.MedianFilter(size=3))
            alpha = min(0.65, (denoise_strength - 0.45) * 1.15)
            out = Image.blend(out, med, alpha=alpha)

    if abs(contrast_factor - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast_factor)

    if unsharp_percent > 0:
        out = out.filter(
            ImageFilter.UnsharpMask(
                radius=unsharp_radius,
                percent=unsharp_percent,
                threshold=unsharp_threshold,
            )
        )

    return out


def crop_closeup(img: Image.Image, x_pct: int, y_pct: int, box_pct: int) -> Image.Image:
    """Memotong area zoom/close-up berdasarkan persentase posisi dan ukuran."""
    w, h = img.size
    crop_w = max(32, int(round(w * (box_pct / 100.0))))
    crop_h = max(32, int(round(h * (box_pct / 100.0))))
    cx = int(round(w * (x_pct / 100.0)))
    cy = int(round(h * (y_pct / 100.0)))

    left = max(0, min(w - crop_w, cx - crop_w // 2))
    top = max(0, min(h - crop_h, cy - crop_h // 2))
    return img.crop((left, top, left + crop_w, top + crop_h))


def build_comparison_image(
    panels: List[Tuple[str, Image.Image]],
    padding: int = 24,
    gap: int = 20,
    header_height: int = 44,
) -> Image.Image:
    """Menggabungkan panel Sebelum & Sesudah (serta pembanding) ke satu kanvas berlabel."""
    normalized = [(label, img.convert("RGB")) for label, img in panels]
    target_h = max(img.height for _, img in normalized)

    resized_panels: List[Tuple[str, Image.Image]] = []
    for label, img in normalized:
        if img.height != target_h:
            new_w = max(1, int(round(img.width * (target_h / img.height))))
            img = img.resize((new_w, target_h), Image.Resampling.BICUBIC)
        resized_panels.append((label, img))

    total_w = (
        padding * 2
        + sum(img.width for _, img in resized_panels)
        + gap * max(0, len(resized_panels) - 1)
    )
    total_h = padding * 2 + header_height + target_h

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(20)

    cursor_x = padding
    for label, img in resized_panels:
        label_box_w = img.width
        draw.rounded_rectangle(
            [cursor_x, padding, cursor_x + label_box_w, padding + header_height - 8],
            radius=6,
            fill=(40, 44, 52),
        )
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        text_x = cursor_x + max(8, (label_box_w - text_w) // 2)
        text_y = padding + max(4, ((header_height - 8) - text_h) // 2)
        draw.text((text_x, text_y), label, fill=(245, 245, 245), font=font)

        img_y = padding + header_height
        draw.rectangle(
            [cursor_x - 1, img_y - 1, cursor_x + img.width + 1, img_y + img.height + 1],
            outline=(75, 80, 90),
            width=1,
        )
        canvas.paste(img, (cursor_x, img_y))
        cursor_x += img.width + gap

    return canvas


def images_to_pdf_safe(imgs: List[Image.Image], dpi_value: int) -> bytes:
    """Membungkus pemanggilan images_to_pdf_bytes (mendukung 1 atau banyak halaman berurut)."""
    sig = inspect.signature(images_to_pdf_bytes)
    rgb_imgs = [im.convert("RGB") for im in imgs]
    if "resolution" in sig.parameters:
        return images_to_pdf_bytes(rgb_imgs, resolution=dpi_value)
    if "dpi" in sig.parameters:
        return images_to_pdf_bytes(rgb_imgs, dpi=dpi_value)
    return images_to_pdf_bytes(rgb_imgs)


def export_payload(
    imgs: List[Image.Image],
    fmt: str,
    base_filename: str,
    dpi_value: int,
    quality: int = 96,
) -> Tuple[bytes, str, str]:
    """Menyiapkan (bytes, filename, mime_type) untuk format PNG, JPG, TIFF, atau PDF."""
    fmt_upper = fmt.upper()
    if fmt_upper in ("JPG", "JPEG"):
        buf = io.BytesIO()
        imgs[0].convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
        return buf.getvalue(), f"{base_filename}.jpg", "image/jpeg"

    if fmt_upper == "TIFF":
        buf = io.BytesIO()
        rgb_imgs = [im.convert("RGB") for im in imgs]
        if len(rgb_imgs) == 1:
            rgb_imgs[0].save(buf, format="TIFF", compression="tiff_lzw")
        else:
            rgb_imgs[0].save(
                buf,
                format="TIFF",
                save_all=True,
                append_images=rgb_imgs[1:],
                compression="tiff_lzw",
            )
        return buf.getvalue(), f"{base_filename}.tiff", "image/tiff"

    if fmt_upper == "PDF":
        pdf_bytes = images_to_pdf_safe(imgs, dpi_value=dpi_value)
        return pdf_bytes, f"{base_filename}.pdf", "application/pdf"

    # Default: PNG
    buf = io.BytesIO()
    imgs[0].convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue(), f"{base_filename}.png", "image/png"


# ==============================================================================
# Header Aplikasi & Pemeriksaan Perangkat (Offline / Lokal / WSL)
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>📖 Restorasi Buku Kuno berbasis SRGAN (Mode Offline)</h1>
        <p>Restorasi hasil scan, foto halaman buku kuno, atau PDF secara lokal tanpa koneksi internet — ekspor PNG, JPG, TIFF, dan PDF.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    st.sidebar.success(f"Offline Ready • GPU: {gpu_name}")
elif os.environ.get("SR_ALLOW_CPU") == "1":
    device = torch.device("cpu")
    st.sidebar.warning("Offline Ready • Mode CPU (`SR_ALLOW_CPU=1`)")
else:
    st.error(
        "GPU (CUDA) tidak terdeteksi di lingkungan lokal/WSL ini. "
        "Pastikan driver NVIDIA & CUDA tersedia, atau set `SR_ALLOW_CPU=1` untuk mode CPU."
    )
    st.stop()

# ==============================================================================
# Sidebar: Pengaturan Model, Preset Buku & Post-Processing
# ==============================================================================
st.sidebar.header("⚙️ Pengaturan Model Lokal")

weights = sorted(p.name for p in CKPT_DIR.glob("generator*.pth"))
if not weights:
    st.error(f"Bobot `generator*.pth` tidak ditemukan di `{CKPT_DIR}`. Pastikan file bobot lokal tersedia.")
    st.stop()

default_idx = weights.index("generator.pth") if "generator.pth" in weights else 0
choice = st.sidebar.selectbox(
    "Pilih bobot generator",
    weights,
    index=default_idx,
    help="Dimuat langsung dari folder lokal checkpoints/ tanpa akses internet.",
)

preset = st.sidebar.selectbox(
    "Preset kualitas restorasi",
    options=[
        "Detail Huruf Maksimal (Renyah)",
        "Kualitas Maksimal Buku Lama",
        "Seimbang (Cepat & Tajam)",
        "Custom (Atur Manual)",
    ],
    index=0,
)

if preset == "Detail Huruf Maksimal (Renyah)":
    default_max_side = 1024
    default_tile = 256
    default_overlap = 32
    default_denoise = 0.05
    default_contrast = 1.12
    default_unsharp_pct = 85
    default_unsharp_rad = 1.1
    default_unsharp_thr = 2
elif preset == "Kualitas Maksimal Buku Lama":
    default_max_side = 768
    default_tile = 192
    default_overlap = 32
    default_denoise = 0.15
    default_contrast = 1.08
    default_unsharp_pct = 65
    default_unsharp_rad = 1.2
    default_unsharp_thr = 3
elif preset == "Seimbang (Cepat & Tajam)":
    default_max_side = 512
    default_tile = 192
    default_overlap = 24
    default_denoise = 0.0
    default_contrast = 1.0
    default_unsharp_pct = 35
    default_unsharp_rad = 1.0
    default_unsharp_thr = 4
else:
    default_max_side = 512
    default_tile = 128
    default_overlap = 16
    default_denoise = 0.0
    default_contrast = 1.0
    default_unsharp_pct = 0
    default_unsharp_rad = 1.0
    default_unsharp_thr = 3

st.sidebar.header("🎛️ Parameter Inferensi")
max_side = st.sidebar.slider(
    "Batas sisi terpanjang input (px)",
    min_value=64,
    max_value=2048,
    value=default_max_side,
    step=32,
)
tile_size = st.sidebar.select_slider("Ukuran tile (px)", options=[128, 192, 256], value=default_tile)
overlap_size = st.sidebar.select_slider("Overlap antar tile (px)", options=[16, 24, 32], value=default_overlap)
demo_mode = st.sidebar.checkbox(
    "Mode Demo (Downscale 4x lalu Restorasi)",
    value=False,
    help="Mengecilkan input 4x lalu mengembalikannya dengan SRGAN untuk simulasi evaluasi dengan referensi asli.",
)

with st.sidebar.expander("✨ Sentuhan Akhir Buku (Post-Processing)", expanded=True):
    denoise_strength = st.slider("Reduksi noise kertas", 0.0, 1.0, default_denoise, 0.05)
    contrast_factor = st.slider("Kontras tinta & halaman", 0.8, 1.4, default_contrast, 0.02)
    unsharp_percent = st.slider("Kekuatan Unsharp Mask (%)", 0, 180, default_unsharp_pct, 5)
    unsharp_radius = st.slider("Radius Unsharp Mask (px)", 0.5, 2.5, default_unsharp_rad, 0.1)
    unsharp_threshold = st.slider("Threshold Unsharp Mask", 0, 10, default_unsharp_thr, 1)

model = get_model(str(CKPT_DIR / choice), device.type)

# ==============================================================================
# Area Unggah File (Gambar Scan/Foto atau PDF)
# ==============================================================================
st.markdown('<div class="section-card">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Unggah hasil scan / foto halaman buku kuno (Gambar atau PDF)",
    type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "pdf"],
    help="Mendukung format PNG, JPG, JPEG, WEBP, BMP, TIFF, dan PDF.",
)
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is None:
    st.info("Unggah gambar hasil scan/foto halaman buku kuno atau file PDF untuk memulai.")
    st.stop()

is_pdf = uploaded_file.name.lower().endswith(".pdf")
dpi, max_pages = 150, 1

if is_pdf:
    st.sidebar.header("📄 Pengaturan PDF")
    dpi = st.sidebar.slider("Resolusi render PDF (DPI)", 36, 240, 150, 6)
    max_pages = st.sidebar.slider("Jumlah halaman maksimal diproses", 1, 20, 5)

# ==============================================================================
# Proses Inferensi (Menjaga Urutan Halaman)
# ==============================================================================
pages, total_pages = load_inputs(uploaded_file.getvalue(), is_pdf, dpi, max_pages)

if not pages:
    st.error("Gagal memuat halaman dari file yang diunggah.")
    st.stop()

if is_pdf:
    st.caption(
        f"File **{uploaded_file.name}** memiliki **{total_pages}** halaman — "
        f"memproses **{len(pages)}** halaman berurutan pada **{dpi} DPI**."
    )
else:
    st.caption(f"File gambar: **{uploaded_file.name}**")

page_records = []
progress_bar = st.progress(0.0, text="Memulai proses restorasi...")
start_time = time.time()

for idx, original in enumerate(pages):
    page_t0 = time.time()
    lr_img = original.copy()
    if demo_mode:
        lr_w = max(1, original.width // SCALE)
        lr_h = max(1, original.height // SCALE)
        lr_img = lr_img.resize((lr_w, lr_h), Image.Resampling.BICUBIC)

    if max(lr_img.size) > max_side:
        lr_img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)

    sr_raw = upscale_tiled(
        lambda im: upscale_image(model, im, device),
        lr_img,
        tile=tile_size,
        overlap=overlap_size,
    )
    sr_final = apply_book_postprocess(
        sr_raw,
        denoise_strength=denoise_strength,
        contrast_factor=contrast_factor,
        unsharp_percent=unsharp_percent,
        unsharp_radius=unsharp_radius,
        unsharp_threshold=unsharp_threshold,
    )
    before_upscaled = lr_img.resize(sr_final.size, Image.Resampling.BICUBIC)

    panels = [
        ("Sebelum Restorasi (Input / Bicubic 4x)", before_upscaled),
        ("Sesudah Restorasi (SRGAN 4x)", sr_final),
    ]
    if demo_mode:
        panels.append(("Referensi Asli", original))

    comp_img = build_comparison_image(panels)

    if device.type == "cuda":
        torch.cuda.synchronize()
    page_elapsed = time.time() - page_t0

    page_records.append(
        {
            "page_num": idx + 1,
            "lr_size": lr_img.size,
            "sr_size": sr_final.size,
            "elapsed": page_elapsed,
            "before_input": lr_img,
            "before_bicubic": before_upscaled,
            "after_srgan": sr_final,
            "original": original,
            "comparison": comp_img,
        }
    )
    progress_bar.progress((idx + 1) / len(pages), text=f"Memproses halaman {idx + 1} dari {len(pages)}...")

total_elapsed = time.time() - start_time
progress_bar.empty()

# ==============================================================================
# Ringkasan Metrik Pengujian
# ==============================================================================
m1, m2, m3, m4 = st.columns(4)
m1.metric("Halaman Diproses", f"{len(page_records)} / {total_pages if is_pdf else 1}")
m2.metric(
    "Resolusi Input → Output (Hal. 1)",
    f"{page_records[0]['lr_size'][0]}×{page_records[0]['lr_size'][1]} → {page_records[0]['sr_size'][0]}×{page_records[0]['sr_size'][1]} px",
)
m3.metric("Total Waktu Proses", f"{total_elapsed:.2f} detik")
m4.metric("Perangkat & Bobot", f"{device.type.upper()} • {choice}")

st.divider()

# ==============================================================================
# Tampilan Sebelum & Sesudah Per Halaman + 1 Tombol Unduh (PNG, JPG, TIFF, PDF)
# ==============================================================================
st.subheader("🔍 Sebelum & Sesudah Restorasi")

base_stem = Path(uploaded_file.name).stem

for rec in page_records:
    p_num = rec["page_num"]
    title_label = f"Halaman {p_num}" if is_pdf else "Hasil Restorasi"

    with st.container(border=True):
        top_left, top_right = st.columns([3, 2])
        with top_left:
            st.markdown(f"### {title_label}")
            st.caption(
                f"Input: **{rec['lr_size'][0]}×{rec['lr_size'][1]} px** → "
                f"Output SRGAN ({SCALE}x): **{rec['sr_size'][0]}×{rec['sr_size'][1]} px** • "
                f"Waktu: **{rec['elapsed']:.2f} dtk**"
            )
        with top_right:
            view_mode = st.radio(
                "Mode tampilan",
                options=["Sebelum & Sesudah", "Kanvas Perbandingan", "Close-Up Teks (Zoom)"],
                key=f"view_mode_{p_num}",
                horizontal=True,
                label_visibility="collapsed",
            )

        if view_mode == "Sebelum & Sesudah":
            cols = st.columns(3 if demo_mode else 2)
            cols[0].image(
                rec["before_bicubic"],
                caption=f"Sebelum Restorasi (Input {rec['lr_size'][0]}×{rec['lr_size'][1]} px, Bicubic 4x)",
                use_container_width=True,
            )
            cols[1].image(
                rec["after_srgan"],
                caption=f"Sesudah Restorasi (SRGAN 4x, {rec['sr_size'][0]}×{rec['sr_size'][1]} px)",
                use_container_width=True,
            )
            if demo_mode:
                cols[2].image(rec["original"], caption="Referensi Asli (Mode Demo)", use_container_width=True)

        elif view_mode == "Kanvas Perbandingan":
            st.image(
                rec["comparison"],
                caption=f"Perbandingan Sebelum & Sesudah — {title_label}",
                use_container_width=True,
            )

        else:
            z1, z2, z3 = st.columns(3)
            x_pct = z1.slider("Posisi Horizontal (%)", 10, 90, 50, 5, key=f"zx_{p_num}")
            y_pct = z2.slider("Posisi Vertikal (%)", 10, 90, 50, 5, key=f"zy_{p_num}")
            box_pct = z3.slider("Ukuran Area Crop (%)", 10, 50, 25, 5, key=f"zb_{p_num}")

            z_cols = st.columns(3 if demo_mode else 2)
            z_cols[0].image(
                crop_closeup(rec["before_bicubic"], x_pct, y_pct, box_pct),
                caption="Close-Up Sebelum Restorasi",
                use_container_width=True,
            )
            z_cols[1].image(
                crop_closeup(rec["after_srgan"], x_pct, y_pct, box_pct),
                caption="Close-Up Sesudah Restorasi (SRGAN 4x)",
                use_container_width=True,
            )
            if demo_mode:
                z_cols[2].image(
                    crop_closeup(rec["original"], x_pct, y_pct, box_pct),
                    caption="Close-Up Referensi Asli",
                    use_container_width=True,
                )

        st.markdown("---")
        dl_col_sr, dl_col_cmp = st.columns(2)

        # --- 1 Tombol Unduh Hasil Restorasi (PNG, JPG, TIFF, PDF) ---
        with dl_col_sr:
            sr_sel, sr_btn = st.columns([1, 2])
            sr_fmt = sr_sel.selectbox(
                "Format Hasil",
                options=["PNG", "JPG", "TIFF", "PDF"],
                key=f"sr_fmt_{p_num}",
                label_visibility="collapsed",
            )
            sr_bytes, sr_fname, sr_mime = export_payload(
                [rec["after_srgan"]],
                fmt=sr_fmt,
                base_filename=f"{base_stem}_hal{p_num}_restorasi",
                dpi_value=dpi * SCALE,
            )
            sr_btn.download_button(
                f"⬇️ Unduh Hasil Restorasi ({sr_fmt})",
                data=sr_bytes,
                file_name=sr_fname,
                mime=sr_mime,
                key=f"dl_sr_{p_num}",
            )

        # --- 1 Tombol Unduh Perbandingan Sebelum & Sesudah (PNG, JPG, TIFF, PDF) ---
        with dl_col_cmp:
            cmp_sel, cmp_btn = st.columns([1, 2])
            cmp_fmt = cmp_sel.selectbox(
                "Format Perbandingan",
                options=["PNG", "JPG", "TIFF", "PDF"],
                key=f"cmp_fmt_{p_num}",
                label_visibility="collapsed",
            )
            cmp_bytes, cmp_fname, cmp_mime = export_payload(
                [rec["comparison"]],
                fmt=cmp_fmt,
                base_filename=f"{base_stem}_hal{p_num}_perbandingan",
                dpi_value=dpi * SCALE,
            )
            cmp_btn.download_button(
                f"📊 Unduh Perbandingan ({cmp_fmt})",
                data=cmp_bytes,
                file_name=cmp_fname,
                mime=cmp_mime,
                key=f"dl_cmp_{p_num}",
            )

# ==============================================================================
# Unduhan Gabungan Seluruh Halaman (1 Tombol per Jenis jika > 1 Halaman)
# ==============================================================================
if len(page_records) > 1:
    st.divider()
    st.subheader("📦 Unduh Gabungan Seluruh Halaman (Berurutan)")
    all_sr = [r["after_srgan"] for r in page_records]
    all_cmp = [r["comparison"] for r in page_records]

    g1, g2 = st.columns(2)
    with g1:
        g1_sel, g1_btn = st.columns([1, 2])
        g1_fmt = g1_sel.selectbox(
            "Format Gabungan Hasil",
            options=["PDF", "TIFF"],
            key="all_sr_fmt",
            label_visibility="collapsed",
        )
        g1_bytes, g1_fname, g1_mime = export_payload(
            all_sr,
            fmt=g1_fmt,
            base_filename=f"{base_stem}_semua_restorasi",
            dpi_value=dpi * SCALE,
        )
        g1_btn.download_button(
            f"📄 Unduh Semua Hasil ({g1_fmt})",
            data=g1_bytes,
            file_name=g1_fname,
            mime=g1_mime,
            key="dl_all_sr",
        )

    with g2:
        g2_sel, g2_btn = st.columns([1, 2])
        g2_fmt = g2_sel.selectbox(
            "Format Gabungan Perbandingan",
            options=["PDF", "TIFF"],
            key="all_cmp_fmt",
            label_visibility="collapsed",
        )
        g2_bytes, g2_fname, g2_mime = export_payload(
            all_cmp,
            fmt=g2_fmt,
            base_filename=f"{base_stem}_semua_perbandingan",
            dpi_value=dpi * SCALE,
        )
        g2_btn.download_button(
            f"📑 Unduh Semua Perbandingan ({g2_fmt})",
            data=g2_bytes,
            file_name=g2_fname,
            mime=g2_mime,
            key="dl_all_cmp",
        )