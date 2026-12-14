"""Aplikasi Restorasi Buku Kuno berbasis SRGAN (offline).

Jalankan dari folder app_gan (folder yang berisi model.py dan checkpoints/):
    streamlit run app_restorasi.py

Seluruh proses (membaca PDF, restorasi, ekspor) berjalan di komputer sendiri.
Tidak ada API atau layanan cloud yang dipanggil.
"""
from __future__ import annotations

import base64
import csv
import io
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image

import iqa_core
import restorasi_core as core
from model import load_generator

HERE = Path(__file__).parent
CKPT_DIR = HERE / "checkpoints"

st.set_page_config(page_title="Restorasi Buku Kuno · SRGAN", page_icon="📖", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Gaya visual: kertas perkamen, tinta cokelat, aksen marun & emas.
# Font memakai serif bawaan sistem (Georgia) agar tidak perlu internet.
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
:root{--marun:#7C2D12;--emas:#A16207;--tinta:#2B1B12;--kertas:#F7F1E3;--kertas2:#EFE4CC;--garis:#D9C7A3;}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select{
  font-family: Georgia, "Iowan Old Style", "Palatino Linotype", "Times New Roman", serif !important;}
.block-container{padding-top:1.6rem; max-width:1400px;}
.hero{position:relative;border:1px solid var(--garis);border-radius:14px;padding:26px 30px;
  background:linear-gradient(135deg,#FBF6EA 0%,#F1E4C6 100%);box-shadow:0 2px 0 var(--garis),0 10px 30px rgba(43,27,18,.08);}
.hero:before{content:"";position:absolute;inset:8px;border:1px dashed rgba(161,98,7,.35);border-radius:10px;pointer-events:none;}
.hero h1{font-size:2.05rem;margin:0 0 4px 0;color:var(--tinta);letter-spacing:.3px;display:flex;gap:12px;align-items:center;}
.hero p{margin:0;color:#5B4636;font-size:1.02rem;line-height:1.55;max-width:900px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border-radius:999px;font-size:.86rem;
  border:1px solid var(--garis);background:#FFFDF7;color:var(--tinta);}
.chip.ok{border-color:#3F6212;color:#3F6212;background:#F3F8E8;}
.chip.warn{border-color:#9A3412;color:#9A3412;background:#FFF4EC;}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:18px 0 6px 0;}
.step{border:1px solid var(--garis);border-radius:10px;padding:10px 14px;background:#FFFDF7;color:#6B5444;font-size:.92rem;}
.step b{display:block;color:var(--tinta);font-size:1rem;}
.step.on{border-color:var(--marun);box-shadow:inset 4px 0 0 var(--marun);color:var(--tinta);}
.step.done{border-color:#3F6212;box-shadow:inset 4px 0 0 #3F6212;}
.card{border:1px solid var(--garis);border-radius:12px;padding:14px 16px;background:#FFFDF7;height:100%;}
.card .k{font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;color:#7A6250;}
.card .v{font-size:1.45rem;color:var(--tinta);margin-top:2px;}
.card .d{font-size:.85rem;margin-top:2px;}
.up{color:#3F6212}.down{color:#9A3412}
.ornament{text-align:center;color:var(--emas);letter-spacing:.6em;margin:6px 0 2px 0;font-size:.9rem;}
.caption{font-size:.88rem;color:#6B5444;text-align:center;margin-top:4px;}
.note{border-left:4px solid var(--emas);background:#FFF9EA;padding:10px 14px;border-radius:6px;color:#4A3628;font-size:.93rem;}
div[data-testid="stSidebar"]{border-right:1px solid var(--garis);}
div[role="radiogroup"][aria-label="Bagian"]{gap:6px;flex-wrap:wrap;}
div[role="radiogroup"][aria-label="Bagian"] label{border:1px solid var(--garis);border-radius:999px;padding:6px 14px;
  background:#FFFDF7;cursor:pointer;min-height:40px;transition:background .15s,border-color .15s;}
div[role="radiogroup"][aria-label="Bagian"] label:has(input:checked){background:var(--marun);border-color:var(--marun);}
div[role="radiogroup"][aria-label="Bagian"] label:has(input:checked) p{color:#FFFDF7 !important;}
div[role="radiogroup"][aria-label="Bagian"] label > div:first-child{display:none;}
button:focus-visible, [role="tab"]:focus-visible{outline:3px solid var(--emas) !important; outline-offset:2px;}
@media (max-width: 900px){.steps{grid-template-columns:repeat(2,1fr);} .hero h1{font-size:1.5rem;}}
@media (prefers-reduced-motion: reduce){*{transition:none !important; animation:none !important;}}
</style>
""", unsafe_allow_html=True)

BOOK_SVG = ('<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#7C2D12" '
            'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/>'
            '<path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/></svg>')


# --------------------------------------------------------------------------- #
# Kompatibilitas antar versi Streamlit
# --------------------------------------------------------------------------- #
def show_image(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def download(label, data, file_name, mime, key, primary=False):
    kwargs = dict(label=label, data=data, file_name=file_name, mime=mime, key=key,
                  type="primary" if primary else "secondary")
    try:
        st.download_button(on_click="ignore", **kwargs)  # tidak memuat ulang halaman
    except TypeError:
        st.download_button(**kwargs)


def card(title, value, delta=None, good=None):
    cls = "" if good is None else ("up" if good else "down")
    d = f'<div class="d {cls}">{delta}</div>' if delta else ""
    st.markdown(f'<div class="card"><div class="k">{title}</div><div class="v">{value}</div>{d}</div>',
                unsafe_allow_html=True)


def to_b64(img: Image.Image, max_w=1400) -> str:
    im = core.limit_size(img, max_w)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def before_after_slider(before: Image.Image, after: Image.Image, key: str):
    """Penggeser sebelum/sesudah. HTML+JS lokal, tanpa library dari internet."""
    b = before.resize(after.size, Image.BICUBIC) if before.size != after.size else before
    ratio = after.height / after.width
    html = f"""
    <div id="ba" style="position:relative;width:100%;aspect-ratio:{after.width}/{after.height};
         overflow:hidden;border-radius:10px;border:1px solid #D9C7A3;background:#EFE4CC;user-select:none;
         touch-action:none;cursor:ew-resize;font-family:Georgia,serif" tabindex="0"
         role="slider" aria-label="Geser untuk membandingkan sebelum dan sesudah" aria-valuemin="0"
         aria-valuemax="100" aria-valuenow="50">
      <img src="data:image/jpeg;base64,{to_b64(after)}" alt="Sesudah restorasi"
           style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain">
      <div id="clip" style="position:absolute;inset:0;clip-path:inset(0 50% 0 0)">
        <img src="data:image/jpeg;base64,{to_b64(b)}" alt="Sebelum restorasi"
             style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain"></div>
      <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:3px;background:#A16207;
           box-shadow:0 0 0 1px #FFFDF7"></div>
      <div id="knob" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:44px;height:44px;
           border-radius:50%;background:#7C2D12;color:#FFFDF7;display:flex;align-items:center;justify-content:center;
           font-size:18px;box-shadow:0 2px 8px rgba(0,0,0,.25)">&#8596;</div>
      <span style="position:absolute;left:10px;top:10px;background:rgba(43,27,18,.75);color:#FFFDF7;
            padding:3px 10px;border-radius:999px;font-size:13px">Sebelum</span>
      <span style="position:absolute;right:10px;top:10px;background:rgba(124,45,18,.9);color:#FFFDF7;
            padding:3px 10px;border-radius:999px;font-size:13px">Sesudah</span>
    </div>
    <script>
      const box=document.getElementById('ba'),clip=document.getElementById('clip'),
            bar=document.getElementById('bar'),knob=document.getElementById('knob');
      let drag=false;
      function setP(p){{p=Math.max(0,Math.min(100,p));clip.style.clipPath='inset(0 '+(100-p)+'% 0 0)';
        bar.style.left=p+'%';knob.style.left=p+'%';box.setAttribute('aria-valuenow',Math.round(p));}}
      function fromEvt(e){{const r=box.getBoundingClientRect();setP((e.clientX-r.left)/r.width*100);}}
      box.addEventListener('pointerdown',e=>{{drag=true;box.setPointerCapture(e.pointerId);fromEvt(e);}});
      box.addEventListener('pointermove',e=>{{if(drag)fromEvt(e);}});
      box.addEventListener('pointerup',()=>drag=false);
      box.addEventListener('keydown',e=>{{const v=+box.getAttribute('aria-valuenow');
        if(e.key==='ArrowLeft')setP(v-5); if(e.key==='ArrowRight')setP(v+5);}});
    </script>"""
    components.html(html, height=int(min(1100, 980 * ratio)) + 12)


# --------------------------------------------------------------------------- #
# GPU & model
# --------------------------------------------------------------------------- #
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_NAME = torch.cuda.get_device_name(0)
elif os.environ.get("SR_ALLOW_CPU") == "1":
    DEVICE, DEVICE_NAME = torch.device("cpu"), "CPU (mode uji coba)"
else:
    st.error("GPU NVIDIA (CUDA) tidak terdeteksi. Jalankan `nvidia-smi` dan `python cek_gpu.py` untuk diagnosis.")
    st.stop()

WEIGHTS = sorted(p.name for p in CKPT_DIR.glob("generator*.pth"))
if not WEIGHTS:
    st.error("Folder checkpoints/ belum berisi bobot generator (*.pth). Jalankan training terlebih dahulu.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model dari disk lokal...")
def get_model(name: str, device_type: str):
    model = load_generator(str(CKPT_DIR / name), torch.device(device_type))
    return model, sum(p.numel() for p in model.parameters())


WEIGHT_HELP = {
    "generator_buku.pth": "SRGAN khusus buku, tahap GAN (model utama)",
    "generator_buku_pretrain.pth": "SRGAN khusus buku, tahap 1 (L1, tanpa diskriminator)",
    "generator.pth": "SRGAN foto umum (dilatih pada foto bersih)",
    "generator_pretrain.pth": "SRGAN foto umum, tahap 1",
}


def weight_label(n):
    return f"{n} — {WEIGHT_HELP[n]}" if n in WEIGHT_HELP else n


ss = st.session_state
ss.setdefault("results", [])
ss.setdefault("run_sig", None)
ss.setdefault("compare", None)
ss.setdefault("exports", {})
ss.setdefault("iqa", None)

# --------------------------------------------------------------------------- #
# Sidebar: pengaturan
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Model lokal")
    default_w = WEIGHTS.index("generator_buku.pth") if "generator_buku.pth" in WEIGHTS else 0
    weight = st.selectbox("Bobot generator", WEIGHTS, index=default_w, format_func=weight_label)
    model, n_params = get_model(weight, DEVICE.type)
    st.caption(f"{n_params/1e6:.2f} juta parameter · perbesaran 4× · {DEVICE_NAME}")

    st.markdown("### Ukuran & kecepatan")
    max_side = st.slider("Batas sisi terpanjang input (px)", 128, 2048, 1536, 64,
                         help="Input lebih besar dari ini diperkecil dulu. Output = 4× nilai ini. "
                              "Makin besar makin detail, tetapi makin lama.")
    tile = st.select_slider("Ukuran potongan (tile)", options=[96, 128, 192, 256, 320], value=192,
                            help="Gambar diproses per potongan agar memori GPU cukup.")
    overlap = st.select_slider("Tumpang tindih antar potongan", options=[8, 16, 24, 32], value=16,
                               help="Mencegah garis sambungan antar potongan.")

    st.markdown("### Sentuhan akhir")
    preset_name = st.selectbox("Preset", list(core.PRESETS), index=1,
                               help="Filter klasik setelah model, bukan bagian dari model. "
                                    "Pilih 'Tanpa sentuhan' untuk melihat hasil model murni.")
    p = core.PRESETS[preset_name]
    with st.expander("Atur manual"):
        finish = core.Finish(
            denoise=st.select_slider("Reduksi noise (median)", [0, 3, 5], value=p.denoise),
            despeckle=st.slider("Hapus bintik kecil", 0.0, 1.0, p.despeckle, 0.05),
            contrast=st.slider("Kontras tinta", 0.7, 1.6, p.contrast, 0.05),
            brightness=st.slider("Kecerahan kertas", 0.8, 1.3, p.brightness, 0.05),
            sharpen=st.slider("Penajaman tambahan (%)", 0, 150, p.sharpen, 10),
            tone=st.selectbox("Nada warna", ["Asli", "Hitam-putih", "Sepia lembut", "Kertas bersih"],
                              index=["Asli", "Hitam-putih", "Sepia lembut", "Kertas bersih"].index(p.tone)),
        )

    st.markdown("### Sumber PDF")
    dpi_auto = st.toggle("DPI otomatis (ikuti resolusi scan)", value=True,
                         help="Halaman PDF dirender seukuran gambar scan di dalamnya, jadi tidak ada detail "
                              "yang hilang sebelum masuk model. Matikan untuk mengatur DPI manual.")
    pdf_dpi = "auto" if dpi_auto else st.slider("DPI render PDF", 48, 600, 200, 12)

    st.markdown("### Mode uji")
    test_mode = st.toggle("Simulasi kerusakan (punya referensi bersih)", value=False,
                          help="Gambar yang diunggah dianggap BERSIH, lalu dirusak buatan (buram, pudar, "
                               "noise, goresan, JPEG) dan diperkecil 4×. Hasil restorasi bisa diukur "
                               "dengan PSNR/SSIM terhadap aslinya.")
    sim_scratch = st.checkbox("Tambahkan goresan", value=True, disabled=not test_mode)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
has_results = bool(ss.results)
st.markdown(f"""
<div class="hero">
  <h1>{BOOK_SVG} Restorasi Buku Kuno</h1>
  <p>Perbaiki ilustrasi, foto, dan halaman hasil scan buku lama yang buram, beresolusi rendah,
     berbintik, atau bergores. Model SRGAN dijalankan sepenuhnya di komputer ini, lalu hasilnya
     dapat diekspor ke PNG, JPG, TIFF, atau satu PDF multi-halaman.</p>
  <div class="chips">
    <span class="chip ok">● Offline: tanpa API & cloud</span>
    <span class="chip {'ok' if DEVICE.type=='cuda' else 'warn'}">GPU: {DEVICE_NAME}</span>
    <span class="chip">Model: {weight}</span>
    <span class="chip">Perbesaran 4×</span>
    <span class="chip {'warn' if test_mode else 'ok'}">{'MODE UJI: input dirusak & diperkecil 4×' if test_mode else 'Mode restorasi scan asli'}</span>
  </div>
</div>
<div class="steps" aria-label="Alur kerja">
  <div class="step done"><b>1 · Unggah</b>Gambar atau PDF</div>
  <div class="step done"><b>2 · Atur</b>Model & sentuhan akhir</div>
  <div class="step {'done' if has_results else 'on'}"><b>3 · Restorasi</b>Proses di GPU lokal</div>
  <div class="step {'on' if has_results else ''}"><b>4 · Bandingkan & ekspor</b>PNG · JPG · TIFF · PDF</div>
</div>
""", unsafe_allow_html=True)

if test_mode:
    st.warning("**Mode uji aktif.** Gambar yang diunggah sengaja DIRUSAK dan DIPERKECIL 4× sebelum direstorasi, "
               "hanya untuk menghitung PSNR/SSIM. Untuk merestorasi scan asli dengan kualitas penuh, matikan "
               "**Simulasi kerusakan** di sidebar bagian Mode uji.")

# --------------------------------------------------------------------------- #
# Unggah
# --------------------------------------------------------------------------- #
files = st.file_uploader("Unggah hasil scan / foto halaman buku kuno (boleh banyak file, gambar atau PDF)",
                         type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "pdf"],
                         accept_multiple_files=True,
                         help="Urutan halaman hasil = urutan file di daftar ini, lalu urutan halaman di dalam PDF.")

if not files:
    st.markdown('<div class="note">Unggah satu atau beberapa gambar, atau PDF buku. Untuk PDF, '
                'kamu bisa memilih halaman tertentu (misalnya <b>1-3, 7</b>) sebelum memulai.</div>',
                unsafe_allow_html=True)
    st.stop()

file_data = [(f.name, f.getvalue()) for f in files]
ranges = {}
with st.expander(f"Urutan & halaman ({len(files)} file)", expanded=any(n.lower().endswith('.pdf') for n, _ in file_data)):
    for i, (name, data) in enumerate(file_data, 1):
        if name.lower().endswith(".pdf"):
            n = core.pdf_page_count(data)
            c1, c2 = st.columns([3, 2])
            info = core.pdf_page_info(data)
            c1.markdown(f"**{i}. {name}** · PDF {n} halaman · {info}")
            ranges[name] = c2.text_input("Halaman", value="", placeholder=f"semua (1-{n}), contoh 1-3,5",
                                         key=f"rng_{i}_{name}", label_visibility="collapsed")
        else:
            st.markdown(f"**{i}. {name}** · gambar")

try:
    pages = core.load_pages(file_data, dpi=pdf_dpi, ranges=ranges)
except ValueError:
    st.error("Format rentang halaman tidak valid. Contoh yang benar: 1-3,5")
    st.stop()
if not pages:
    st.warning("Tidak ada halaman yang dipilih.")
    st.stop()

sig = (tuple((n, len(d)) for n, d in file_data), tuple(sorted(ranges.items())), pdf_dpi, weight,
       max_side, tile, overlap, test_mode, sim_scratch)

c1, c2 = st.columns([3, 1])
c1.markdown(f"**{len(pages)} halaman** siap direstorasi · input maksimal {max_side} px → output hingga "
            f"{max_side*4} px")
start = c2.button(f"Mulai restorasi ({len(pages)} halaman)", type="primary", width="stretch")
if ss.results and ss.run_sig != sig and not start:
    st.info("Pengaturan atau file berubah sejak restorasi terakhir. Tekan **Mulai restorasi** untuk memperbarui hasil. "
            "Sentuhan akhir diterapkan langsung tanpa memproses ulang.")

if start:
    results = []
    overall = st.progress(0.0, text="Menyiapkan...")
    for i, pg in enumerate(pages):
        ref = None
        inp = pg.image
        if test_mode:
            ref = core.limit_size(pg.image, max_side * core.SCALE)
            ref = ref.crop((0, 0, ref.width - ref.width % 4, ref.height - ref.height % 4))
            inp = core.simulate_damage(ref, seed=i, scratches=sim_scratch)
        inp = core.limit_size(inp, max_side)

        def prog(f, i=i):
            overall.progress((i + f) / len(pages), text=f"Halaman {i+1} dari {len(pages)} · {pg.label} · {int(f*100)}%")

        raw, sec = core.timed_restore(model, inp, DEVICE, tile, overlap, prog)
        results.append(core.Result(pg.label, weight, inp, raw, raw, sec, ref,
                                   metrics={"Ukuran sumber": f"{pg.image.width}×{pg.image.height}"}))
    overall.empty()
    ss.results, ss.run_sig, ss.exports, ss.compare, ss.iqa = results, sig, {}, None, None
    st.rerun()  # tampilkan ulang dengan status langkah yang benar

if not ss.results:
    st.stop()

# Sentuhan akhir diterapkan pada hasil model (cepat, tanpa memanggil model lagi)
results = ss.results
for r in results:
    r.final = r.raw if core.is_identity(finish) else core.apply_finish(r.raw, finish)

labels = [f"{i+1}. {r.label}" for i, r in enumerate(results)]
st.markdown('<div class="ornament">❦ ❦ ❦</div>', unsafe_allow_html=True)
# Navigasi memakai radio (bukan st.tabs) supaya tab yang aktif tidak kembali ke awal
# setiap kali tombol ditekan.
NAV = ["Sebelum & sesudah", "Galeri halaman", "Bandingkan model", "Ukur kualitas", "Ekspor", "Laporan uji"]
nav = st.radio("Bagian", NAV, horizontal=True, key="nav", label_visibility="collapsed")
st.markdown("<hr style='margin:4px 0 14px 0;border-color:#D9C7A3'>", unsafe_allow_html=True)


def bicubic_of(r):
    return r.input_img.resize(r.final.size, Image.BICUBIC)


def fmt(x, nd=1):
    return "∞" if x == float("inf") else f"{x:,.{nd}f}".replace(",", " ")


# --------------------------------------------------------------------------- #
# Tab 1: sebelum & sesudah
# --------------------------------------------------------------------------- #
if nav == "Sebelum & sesudah":
    idx = st.selectbox("Halaman", range(len(results)), format_func=lambda i: labels[i], key="view_idx")
    r = results[idx]
    before = bicubic_of(r)

    nr_b, nr_a = core.no_reference_metrics(before), core.no_reference_metrics(r.final)
    cols = st.columns(5)
    with cols[0]:
        card("Waktu restorasi", f"{r.seconds:.2f} s", f"{DEVICE.type.upper()} · {r.model_name}")
    with cols[1]:
        src = r.metrics.get("Ukuran sumber", "?")
        card("Ukuran", f"{r.final.width}×{r.final.height}",
             f"input {r.input_img.width}×{r.input_img.height} · sumber {src} px",
             None if r.reference is None else False)
    with cols[2]:
        d = nr_a["Ketajaman"] / max(nr_b["Ketajaman"], 1e-9)
        card("Ketajaman tepi", fmt(nr_a["Ketajaman"], 0), f"{d:.1f}× dibanding bicubic", d >= 1)
    with cols[3]:
        d = nr_a["Noise"] - nr_b["Noise"]
        card("Estimasi noise", fmt(nr_a["Noise"], 2), f"{d:+.2f} dibanding bicubic", d <= 0)
    with cols[4]:
        if r.reference is not None:
            m_a, m_b = core.reference_metrics(r.final, r.reference), core.reference_metrics(before, r.reference)
            card("PSNR / SSIM", f"{fmt(m_a['PSNR (dB)'],2)} / {m_a['SSIM']:.3f}",
                 f"bicubic {fmt(m_b['PSNR (dB)'],2)} / {m_b['SSIM']:.3f}", m_a["PSNR (dB)"] >= m_b["PSNR (dB)"])
        else:
            card("PSNR / SSIM", "—", "butuh referensi (aktifkan Mode uji)")

    st.write("")
    mode = st.radio("Tampilan", ["Geser sebelum/sesudah", "Berdampingan", "Kaca pembesar"],
                    horizontal=True, key="view_mode")
    if mode == "Geser sebelum/sesudah":
        before_after_slider(before, r.final, key=f"ba{idx}")
        st.markdown('<div class="caption">Geser pegangan (atau tombol panah kiri/kanan) untuk membandingkan. '
                    '"Sebelum" adalah input yang diperbesar bicubic ke ukuran yang sama.</div>',
                    unsafe_allow_html=True)
    elif mode == "Berdampingan":
        cs = st.columns(3 if r.reference is not None else 2)
        with cs[0]:
            tag = "input dirusak (mode uji)" if r.reference is not None else "input"
            show_image(r.input_img, f"Sebelum · {tag} {r.input_img.width}×{r.input_img.height}")
        with cs[1]:
            show_image(r.final, f"Sesudah · SRGAN {r.final.width}×{r.final.height}")
        if r.reference is not None:
            with cs[2]:
                show_image(r.reference, "Referensi bersih (Mode uji)")
    else:
        z1, z2, z3 = st.columns(3)
        cx = z1.slider("Posisi horizontal (%)", 0, 100, 50, key="zx")
        cy = z2.slider("Posisi vertikal (%)", 0, 100, 40, key="zy")
        frac = z3.select_slider("Perbesaran", options=[0.5, 0.33, 0.25, 0.15, 0.1], value=0.25,
                                format_func=lambda f: f"{1/f:.0f}×", key="zf")
        crops = [("Input asli (piksel)", r.input_img.resize(r.final.size, Image.NEAREST)),
                 ("Bicubic", before), ("Model murni", r.raw), ("Hasil akhir", r.final)]
        if r.reference is not None:
            crops.append(("Referensi", r.reference))
        cs = st.columns(len(crops))
        for c, (name, im) in zip(cs, crops):
            with c:
                show_image(core.zoom_crop(im, cx, cy, frac).resize((480, 480), Image.NEAREST), name)

    st.markdown("**Simpan hasil**")
    e1, e2, e3, e4, e5 = st.columns([1, 1, 1, 1, 1.3])
    one_fmt = e1.selectbox("Format", list(core.FORMATS) + ["PDF"], key="one_fmt", label_visibility="collapsed")
    base = core.safe_name(f"{idx+1:03d}_{r.label}")
    with e2:
        if one_fmt == "PDF":
            download("Unduh halaman ini (PDF)", core.pdf_bytes([r.final]), f"{base}_restorasi.pdf",
                     "application/pdf", key=f"dl1_{idx}_pdf", primary=True)
        else:
            ext, mime = core.FORMATS[one_fmt]
            download(f"Unduh halaman ini ({one_fmt})", core.image_bytes(r.final, one_fmt),
                     f"{base}_restorasi.{ext}", mime, key=f"dl1_{idx}_{one_fmt}", primary=True)
    with e3:
        sheet = core.comparison_sheet(r.input_img, r.final, f"{r.label} · {r.model_name} · {r.seconds:.2f} s")
        download("Lembar perbandingan (PNG)", core.image_bytes(sheet, "PNG"), f"{base}_perbandingan.png",
                 "image/png", key=f"dls_{idx}")
    with e4:
        download("Input asli (PNG)", core.image_bytes(r.input_img, "PNG"), f"{base}_input.png", "image/png",
                 key=f"dli_{idx}")
    with e5:
        if "pdf_all" not in ss.exports:
            if st.button(f"Buat PDF semua halaman ({len(results)})", width="stretch"):
                with st.spinner("Menyusun PDF..."):
                    ss.exports["pdf_all"] = core.pdf_bytes([x.final for x in results], dpi=300)
                st.rerun()
        else:
            download(f"Unduh PDF semua halaman ({len(results)})", ss.exports["pdf_all"],
                     "buku_restorasi.pdf", "application/pdf", key="dl_pdf_all", primary=True)

# --------------------------------------------------------------------------- #
# Tab 2: galeri
# --------------------------------------------------------------------------- #
if nav == "Galeri halaman":
    st.caption("Semua halaman sesuai urutan input. Urutan ini juga dipakai saat membuat PDF.")
    per_row = 4
    for start_i in range(0, len(results), per_row):
        cs = st.columns(per_row)
        for c, i in zip(cs, range(start_i, min(start_i + per_row, len(results)))):
            with c:
                show_image(core.limit_size(results[i].final, 600),
                           f"{i+1}. {results[i].label} · {results[i].seconds:.2f} s")

# --------------------------------------------------------------------------- #
# Tab 3: bandingkan model
# --------------------------------------------------------------------------- #
if nav == "Bandingkan model":
    st.markdown("Jalankan beberapa bobot pada **halaman yang sama** untuk membandingkan kualitas dan waktu.")
    m1, m2 = st.columns([3, 2])
    chosen = m1.multiselect("Bobot yang dibandingkan", WEIGHTS, default=WEIGHTS[:min(3, len(WEIGHTS))],
                            format_func=weight_label)
    cmp_idx = m2.selectbox("Halaman uji", range(len(results)), format_func=lambda i: labels[i], key="cmp_idx")
    if st.button("Jalankan perbandingan", disabled=not chosen):
        r = results[cmp_idx]
        rows, outs = [], []
        bar = st.progress(0.0)
        for j, wname in enumerate(chosen):
            mdl, _ = get_model(wname, DEVICE.type)
            core.timed_restore(mdl, r.input_img.crop((0, 0, min(64, r.input_img.width),
                                                      min(64, r.input_img.height))), DEVICE, tile, overlap)  # pemanasan GPU
            out, sec = core.timed_restore(mdl, r.input_img, DEVICE, tile, overlap)
            outs.append((wname, out, sec))
            bar.progress((j + 1) / len(chosen), text=f"{wname} selesai")
        bar.empty()
        ss.compare = (cmp_idx, outs)
    if ss.compare and ss.compare[0] < len(results):
        ci, outs = ss.compare
        r = results[ci]
        bic = bicubic_of(r)
        z1, z2, z3 = st.columns(3)
        cx = z1.slider("Posisi horizontal (%)", 0, 100, 50, key="czx")
        cy = z2.slider("Posisi vertikal (%)", 0, 100, 40, key="czy")
        frac = z3.select_slider("Perbesaran", options=[1.0, 0.5, 0.25, 0.15], value=0.25,
                                format_func=lambda f: "penuh" if f == 1 else f"{1/f:.0f}×", key="czf")
        panels = [("Bicubic (pembanding)", bic, None)] + [(w, o, s) for w, o, s in outs]
        if r.reference is not None:
            panels.append(("Referensi bersih", r.reference, None))
        cs = st.columns(len(panels))
        table = []
        for c, (name, im, sec) in zip(cs, panels):
            with c:
                view = im if frac == 1.0 else core.zoom_crop(im, cx, cy, frac).resize((480, 480), Image.NEAREST)
                show_image(view, name + (f" · {sec:.2f} s" if sec is not None else ""))
            row = {"Metode": name, "Waktu (s)": round(sec, 3) if sec is not None else None}
            row.update({k: round(v, 2) for k, v in core.no_reference_metrics(im).items()})
            if r.reference is not None and name != "Referensi bersih":
                row.update({k: round(v, 3) for k, v in core.reference_metrics(im, r.reference).items()})
            table.append(row)
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Waktu diukur setelah pemanasan GPU. Ketajaman (varians Laplacian) dan noise (Immerkær) "
                   "tidak memerlukan gambar referensi, tetapi penajaman berlebih juga menaikkan keduanya.")

# --------------------------------------------------------------------------- #
# Ukur kualitas: Metode 1 IQA-PyTorch + Metode 2 DeQA-Doc
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_iqa_metric(name: str, device_type: str):
    return iqa_core.create_pyiqa_metric(name, torch.device(device_type))


if nav == "Ukur kualitas":
    st.markdown("""
<div class="note">Kualitas <b>sebelum</b> (input) dan <b>sesudah</b> restorasi SRGAN diukur dengan dua metode.
<b>Metode 1 · IQA-PyTorch</b>: metrik kualitas gambar umum (MUSIQ, CLIP-IQA, NIQE, BRISQUE, ...; PSNR/SSIM/LPIPS
bila ada referensi di Mode uji). <b>Metode 2 · DeQA-Doc</b>: model AI visual-bahasa (mPLUG-Owl2-7B) khusus
kualitas <i>dokumen</i>, skor 1 (buruk) sampai 5 (sangat baik). Agar adil, "sebelum" diperbesar bicubic ke ukuran
"sesudah", lalu keduanya diperkecil ke ukuran evaluasi yang sama.</div>""", unsafe_allow_html=True)
    st.write("")
    has_ref = any(r.reference is not None for r in results)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Metode 1 · IQA-PyTorch")
        try:
            import pyiqa  # noqa: F401
            pyiqa_ok = True
        except ImportError:
            pyiqa_ok = False
            st.error("Library pyiqa belum terpasang. Jalankan `pip install pyiqa` di environment srgenai.")
        nr_sel = st.multiselect("Metrik tanpa referensi (no-reference)", list(iqa_core.NR_METRICS),
                                default=iqa_core.DEFAULT_NR, format_func=lambda k: iqa_core.NR_METRICS[k][0],
                                disabled=not pyiqa_ok)
        fr_sel = st.multiselect("Metrik dengan referensi (full-reference)", list(iqa_core.FR_METRICS),
                                default=iqa_core.DEFAULT_FR if has_ref else [],
                                format_func=lambda k: iqa_core.FR_METRICS[k][0],
                                disabled=not (pyiqa_ok and has_ref),
                                help="Hanya tersedia untuk hasil Mode uji, karena butuh gambar bersih.")
        eval_side = st.select_slider("Ukuran evaluasi (sisi terpanjang)", [512, 768, 1024, 1536], value=1024)
    with m2:
        st.markdown("#### Metode 2 · DeQA-Doc")
        cfg = iqa_core.load_config()
        status = iqa_core.deqa_status(cfg)
        deqa_ready = all(ok for _, ok, _ in status)
        for name, ok, info in status:
            st.markdown(f"{'✔' if ok else '✘'} **{name}** · <span style='color:#6B5444'>{info}</span>",
                        unsafe_allow_html=True)
        models = iqa_core.find_deqa_models(cfg["models_dir"])
        use_deqa = st.toggle("Jalankan DeQA-Doc", value=deqa_ready, disabled=not deqa_ready)
        deqa_model = st.selectbox("Model DeQA-Doc", models, format_func=lambda m: m.label,
                                  disabled=not models) if models else None
        with st.expander("Pengaturan lokasi DeQA-Doc"):
            new_cfg = {
                "python": st.text_input("Python environment deqa", cfg["python"]),
                "repo": st.text_input("Folder DeQA-Doc/DeQA-Score", cfg["repo"]),
                "models_dir": st.text_input("Folder bobot model", cfg["models_dir"]),
                "model_base": st.text_input("Model dasar mPLUG-Owl2 (hanya untuk LoRA)", cfg["model_base"]),
                "quant": st.selectbox("Presisi", ["4bit", "8bit", "fp16"],
                                      index=["4bit", "8bit", "fp16"].index(cfg.get("quant", "4bit")),
                                      help="Model 7B fp16 butuh sekitar 14 GB VRAM. RTX 4070 SUPER (12 GB) "
                                           "perlu 4bit atau 8bit."),
            }
            if st.button("Simpan pengaturan"):
                iqa_core.save_config(new_cfg)
                st.rerun()

    iqa_pages = st.multiselect("Halaman yang diukur", range(len(results)), default=list(range(len(results))),
                               format_func=lambda i: labels[i], key="iqa_pages")
    run_iqa = st.button("Jalankan pengukuran", type="primary",
                        disabled=not iqa_pages or not ((pyiqa_ok and (nr_sel or fr_sel)) or use_deqa))

    if run_iqa:
        rows = {i: {"No": i + 1, "Halaman": results[i].label} for i in iqa_pages}
        meta, warn = {}, []
        bar = st.progress(0.0, text="Menyiapkan...")
        pairs = {i: iqa_core.pair_for_measure(results[i].input_img, results[i].final, eval_side,
                                              results[i].reference) for i in iqa_pages}
        names = (nr_sel + fr_sel) if pyiqa_ok else []
        for k, name in enumerate(names):
            try:
                metric = get_iqa_metric(name, DEVICE.type)
            except Exception as e:  # noqa: BLE001
                warn.append(f"{name}: gagal dimuat ({e}). Jalankan siapkan_offline_iqa.py saat online.")
                continue
            label = (iqa_core.NR_METRICS.get(name) or iqa_core.FR_METRICS[name])[0]
            meta[label] = {"metode": "IQA-PyTorch", "lower": bool(metric.lower_better),
                           "jenis": "FR" if metric.metric_mode == "FR" else "NR"}
            for j, i in enumerate(iqa_pages):
                b, a_, ref = pairs[i]
                bar.progress((k + j / len(iqa_pages)) / max(1, len(names) + (2 if use_deqa else 0)),
                             text=f"IQA-PyTorch · {label} · halaman {i+1}")
                rows[i][f"{label} sebelum"] = iqa_core.pyiqa_score(metric, b, DEVICE, ref)
                rows[i][f"{label} sesudah"] = iqa_core.pyiqa_score(metric, a_, DEVICE, ref)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        if use_deqa and deqa_model is not None:
            items = []
            for i in iqa_pages:
                b, a_, _ = pairs[i]
                items += [(f"{i}|sebelum", b), (f"{i}|sesudah", a_)]
            base_frac = len(names) / max(1, len(names) + 2)

            def dprog(f, text):
                bar.progress(min(1.0, base_frac + f * (1 - base_frac)), text=text)

            dprog(0.0, "Memuat model DeQA-Doc (7B) di environment deqa... ini bisa 1-3 menit")
            try:
                out = iqa_core.run_deqa(items, iqa_core.load_config(), deqa_model, dprog, max_side=eval_side)
                meta["DeQA-Doc"] = {"metode": "DeQA-Doc", "lower": False, "jenis": "NR"}
                for key, v in out.items():
                    i, kind = key.split("|")
                    rows[int(i)][f"DeQA-Doc {kind}"] = v["score"]
                    rows[int(i)][f"_probs_{kind}"] = v["probs"]
            except Exception as e:  # noqa: BLE001
                warn.append(str(e))
        bar.empty()
        ss.iqa = {"rows": [rows[i] for i in iqa_pages], "meta": meta, "warn": warn, "side": eval_side}

    if ss.iqa:
        res = ss.iqa
        for w in res["warn"]:
            st.warning(w)
        if res["meta"]:
            st.markdown("#### Ringkasan")
            summary = []
            for label, m in res["meta"].items():
                pb = [r.get(f"{label} sebelum") for r in res["rows"]]
                pa = [r.get(f"{label} sesudah") for r in res["rows"]]
                ok = [(x, y) for x, y in zip(pb, pa) if x is not None and y is not None]
                better = sum((y < x) if m["lower"] else (y > x) for x, y in ok)
                mb, ma = iqa_core.mean(pb), iqa_core.mean(pa)
                summary.append({"Metode": m["metode"], "Metrik": label, "Jenis": m["jenis"],
                                "Lebih baik bila": "lebih rendah" if m["lower"] else "lebih tinggi",
                                "Rata-rata sebelum": round(mb, 4), "Rata-rata sesudah": round(ma, 4),
                                "Selisih": round(ma - mb, 4), "Halaman membaik": f"{better}/{len(ok)}"})
            cols = st.columns(min(4, len(summary)))
            for c, s in zip(cols * 10, summary):
                with c:
                    good = (s["Selisih"] < 0) if s["Lebih baik bila"] == "lebih rendah" else (s["Selisih"] > 0)
                    card(f"{s['Metode']} · {s['Metrik']}", f"{s['Rata-rata sebelum']:.3f} → {s['Rata-rata sesudah']:.3f}",
                         f"{s['Halaman membaik']} halaman membaik ({s['Lebih baik bila']})", good)
            st.write("")
            st.dataframe(summary, hide_index=True, width="stretch")

            st.markdown("#### Detail per halaman")
            detail = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                       if not k.startswith("_")} for r in res["rows"]]
            st.dataframe(detail, hide_index=True, width="stretch")

            if "DeQA-Doc" in res["meta"]:
                st.markdown("#### Distribusi level DeQA-Doc")
                pi = st.selectbox("Halaman", range(len(res["rows"])),
                                  format_func=lambda i: f"{res['rows'][i]['No']}. {res['rows'][i]['Halaman']}",
                                  key="deqa_pi")
                r0 = res["rows"][pi]
                lv = ["bad", "poor", "fair", "good", "excellent"]
                st.bar_chart({"Level": lv * 2,
                              "Probabilitas": [r0.get("_probs_sebelum", {}).get(x, 0) for x in lv] +
                                              [r0.get("_probs_sesudah", {}).get(x, 0) for x in lv],
                              "Kondisi": ["sebelum"] * 5 + ["sesudah"] * 5},
                             x="Level", y="Probabilitas", color="Kondisi", stack=False)
                st.caption("Skor DeQA-Doc = Σ probabilitas × bobot level (bad=1 ... excellent=5).")

            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in detail for k in r)))
            w.writeheader()
            w.writerows(detail)
            download("Unduh hasil pengukuran (CSV)", buf.getvalue().encode("utf-8-sig"),
                     "hasil_pengukuran_kualitas.csv", "text/csv", key="dl_iqa_csv")
            st.markdown(f"""<div class="note"><b>Catatan.</b> Ukuran evaluasi {res['side']} px. Metrik
no-reference dan DeQA-Doc menilai "seberapa baik gambar terlihat" tanpa gambar asli bersih; nilainya bisa
naik karena penajaman atau detail buatan GAN, sehingga tetap perlu dicocokkan dengan pengamatan visual.
NIQE dan BRISQUE dilatih pada foto alami, sehingga untuk halaman penuh teks hasilnya kurang mewakili.
DeQA-Doc dijalankan dalam presisi yang dipilih (misalnya 4-bit); skornya bisa sedikit berbeda dari
versi fp16 di paper.</div>""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Tab 4: ekspor
# --------------------------------------------------------------------------- #
if nav == "Ekspor":
    st.markdown("Pilih format, lalu **siapkan** file. Urutan halaman mengikuti urutan input.")
    x1, x2, x3, x4 = st.columns(4)
    exp_fmt = x1.radio("Format gambar", list(core.FORMATS), horizontal=True, key="exp_fmt")
    jpg_q = x2.slider("Kualitas JPG", 60, 100, 92, disabled=exp_fmt != "JPG")
    exp_dpi = x3.number_input("DPI berkas", 72, 1200, 300, 50)
    which = x4.radio("Isi", ["Hasil akhir", "Model murni"], horizontal=True,
                     help="'Model murni' = tanpa sentuhan akhir.")
    pick = (lambda r: r.final) if which == "Hasil akhir" else (lambda r: r.raw)
    sel = st.multiselect("Halaman yang diekspor (urutan tetap mengikuti input)", range(len(results)),
                         default=list(range(len(results))), format_func=lambda i: labels[i])
    sel = sorted(sel)

    b1, b2, b3, b4 = st.columns(4)
    if b1.button(f"Siapkan ZIP gambar ({exp_fmt})", width="stretch", disabled=not sel):
        ext, _ = core.FORMATS[exp_fmt]
        entries = [(f"{core.safe_name(f'{i+1:03d}_{results[i].label}')}.{ext}",
                    core.image_bytes(pick(results[i]), exp_fmt, jpg_q, exp_dpi)) for i in sel]
        ss.exports["zip"] = (core.zip_bytes(entries), f"restorasi_{exp_fmt.lower()}.zip")
    if b2.button("Siapkan PDF gabungan", type="primary", width="stretch", disabled=not sel):
        ss.exports["pdf"] = (core.pdf_bytes([pick(results[i]) for i in sel], dpi=exp_dpi),
                             "buku_restorasi.pdf")
    if b3.button("Siapkan PDF perbandingan", width="stretch", disabled=not sel):
        sheets = [core.comparison_sheet(results[i].input_img, pick(results[i]),
                                        f"{i+1}. {results[i].label} · {results[i].seconds:.2f} s") for i in sel]
        ss.exports["cmp"] = (core.pdf_bytes(sheets, dpi=150), "perbandingan_sebelum_sesudah.pdf")

    if b4.button("Siapkan paket evaluasi (IQA)", width="stretch", disabled=not sel,
                 help="ZIP berisi folder sebelum/, sesudah/, dan referensi/ (Mode uji) dalam PNG, "
                      "untuk diukur dengan ukur_kualitas.py (IQA-PyTorch)."):
        entries = []
        for i in sel:
            name = core.safe_name(f"{i+1:03d}_{results[i].label}") + ".png"
            entries.append((f"sebelum/{name}", core.image_bytes(results[i].input_img, "PNG")))
            entries.append((f"sesudah/{name}", core.image_bytes(pick(results[i]), "PNG")))
            if results[i].reference is not None:
                entries.append((f"referensi/{name}", core.image_bytes(results[i].reference, "PNG")))
        ss.exports["eval"] = (core.zip_bytes(entries), "paket_evaluasi.zip")

    d1, d2, d3, d4 = st.columns(4)
    for col, key, mime, label in ((d1, "zip", "application/zip", "Unduh ZIP"),
                                  (d2, "pdf", "application/pdf", "Unduh PDF gabungan"),
                                  (d3, "cmp", "application/pdf", "Unduh PDF perbandingan"),
                                  (d4, "eval", "application/zip", "Unduh paket evaluasi")):
        if key in ss.exports:
            data, name = ss.exports[key]
            with col:
                download(f"{label} · {len(data)/1e6:.1f} MB", data, name, mime, key=f"dlx_{key}", primary=True)
    if "pdf" in ss.exports:
        st.success(f"PDF gabungan berisi {len(sel)} halaman, urutan: " +
                   " → ".join(str(i + 1) for i in sel))

# --------------------------------------------------------------------------- #
# Tab 5: laporan uji
# --------------------------------------------------------------------------- #
if nav == "Laporan uji":
    rows = []
    for i, r in enumerate(results):
        b = bicubic_of(r)
        nb, na = core.no_reference_metrics(b), core.no_reference_metrics(r.final)
        row = {"No": i + 1, "Halaman": r.label, "Input (px)": f"{r.input_img.width}×{r.input_img.height}",
               "Output (px)": f"{r.final.width}×{r.final.height}", "Waktu (s)": round(r.seconds, 3),
               "Ketajaman bicubic": round(nb["Ketajaman"], 1), "Ketajaman hasil": round(na["Ketajaman"], 1),
               "Noise bicubic": round(nb["Noise"], 2), "Noise hasil": round(na["Noise"], 2)}
        if r.reference is not None:
            mb, ma = core.reference_metrics(b, r.reference), core.reference_metrics(r.final, r.reference)
            row.update({"PSNR bicubic": round(mb["PSNR (dB)"], 2), "PSNR hasil": round(ma["PSNR (dB)"], 2),
                        "SSIM bicubic": round(mb["SSIM"], 4), "SSIM hasil": round(ma["SSIM"], 4)})
        rows.append(row)

    total = sum(r.seconds for r in results)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        card("Jumlah halaman", str(len(results)))
    with s2:
        card("Total waktu", f"{total:.2f} s")
    with s3:
        card("Rata-rata / halaman", f"{total/len(results):.2f} s")
    with s4:
        mp = sum(r.final.width * r.final.height for r in results) / 1e6
        card("Kecepatan", f"{mp/total:.1f} MP/s" if total else "—", "megapiksel output per detik")

    st.dataframe(rows, hide_index=True, width="stretch")
    st.bar_chart({"Halaman": [str(r["No"]) for r in rows], "Waktu (s)": [r["Waktu (s)"] for r in rows]},
                 x="Halaman", y="Waktu (s)", color="#7C2D12", x_label="Halaman ke-", y_label="detik")

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    download("Unduh tabel uji (CSV)", buf.getvalue().encode("utf-8-sig"), "hasil_uji_restorasi.csv",
             "text/csv", key="dl_csv")

    st.markdown("""
<div class="note"><b>Cara membaca dan keterbatasan evaluasi.</b> Pada scan buku asli tidak ada gambar
referensi yang bersih, sehingga PSNR dan SSIM <i>tidak dapat</i> dihitung. Yang tersedia hanya metrik
tanpa referensi: <b>ketajaman</b> (varians Laplacian) dan <b>estimasi noise</b> (Immerkær). Keduanya
hanya indikasi: penajaman berlebih dan detail palsu (halusinasi GAN) juga menaikkan ketajaman, dan
tepi yang lebih tegas ikut terbaca sebagai noise. Karena itu penilaian visual (penggeser, kaca pembesar)
tetap diperlukan. Untuk angka yang objektif, aktifkan <b>Mode uji</b>: gambar bersih dirusak secara
buatan sehingga PSNR/SSIM bisa dihitung, dengan catatan kerusakan buatan belum tentu sama dengan
kerusakan asli. Waktu halaman pertama bisa lebih lama karena pemanasan GPU.</div>
""", unsafe_allow_html=True)
