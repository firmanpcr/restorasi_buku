"""Memastikan aplikasi restorasi siap dipakai TANPA internet.

Jalankan dari folder app_gan:  python cek_offline.py

Script ini memblokir semua koneksi jaringan, lalu mencoba memuat semua
library, bobot model, membaca PDF, merestorasi gambar kecil di GPU, dan
mengekspor hasil. Jika semua lolos, aplikasi bisa dipakai offline.
"""
import socket
import sys
from pathlib import Path


def _blocked(*args, **kwargs):
    raise OSError("Koneksi jaringan diblokir oleh cek_offline.py")


socket.socket.connect = _blocked          # semua akses internet akan gagal
socket.create_connection = _blocked

ok = True


def check(name, fn):
    global ok
    try:
        info = fn()
        print(f"[OK]    {name}{' - ' + info if info else ''}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[GAGAL] {name}: {e}")


check("Library streamlit", lambda: __import__("streamlit").__version__)
check("Library torch", lambda: __import__("torch").__version__)
check("Library PyMuPDF (baca PDF)", lambda: __import__("restorasi_core").fitz.__doc__.split()[0])
check("Library scikit-image (SSIM)", lambda: __import__("skimage").__version__)

import torch  # noqa: E402

check("GPU CUDA", lambda: torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else (_ for _ in ()).throw(RuntimeError("CUDA tidak tersedia")))

ckpts = sorted(Path("checkpoints").glob("generator*.pth"))
check("Bobot model lokal", lambda: ", ".join(p.name for p in ckpts) if ckpts
      else (_ for _ in ()).throw(FileNotFoundError("checkpoints/generator*.pth tidak ada")))


def run_pipeline():
    from PIL import Image
    import restorasi_core as core
    from model import load_generator
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_generator(str(ckpts[0]), dev)
    img = Image.new("RGB", (120, 160), "#efe2c4")
    pdf = core.pdf_bytes([img, img])
    pages = core.load_pages([("uji.pdf", pdf)], dpi=72)
    out, sec = core.timed_restore(model, core.limit_size(pages[0].image, 96), dev, 64, 8)
    for fmt in core.FORMATS:
        core.image_bytes(out, fmt)
    core.pdf_bytes([out, out])
    return f"{len(pages)} halaman PDF terbaca, restorasi {sec:.2f} s, ekspor PNG/JPG/TIFF/PDF berhasil"


if ckpts:
    check("Uji restorasi + ekspor tanpa internet", run_pipeline)


def run_iqa():
    import iqa_core
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.rand(1, 3, 128, 128, device=dev)
    done = []
    for name in iqa_core.DEFAULT_NR + iqa_core.DEFAULT_FR:
        m = iqa_core.create_pyiqa_metric(name, dev)
        m(x, x) if m.metric_mode == "FR" else m(x)
        done.append(name)
    return ", ".join(done) + " dimuat dari cache lokal"


check("Metode 1 IQA-PyTorch tanpa internet", run_iqa)


def deqa_files():
    import iqa_core
    bad = [f"{n} ({info})" for n, ok_, info in iqa_core.deqa_status(iqa_core.load_config()) if not ok_]
    if bad:
        raise FileNotFoundError("; ".join(bad))
    return "environment, kode, preprocessor, dan bobot ditemukan (uji penuh: lihat panduan DeQA)"


check("Metode 2 DeQA-Doc (berkas lokal)", deqa_files)

print("\nHASIL:", "SIAP OFFLINE" if ok else "BELUM SIAP, perbaiki item [GAGAL] di atas")
sys.exit(0 if ok else 1)
