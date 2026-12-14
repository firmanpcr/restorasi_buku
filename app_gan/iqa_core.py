"""Pengukuran kualitas gambar & dokumen untuk aplikasi Restorasi Buku Kuno.

Metode 1 - IQA-PyTorch (pyiqa)
    Dijalankan langsung di environment aplikasi (srgenai).
    - No-reference (tanpa gambar bersih): NIQE, BRISQUE, MUSIQ, CLIP-IQA, TOPIQ-NR, ...
    - Full-reference (butuh gambar bersih, hanya di Mode uji): PSNR, SSIM, LPIPS, DISTS

Metode 2 - DeQA-Doc (MLLM 7B, khusus kualitas dokumen)
    Membutuhkan versi library yang berbeda (torch 2.0.1, transformers 4.36.1), jadi
    dijalankan di conda environment terpisah ("deqa") melalui deqa_worker.py.
    Aplikasi memanggil worker sebagai subprocess dan membaca hasilnya baris per baris.

Semua bobot model dibaca dari disk lokal. Lihat siapkan_offline_iqa.py.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

HERE = Path(__file__).parent

# Metrik yang ditawarkan di aplikasi: nama pyiqa -> (label, keterangan singkat)
NR_METRICS = {
    "musiq": ("MUSIQ", "Transformer multi-skala, dilatih pada KonIQ (0-100)"),
    "clipiqa": ("CLIP-IQA", "Berbasis CLIP, skor 0-1"),
    "topiq_nr": ("TOPIQ-NR", "Top-down semantik ke distorsi, skor 0-1"),
    "niqe": ("NIQE", "Statistik citra alami, tanpa pelatihan MOS"),
    "brisque": ("BRISQUE", "Statistik ruang spasial + SVM"),
    "maniqa": ("MANIQA", "Multi-dimensional attention, 0-1"),
}
FR_METRICS = {
    "psnr": ("PSNR", "Selisih piksel (dB)"),
    "ssim": ("SSIM", "Kemiripan struktur"),
    "lpips": ("LPIPS", "Jarak perseptual (fitur jaringan)"),
    "dists": ("DISTS", "Struktur + tekstur perseptual"),
}
DEFAULT_NR = ["musiq", "clipiqa", "niqe", "brisque"]
DEFAULT_FR = ["psnr", "ssim", "lpips"]


def fit(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.LANCZOS)
    return out


def pair_for_measure(before: Image.Image, after: Image.Image, max_side: int,
                     ref: Image.Image | None = None):
    """Menyamakan ukuran: 'sebelum' diperbesar bicubic ke ukuran 'sesudah',
    lalu keduanya diperkecil ke max_side. Dengan begitu skor dibandingkan adil."""
    b = fit(before.resize(after.size, Image.BICUBIC), max_side)
    a = fit(after, max_side)
    r = fit(ref.resize(after.size, Image.BICUBIC), max_side) if ref is not None else None
    return b, a, r


# --------------------------------------------------------------------------- #
# Metode 1: IQA-PyTorch
# --------------------------------------------------------------------------- #
def create_pyiqa_metric(name: str, device: torch.device):
    import pyiqa  # diimpor di sini supaya aplikasi tetap jalan walau pyiqa belum terpasang
    return pyiqa.create_metric(name, device=device)


@torch.no_grad()
def pyiqa_score(metric, img: Image.Image, device, ref: Image.Image | None = None) -> float:
    x = to_tensor(img.convert("RGB")).unsqueeze(0).to(device)
    if metric.metric_mode == "FR":
        if ref is None:
            return float("nan")
        y = to_tensor(ref.convert("RGB")).unsqueeze(0).to(device)
        return float(metric(x, y).flatten()[0])
    return float(metric(x).flatten()[0])


# --------------------------------------------------------------------------- #
# Metode 2: DeQA-Doc (melalui environment terpisah)
# --------------------------------------------------------------------------- #
CONFIG_PATH = HERE / "deqa_config.json"
DEFAULT_CONFIG = {
    "python": "~/miniconda3/envs/deqa/bin/python",
    "repo": "~/DeQA-Doc/DeQA-Score",
    "models_dir": "~/deqa_models",
    "model_base": "~/deqa_models/mplug-owl2-llama2-7b",
    "quant": "4bit",
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        except json.JSONDecodeError:
            pass
    return cfg


def save_config(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p or "")).resolve()


@dataclass
class DeqaModel:
    label: str
    path: Path
    is_lora: bool


def find_deqa_models(models_dir: str) -> list[DeqaModel]:
    """Mencari folder model DeQA-Doc: folder yang berisi config.json dan bobot.
    Folder model dasar mPLUG-Owl2 (tanpa kata 'deqa' / 'diqa') tidak ditampilkan."""
    root = expand(models_dir)
    if not root.is_dir():
        return []
    found = []
    for cfg in sorted(root.rglob("config.json")):
        d = cfg.parent
        has_w = any(d.glob("*.safetensors")) or any(d.glob("*.bin"))
        is_lora = (d / "adapter_config.json").exists()
        if not (has_w or is_lora):
            continue
        rel = str(d.relative_to(root)) if d != root else d.name
        if "mplug-owl2-llama2-7b" in rel.lower() and "deqa" not in rel.lower():
            continue
        found.append(DeqaModel(rel, d, is_lora))
    return found


def deqa_status(cfg: dict) -> list[tuple[str, bool, str]]:
    """Daftar pengecekan untuk ditampilkan di aplikasi."""
    py, repo = expand(cfg["python"]), expand(cfg["repo"])
    models = find_deqa_models(cfg["models_dir"])
    return [
        ("Python environment deqa", py.is_file(), str(py)),
        ("Kode DeQA-Doc (src/model/builder.py)", (repo / "src/model/builder.py").is_file(), str(repo)),
        ("Preprocessor 1024 px", (repo / "preprocessor/preprocessor_config.json").is_file(),
         str(repo / "preprocessor")),
        ("Bobot model DeQA-Doc", bool(models), f"{len(models)} model di {expand(cfg['models_dir'])}"),
    ]


def run_deqa(items: list[tuple[str, Image.Image]], cfg: dict, model: DeqaModel,
             progress=None, max_side: int = 2048, timeout: int = 3600) -> dict[str, dict]:
    """Menilai daftar (id, gambar) dengan DeQA-Doc. Mengembalikan {id: {"score", "probs"}}.
    Model dimuat SEKALI per pemanggilan, lalu semua gambar dinilai berurutan."""
    worker = HERE / "deqa_worker.py"
    py = expand(cfg["python"])
    if not py.is_file():
        raise RuntimeError(f"Python environment deqa tidak ditemukan: {py}")
    with tempfile.TemporaryDirectory(prefix="deqa_") as tmp:
        tmp = Path(tmp)
        manifest_items = []
        for i, (key, img) in enumerate(items):
            p = tmp / f"{i:04d}.png"
            fit(img.convert("RGB"), max_side).save(p)
            manifest_items.append({"id": key, "path": str(p)})
        manifest = {
            "repo": str(expand(cfg["repo"])),
            "model_path": str(model.path),
            "model_base": str(expand(cfg["model_base"])) if model.is_lora else None,
            "quant": cfg.get("quant", "4bit"),
            "items": manifest_items,
        }
        mpath = tmp / "manifest.json"
        mpath.write_text(json.dumps(manifest))
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        if os.path.isdir("/usr/lib/wsl/lib"):  # driver GPU di WSL (lihat deqa_worker.py)
            ld = "/usr/lib/wsl/lib" + (":" + ld if ld else "")
        env = dict(os.environ, LD_LIBRARY_PATH=ld, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1",
                   PYTHONPATH=str(expand(cfg["repo"])))
        proc = subprocess.Popen([str(py), str(worker), str(mpath)], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, env=env, cwd=str(expand(cfg["repo"])))
        results, err_lines = {}, []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "loaded" and progress:
                progress(0.0, f"Model DeQA-Doc dimuat ({ev.get('sec', 0):.0f} s), menilai gambar...")
            elif ev.get("event") == "score":
                results[ev["id"]] = {"score": ev["score"], "probs": ev.get("probs", {}),
                                     "sec": ev.get("sec")}
                if progress:
                    progress(len(results) / len(items), f"DeQA-Doc: {len(results)}/{len(items)} gambar")
            elif ev.get("event") == "error":
                err_lines.append(ev.get("msg", ""))
        try:
            stderr = proc.communicate(timeout=timeout)[1] or ""
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("DeQA-Doc melebihi batas waktu.")
        if proc.returncode != 0 or err_lines:
            tail = "\n".join((err_lines + stderr.strip().splitlines())[-15:])
            raise RuntimeError(f"DeQA-Doc gagal (kode {proc.returncode}):\n{tail}")
        return results


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")
