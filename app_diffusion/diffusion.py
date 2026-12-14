"""Proses diffusion: menambah noise (training) dan menghilangkan noise (sampling).

Yang "di-diffuse" di sini bukan gambar HR langsung, tetapi RESIDUAL-nya:
    residual = HR - bicubic(LR)
yaitu detail halus yang hilang pada gambar bicubic (ide dari SRDiff). Model
jadi cukup belajar membangkitkan detail, bukan seluruh gambar, sehingga lebih
mudah dilatih dengan model kecil dan waktu training terbatas.
"""
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor

from model import UNet

T = 1000          # jumlah langkah noise saat training
RES_SCALE = 2.0   # residual bernilai kecil; dikali 2 agar rentangnya mendekati -1..1
SCALE = 4

# Jadwal noise linear (DDPM). alphas_cumprod[t] = porsi "sinyal asli" yang tersisa di langkah t.
betas = torch.linspace(1e-4, 0.02, T)
alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)


def upsample_lr(lr: torch.Tensor) -> torch.Tensor:
    """LR (0..1) -> diperbesar bicubic 4x, skala -1..1. Dipakai sebagai kondisi model."""
    up = F.interpolate(lr, scale_factor=SCALE, mode="bicubic", align_corners=False).clamp(0, 1)
    return up * 2 - 1


def training_loss(model: UNet, lr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    """Satu langkah training diffusion:
    1. hitung residual (target bersih, x0)
    2. pilih waktu t acak, campur x0 dengan noise sesuai jadwal  -> x_t
    3. model menebak noise-nya; loss = MSE(noise tebakan, noise asli)
    """
    cond = upsample_lr(lr)
    x0 = ((hr * 2 - 1) - cond) * RES_SCALE
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    a = alphas_cumprod.to(x0.device)[t].view(-1, 1, 1, 1)
    noise = torch.randn_like(x0)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    pred = model(torch.cat([x_t, cond], dim=1), t)
    return F.mse_loss(pred, noise)


@torch.no_grad()
def super_resolve(model: UNet, lr: torch.Tensor, steps: int = 50, progress=None) -> torch.Tensor:
    """LR (0..1) -> SR (0..1) dengan sampler DDIM.

    Mulai dari noise murni, lalu `steps` kali: model menebak noise -> dihitung
    perkiraan residual bersih -> mundur ke tingkat noise yang lebih rendah.
    DDIM memungkinkan memakai 50 langkah saja walau training memakai 1000.
    """
    cond = upsample_lr(lr)
    acp = alphas_cumprod.to(lr.device)
    x = torch.randn_like(cond)
    times = torch.linspace(T - 1, 0, steps).long().tolist()
    for i, t in enumerate(times):
        a_t = acp[t]
        a_prev = acp[times[i + 1]] if i + 1 < len(times) else torch.tensor(1.0, device=lr.device)
        t_batch = torch.full((x.shape[0],), t, device=lr.device, dtype=torch.long)
        eps = model(torch.cat([x, cond], dim=1), t_batch)
        x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)   # perkiraan residual bersih
        eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()                  # noise yang konsisten dgn x0
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        if progress is not None:
            progress((i + 1) / len(times))
    sr = cond + x / RES_SCALE          # gambar akhir = bicubic + detail hasil diffusion
    return ((sr + 1) / 2).clamp(0, 1)


def load_unet(path: str, device: torch.device) -> UNet:
    model = UNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def upscale_image(model: UNet, image: Image.Image, device: torch.device,
                  steps: int = 50, seed: int = 0, progress=None) -> Image.Image:
    """Gambar PIL (LR) -> gambar PIL 4x lebih besar."""
    torch.manual_seed(seed)  # noise awal sama -> hasil bisa diulang
    x = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    y = super_resolve(model, x, steps=steps, progress=progress)
    return to_pil_image(y[0].cpu())
