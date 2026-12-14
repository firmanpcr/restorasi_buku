"""Training diffusion model untuk Super-Resolution 4x.

Berbeda dengan GAN, di sini hanya ada SATU model (U-Net) dan SATU loss (MSE noise).
Model dilatih menebak noise yang ditambahkan ke residual gambar.

Contoh (jalankan dari folder app_diffusion):
    python train.py
    python train.py --resume
    python train.py --iters 3000          # percobaan singkat
"""
import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import SRDataset
from diffusion import super_resolve, training_loss
from model import UNet
from utils import cycle, get_device, psnr, set_seed


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """EMA = rata-rata bergerak dari bobot model. Bobot EMA lebih halus/stabil,
    dan inilah yang dipakai saat inferensi."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1 - decay)


@torch.no_grad()
def validate(model, loader, device, sample_path, steps, max_images=4):
    scores, rows = [], []
    torch.manual_seed(0)
    for i, (lr, hr) in enumerate(loader):
        if i >= max_images:
            break
        lr, hr = lr.to(device), hr.to(device)
        sr = super_resolve(model, lr, steps=steps)
        scores.append(psnr(sr, hr))
        bic = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
        rows.append(torch.cat([bic[0], sr[0], hr[0]], dim=2))  # bicubic | SR | HR
    save_image(torch.stack(rows), sample_path, nrow=1)
    return sum(scores) / len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hr-size", type=int, default=128, help="ukuran potongan HR (kelipatan 16)")
    ap.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-steps", type=int, default=50, help="langkah DDIM saat validasi")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="hanya untuk uji coba kode")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.allow_cpu)
    out = Path(args.out_dir)
    ckpt_dir, sample_dir = out / "checkpoints", out / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SRDataset(f"{args.data_dir}/train", hr_size=args.hr_size, train=True)
    valid_ds = SRDataset(f"{args.data_dir}/valid", hr_size=256, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=1)
    print(f"Data train: {len(train_ds)} potongan | data valid: {len(valid_ds)} potongan")

    model = UNet().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"Jumlah parameter U-Net: {sum(p.numel() for p in model.parameters())/1e6:.1f} juta")

    step = 0
    last_path = ckpt_dir / "last.pth"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"Melanjutkan dari iterasi {step}")

    data = cycle(train_loader)
    bar = tqdm(total=args.iters, initial=step)
    running = None
    while step < args.iters:
        lr_img, hr_img = next(data)
        loss = training_loss(model, lr_img.to(device), hr_img.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # mencegah lonjakan gradien
        opt.step()
        update_ema(ema, model, args.ema_decay)

        step += 1
        running = loss.item() if running is None else 0.99 * running + 0.01 * loss.item()
        bar.set_description(f"loss={running:.4f}")
        bar.update(1)

        if step % args.val_every == 0 or step == args.iters:
            score = validate(ema, valid_loader, device, sample_dir / f"step_{step:06d}.png",
                             args.val_steps)
            tqdm.write(f"iterasi {step}: loss={running:.4f} | PSNR validasi = {score:.2f} dB")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "step": step}, last_path)
            torch.save(ema.state_dict(), ckpt_dir / "unet_ema.pth")

    bar.close()
    print("Training selesai. Bobot model:", ckpt_dir / "unet_ema.pth")


if __name__ == "__main__":
    main()
