"""Evaluasi model diffusion di data validasi: PSNR dan SSIM, dibandingkan dengan bicubic.

Contoh:  python evaluate.py
         python evaluate.py --steps 100 --max-images 10
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SRDataset
from diffusion import load_unet, super_resolve
from utils import get_device, psnr


def ssim(pred, target):
    a = (pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    b = (target[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return structural_similarity(a, b, channel_axis=2, data_range=255)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--weights", default="checkpoints/unet_ema.pth")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--max-images", type=int, default=20)
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    device = get_device(args.allow_cpu)
    model = load_unet(args.weights, device)
    loader = DataLoader(SRDataset(f"{args.data_dir}/valid", hr_size=args.crop, train=False), batch_size=1)

    torch.manual_seed(0)
    res = {"Bicubic": [[], []], "Diffusion": [[], []]}
    n = min(args.max_images, len(loader))
    for i, (lr, hr) in enumerate(tqdm(loader, total=n)):
        if i >= n:
            break
        lr, hr = lr.to(device), hr.to(device)
        bic = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
        for name, img in (("Bicubic", bic), ("Diffusion", super_resolve(model, lr, steps=args.steps))):
            res[name][0].append(psnr(img, hr))
            res[name][1].append(ssim(img, hr))

    print(f"\nJumlah gambar validasi: {n} | langkah DDIM: {args.steps}")
    print(f"{'Metode':<10}{'PSNR (dB)':>12}{'SSIM':>10}")
    for name, (p, s) in res.items():
        print(f"{name:<10}{np.mean(p):>12.2f}{np.mean(s):>10.4f}")


if __name__ == "__main__":
    main()
