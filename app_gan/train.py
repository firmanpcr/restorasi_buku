"""Training SRGAN dalam dua tahap.

Tahap 1 (pretrain): Generator dilatih sendirian dengan L1 loss (selisih piksel).
                    Tujuannya agar generator sudah menghasilkan gambar yang wajar
                    sebelum "diadu" dengan discriminator. Tanpa ini GAN sulit stabil.
Tahap 2 (GAN)     : Generator vs Discriminator.
                    Loss generator = perceptual (VGG) + l1_weight*L1 + adv_weight*adversarial.
                    Learning rate tahap ini (--gan-lr) lebih kecil daripada tahap 1.

Contoh (jalankan dari folder app_gan):
    python train.py
    python train.py --resume                      # melanjutkan dari checkpoint terakhir
    python train.py --pretrain-iters 2000 --gan-iters 2000   # percobaan singkat
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import SRDataset
from model import Discriminator, Generator, VGGLoss
from utils import cycle, get_device, psnr, set_seed


@torch.no_grad()
def validate(G, loader, device, sample_path):
    """Hitung rata-rata PSNR di data validasi dan simpan gambar perbandingan."""
    G.eval()
    scores, rows = [], []
    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)
        sr = G(lr).clamp(0, 1)
        scores.append(psnr(sr, hr))
        if len(rows) < 4:
            bic = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
            rows.append(torch.cat([bic[0], sr[0], hr[0]], dim=2))  # kiri-kanan: bicubic | SR | HR
    save_image(torch.stack(rows), sample_path, nrow=1)
    G.train()
    return sum(scores) / len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--pretrain-iters", type=int, default=20000)
    ap.add_argument("--gan-iters", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hr-size", type=int, default=96, help="ukuran potongan HR saat training")
    ap.add_argument("--lr", type=float, default=1e-4, help="learning rate tahap 1 (pretrain)")
    ap.add_argument("--gan-lr", type=float, default=1e-5,
                    help="learning rate tahap 2 (GAN); sengaja lebih kecil agar stabil")
    ap.add_argument("--l1-weight", type=float, default=0.1,
                    help="bobot L1 (selisih piksel) di loss generator tahap GAN; menjaga warna tetap benar")
    ap.add_argument("--adv-weight", type=float, default=1e-3, help="bobot adversarial loss")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-perceptual", action="store_true",
                    help="tanpa VGG loss (jika bobot VGG tidak bisa diunduh)")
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

    G, D = Generator().to(device), Discriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.gan_lr, betas=(0.9, 0.999))
    bce = nn.BCEWithLogitsLoss()
    vgg_loss = None  # baru dimuat saat tahap GAN dimulai

    step = 0
    last_path = ckpt_dir / "last.pth"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        print(f"Melanjutkan dari iterasi {step}")

    total = args.pretrain_iters + args.gan_iters
    data = cycle(train_loader)
    bar = tqdm(total=total, initial=step)

    while step < total:
        lr_img, hr_img = next(data)
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        gan_phase = step >= args.pretrain_iters
        sr = G(lr_img)

        if not gan_phase:
            # ---------- Tahap 1: hanya L1 loss ----------
            loss_g = F.l1_loss(sr, hr_img)
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            bar.set_description(f"[pretrain] L1={loss_g.item():.4f}")
        else:
            if vgg_loss is None and not args.no_perceptual:
                vgg_loss = VGGLoss().to(device)
            for g in opt_g.param_groups:   # tahap GAN memakai learning rate yang lebih kecil
                g["lr"] = args.gan_lr
            for g in opt_d.param_groups:
                g["lr"] = args.gan_lr

            # ---------- Tahap 2a: latih Discriminator ----------
            # D harus memberi nilai tinggi untuk HR asli dan rendah untuk SR buatan G.
            # sr.detach() -> gradien tidak mengalir ke G saat melatih D.
            real_logit, fake_logit = D(hr_img), D(sr.detach())
            loss_d = bce(real_logit, torch.ones_like(real_logit)) + \
                     bce(fake_logit, torch.zeros_like(fake_logit))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            # ---------- Tahap 2b: latih Generator ----------
            # G ingin D mengira gambar SR itu asli (label 1).
            fake_logit = D(sr)
            loss_adv = bce(fake_logit, torch.ones_like(fake_logit))
            loss_pix = F.l1_loss(sr, hr_img)
            if vgg_loss is not None:
                loss_g = vgg_loss(sr, hr_img) + args.l1_weight * loss_pix + args.adv_weight * loss_adv
            else:
                loss_g = loss_pix + args.adv_weight * loss_adv
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            bar.set_description(f"[GAN] G={loss_g.item():.4f} D={loss_d.item():.4f}")

        step += 1
        bar.update(1)

        if step == args.pretrain_iters:
            # Simpan hasil tahap 1 secara terpisah untuk dibandingkan dengan hasil GAN
            torch.save(G.state_dict(), ckpt_dir / "generator_pretrain.pth")

        if step % args.val_every == 0 or step == total:
            score = validate(G, valid_loader, device, sample_dir / f"step_{step:06d}.png")
            tqdm.write(f"iterasi {step}: PSNR validasi = {score:.2f} dB")
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "step": step}, last_path)
            torch.save(G.state_dict(), ckpt_dir / "generator.pth")

    bar.close()
    print("Training selesai. Bobot generator:", ckpt_dir / "generator.pth")


if __name__ == "__main__":
    main()
