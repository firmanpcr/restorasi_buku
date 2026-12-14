"""U-Net untuk diffusion Super-Resolution.

Input  : 6 channel = gambar ber-noise (3) + gambar LR yang sudah diperbesar bicubic (3)
         ditambah informasi waktu t (seberapa banyak noise-nya).
Output : 3 channel = tebakan noise yang ada pada input.

Gambar LR ikut dimasukkan sebagai "kondisi" supaya model tahu gambar apa yang
harus dipertajam (inilah ide SR3: conditional diffusion).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Mengubah angka waktu t menjadi vektor sinus-cosinus (seperti positional encoding)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.time = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]  # menyuntikkan informasi waktu
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """U-Net 3 tingkat resolusi (penuh, 1/2, 1/4). Seluruhnya konvolusi, jadi bisa
    dipakai pada ukuran gambar berapa pun asalkan kelipatan 4."""

    def __init__(self, base: int = 64, mults=(1, 2, 4), blocks: int = 2):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.in_conv = nn.Conv2d(6, base, 3, padding=1)

        chs = [base * m for m in mults]
        # Encoder: makin ke bawah resolusi mengecil, jumlah channel bertambah
        self.down_blocks, self.downs = nn.ModuleList(), nn.ModuleList()
        cin = base
        for i, ch in enumerate(chs):
            self.down_blocks.append(nn.ModuleList(
                [ResBlock(cin if b == 0 else ch, ch, tdim) for b in range(blocks)]))
            cin = ch
            if i < len(chs) - 1:
                self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))

        self.mid = nn.ModuleList([ResBlock(cin, cin, tdim), ResBlock(cin, cin, tdim)])

        # Decoder: resolusi dinaikkan lagi, digabung dengan fitur encoder (skip connection)
        self.up_convs, self.up_blocks = nn.ModuleList(), nn.ModuleList()
        for ch in reversed(chs[:-1]):
            self.up_convs.append(nn.Conv2d(cin, ch, 3, padding=1))
            self.up_blocks.append(nn.ModuleList(
                [ResBlock(ch * 2 if b == 0 else ch, ch, tdim) for b in range(blocks)]))
            cin = ch

        self.out_norm = nn.GroupNorm(8, cin)
        self.out_conv = nn.Conv2d(cin, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)  # awal training: keluaran nol -> lebih stabil
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        skips = []
        for i, level in enumerate(self.down_blocks):
            for block in level:
                h = block(h, temb)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        for block in self.mid:
            h = block(h, temb)
        for conv, level in zip(self.up_convs, self.up_blocks):
            h = conv(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = torch.cat([h, skips.pop()], dim=1)
            for block in level:
                h = block(h, temb)
        return self.out_conv(F.silu(self.out_norm(h)))
