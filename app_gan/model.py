"""Arsitektur SRGAN (Ledig et al., 2017) untuk Super-Resolution 4x.

- Generator     : menerima gambar LR, menghasilkan gambar SR (4x lebih besar).
- Discriminator : menilai apakah sebuah gambar itu HR asli atau buatan Generator.
- VGGLoss       : perceptual loss, membandingkan "fitur" gambar (bukan piksel mentah).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.PReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return x + self.body(x)  # skip connection: memudahkan training jaringan yang dalam


class Generator(nn.Module):
    """SRResNet: 16 residual block, lalu 2x PixelShuffle (masing-masing memperbesar 2x)."""

    def __init__(self, ch: int = 64, n_blocks: int = 16):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(3, ch, 9, padding=4), nn.PReLU())
        self.blocks = nn.Sequential(*[ResidualBlock(ch) for _ in range(n_blocks)])
        self.mid = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))
        self.upsample = nn.Sequential(
            nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
            nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
        )
        self.tail = nn.Conv2d(ch, 3, 9, padding=4)

    def forward(self, x):
        h = self.head(x)
        h = h + self.mid(self.blocks(h))
        return self.tail(self.upsample(h))


class Discriminator(nn.Module):
    """CNN klasifikasi: keluarannya 1 angka (logit). Besar = 'asli', kecil = 'palsu'."""

    def __init__(self, ch: int = 64):
        super().__init__()
        layers = [nn.Conv2d(3, ch, 3, padding=1), nn.LeakyReLU(0.2)]
        cfg = [(ch, ch, 2), (ch, ch * 2, 1), (ch * 2, ch * 2, 2), (ch * 2, ch * 4, 1),
               (ch * 4, ch * 4, 2), (ch * 4, ch * 8, 1), (ch * 8, ch * 8, 2)]
        for cin, cout, stride in cfg:
            layers += [nn.Conv2d(cin, cout, 3, stride, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2)]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch * 8, 1024), nn.LeakyReLU(0.2), nn.Linear(1024, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VGGLoss(nn.Module):
    """Perceptual loss: jarak antara fitur VGG19 dari gambar SR dan HR.

    VGG19 di sini hanya 'alat ukur' yang sudah dilatih di ImageNet dan dibekukan
    (tidak ikut dilatih). Bobotnya diunduh otomatis saat pertama kali dipakai.
    """

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        self.vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:36].eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, sr, hr):
        sr = (sr - self.mean) / self.std
        hr = (hr - self.mean) / self.std
        return F.mse_loss(self.vgg(sr), self.vgg(hr))


def load_generator(path: str, device: torch.device) -> Generator:
    """Memuat bobot generator hasil training untuk dipakai inferensi."""
    model = Generator().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


@torch.no_grad()
def upscale_image(model: Generator, image: Image.Image, device: torch.device) -> Image.Image:
    """Gambar PIL (LR) -> gambar PIL 4x lebih besar."""
    x = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    y = model(x).clamp(0, 1)
    return to_pil_image(y[0].cpu())
