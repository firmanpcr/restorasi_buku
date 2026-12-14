# Image Super-Resolution: GAN vs Diffusion

Dua aplikasi terpisah untuk memperbesar gambar 4x, keduanya dilatih dari nol di GPU.

| | Aplikasi 1 (`app_gan/`) | Aplikasi 2 (`app_diffusion/`) |
|---|---|---|
| Model | SRGAN (Generator + Discriminator) | Conditional diffusion (U-Net, gaya SR3/SRDiff) |
| Loss | L1 → perceptual (VGG) + adversarial | MSE antara noise asli dan noise tebakan |
| Inferensi | 1 kali forward (cepat) | 50 langkah denoising DDIM (lebih lambat) |
| Bobot hasil | `checkpoints/generator.pth` | `checkpoints/unet_ema.pth` |

## Struktur folder

```
sr-genai/
├── requirements.txt     daftar library
├── cek_gpu.py           memastikan PyTorch memakai GPU
├── prepare_data.py      unduh DIV2K + potong menjadi data/train dan data/valid
├── app_gan/
│   ├── model.py         Generator, Discriminator, VGG loss
│   ├── dataset.py       membuat pasangan LR-HR
│   ├── train.py         training 2 tahap
│   ├── evaluate.py      PSNR & SSIM vs bicubic
│   ├── app.py           aplikasi Streamlit
│   └── utils.py
└── app_diffusion/
    ├── model.py         U-Net
    ├── diffusion.py     jadwal noise, loss training, sampler DDIM
    ├── dataset.py, train.py, evaluate.py, app.py, utils.py
```

## Urutan pengerjaan (semua perintah dijalankan di terminal WSL Ubuntu)

1. **Environment** (di folder `sr-genai`)
   ```bash
   conda create -n srgenai python=3.11 -y
   conda activate srgenai
   pip install -r requirements.txt
   python cek_gpu.py
   ```
2. **Dataset** (di folder `sr-genai`)
   ```bash
   python prepare_data.py --quick     # 100 foto, untuk mencoba
   # python prepare_data.py           # 900 foto, untuk hasil akhir
   ```
3. **Aplikasi GAN** (di folder `app_gan`)
   ```bash
   python train.py --pretrain-iters 1000 --gan-iters 1000   # uji singkat dulu
   python train.py                                          # training penuh
   python evaluate.py
   streamlit run app.py
   ```
4. **Aplikasi Diffusion** (di folder `app_diffusion`)
   ```bash
   python train.py --iters 2000       # uji singkat dulu
   python train.py                    # training penuh
   python evaluate.py
   streamlit run app.py --server.port 8502
   ```

Training yang terhenti bisa dilanjutkan dengan menambahkan `--resume`.
Gambar perbandingan (bicubic | hasil model | asli) tersimpan di folder `samples/` setiap validasi.

## Catatan

- Jika muncul `CUDA out of memory`, kecilkan `--batch-size` (misalnya 8).
- Simpan proyek di dalam home WSL (`~/sr-genai`), bukan di `/mnt/c/...`, karena pembacaan file di sana jauh lebih lambat.
- PSNR/SSIM model GAN dan diffusion bisa lebih rendah daripada model yang hanya dilatih dengan L1,
  walaupun gambarnya terlihat lebih tajam. Metrik ini mengukur kemiripan piksel, bukan ketajaman visual.
