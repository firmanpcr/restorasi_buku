# Panduan: Ukur Kualitas dengan IQA-PyTorch dan DeQA-Doc

Aplikasi: `streamlit run app_restorasi.py` → restorasi → menu **Ukur kualitas**.

| Metode | Berjalan di | Kebutuhan |
|---|---|---|
| 1 · IQA-PyTorch (`pyiqa`) | environment `srgenai` (sama dengan aplikasi) | `pip install pyiqa` + unduh bobot sekali |
| 2 · DeQA-Doc (mPLUG-Owl2-7B) | environment terpisah `deqa` (torch 2.0.1, transformers 4.36.1) | ±15 GB disk per model, GPU 12 GB → mode 4-bit |

Aplikasi memanggil DeQA-Doc lewat `deqa_worker.py` sebagai proses terpisah, jadi versi library
kedua environment tidak saling bentrok.

## Tahap A · IQA-PyTorch (environment srgenai, perlu internet sekali)

```bash
conda activate srgenai
pip install pyiqa
cd ~/sr-genai/app_gan
python siapkan_offline_iqa.py      # semua baris harus [OK]
```

## Tahap B · DeQA-Doc (environment deqa, perlu internet sekali)

```bash
conda create -n deqa python=3.10 -y
conda activate deqa
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
cd ~ && git clone https://github.com/Junjie-Gao19/DeQA-Doc.git
cd ~/DeQA-Doc/DeQA-Score && pip install -e .
pip install modelscope
modelscope download --model zhalala/DeQA-Doc-Mix --local_dir ~/deqa_models/DeQA-Doc-Mix
ls -la ~/deqa_models/DeQA-Doc-Mix
```

Uji satu gambar (harus muncul baris `"event": "score"` dengan skor 1–5):

```bash
cd ~/DeQA-Doc/DeQA-Score
python ~/sr-genai/app_gan/deqa_worker.py --test fig/singapore_flyer.jpg \
       --model ~/deqa_models/DeQA-Doc-Mix --repo ~/DeQA-Doc/DeQA-Score --quant 4bit
```

Lokasi default yang dibaca aplikasi (bisa diubah di menu Ukur kualitas → Pengaturan lokasi):

```
python     ~/miniconda3/envs/deqa/bin/python
repo       ~/DeQA-Doc/DeQA-Score
models_dir ~/deqa_models
```

## Tahap C · Cek offline

```bash
conda activate srgenai
cd ~/sr-genai/app_gan
python cek_offline.py      # memblokir internet lalu menguji semua komponen
```
