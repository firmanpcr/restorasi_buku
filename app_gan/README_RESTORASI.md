# Restorasi Buku Kuno berbasis SRGAN (offline)

## Isi paket (salin ke folder `~/sr-genai/app_gan`)

| File | Fungsi |
|---|---|
| `app_restorasi.py` | Tampilan aplikasi (Streamlit) |
| `restorasi_core.py` | Logika: baca gambar/PDF, restorasi per tile, metrik, ekspor |
| `cek_offline.py` | Uji kesiapan offline (memblokir internet lalu menjalankan semua fitur) |
| `.streamlit/config.toml` | Tema perpustakaan + mematikan statistik pemakaian Streamlit |

Aplikasi lama (`app.py`) tidak diubah. Bobot dibaca dari `checkpoints/generator*.pth`.

## Menjalankan

```bash
conda activate srgenai
pip install pymupdf scikit-image      # sekali saja, saat masih online
cd ~/sr-genai/app_gan
python cek_offline.py                 # harus berakhir dengan "SIAP OFFLINE"
streamlit run app_restorasi.py
```

Buka `http://localhost:8501`.

## Fitur dan ketentuan tugas

| Ketentuan | Di aplikasi |
|---|---|
| Input scan/foto dan PDF | Banyak file sekaligus, PDF bisa pilih halaman (contoh `1-3,7`), foto HP diputar otomatis (EXIF) |
| Restorasi dengan model | SRGAN 4×, diproses per tile tanpa garis sambungan, pilihan bobot di sidebar |
| Sebelum & sesudah | Penggeser sebelum/sesudah, tampilan berdampingan, kaca pembesar (input, bicubic, model murni, hasil akhir) |
| Ekspor JPG/PNG/TIFF | Per halaman atau ZIP semua halaman, kualitas JPG dan DPI bisa diatur |
| PDF multi-halaman | Satu PDF gabungan, urutan sesuai input; juga PDF lembar perbandingan sebelum/sesudah |
| Waktu proses | Per halaman (sinkron CUDA), total, rata-rata, MP/detik, grafik |
| Perbandingan model | Beberapa bobot pada halaman yang sama: gambar, kaca pembesar, waktu, metrik |
| Pengujian | Tab "Laporan uji": tabel per halaman + unduh CSV |
| Tanpa referensi | Metrik ketajaman (varians Laplacian) dan noise (Immerkær), beserta penjelasan keterbatasannya |
| Dengan referensi | "Mode uji": gambar bersih dirusak buatan (buram, pudar, noise, goresan, JPEG) lalu PSNR/SSIM dihitung |
| Offline | Tidak ada API/cloud; font memakai serif bawaan sistem; `cek_offline.py` membuktikannya |

Sentuhan akhir (reduksi noise, hapus bintik, kontras, penajaman, nada warna) adalah filter klasik
setelah model, bukan bagian model. Pilih preset "Tanpa sentuhan" untuk menilai model murni.
