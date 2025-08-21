# Instruksi untuk Pelatihan Named Entity Recognition (NER) dengan spaCy

[![PyPI - Python 3.12.9](https://img.shields.io/badge/python-3.12.9-blue)](https://www.python.org/downloads/release/python-3129/)

Dokumentasi ini menjelaskan cara mengatur lingkungan pengembangan untuk pelatihan Named Entity Recognition (NER) menggunakan spaCy dengan GPU. Pastikan Anda mengikuti langkah-langkah berikut untuk memulai.

## Prerequisites

Pastikan Anda telah menginstal Python 3.12.9 di sistem Anda. Anda dapat mengunduhnya dari [situs web resmi Python](https://www.python.org/downloads/release/python-3129/).

## Cek Ketersediaan GPU NVIDIA dan Versi CUDA

Buka terminal dan jalankan:

```bash
nvidia-smi
```

Perhatikan bagian `CUDA Version`. Jika belum versi terbaru (misal masih 12.1), update driver NVIDIA Anda terlebih dahulu. Update driver dapat dilakukan melalui aplikasi yang sudah terinstal yaitu NVIDIA GeForce Experience (versi lama) atau NVIDIA App (versi baru).

**Setelah update driver:**

Tutup terminal, buka terminal baru, dan ulangi perintah `nvidia-smi` untuk memastikan versi driver menjadi terbaru dan CUDA sudah berubah (misal menjadi 12.9).

## Instal CUDA Toolkit

Unduh dan instal CUDA Toolkit dari [situs resmi CUDA](https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local).

**Setelah instal toolkit:**

Buka terminal baru dan periksa versi Toolkit yang terinstal dengan perintah:

```bash
nvcc --version
```

## Buat Virtual Environment

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
```

## Instal PyTorch dengan Dukungan CUDA 12.8

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## Instal Package yang Diperlukan

```bash
pip install -r requirements.txt
```

## Step

1. Jalankan program python nomor 1
2. Buat file konfigurasi `base_config_gpu.cfg` untuk pelatihan NER.
   Tambahkan baris berikut di bagian training:

```bash
[training]
...
seed = 50
gpu_allocator = "pytorch"
```

3. Lakukan tagging dari setiap descriptions
4. Export hasil tagging lalu simpan ke folder annotations. Rename file menjadi `annotations_x.json`. Angka x adalah nomor urut dari file tersebut.
5. Ulangi langkah 3 dan 4 sampai semua atau dirasa cukup dari file descriptions sudah ditagging.
6. Jalankan program python nomor 2 untuk menggabungkan semua file annotations yang sudah dibuat menjadi satu file `annotations.json`.
7. Buat file `training_data.spacy` dengan menjalankan program python nomor 3
8. Jalankan pelatihan NER dengan perintah berikut:

```bash
python -m spacy train base_config_gpu.cfg --output ./training_result --paths.train training_data.spacy --paths.dev training_data.spacy --gpu-id 0
```

9. Setelah pelatihan selesai, Anda akan menemukan model yang telah dilatih di dalam folder `training_result`.
10. Untuk menguji model yang telah dilatih dengan perubahan yang dapat dilihat, Anda dapat menggunakan program python nomor 4.
11. Untuk menguji model yang telah dilatih dengan hasil akhir tanpa debug, Anda dapat menggunakan program python nomor 5.
