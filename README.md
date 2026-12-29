# Dashboard Penelitian Deteksi Burung Walet

Dashboard Streamlit untuk penelitian **"Modifikasi Zero-DCE Berbasis CBAM untuk Enhancement Citra Low-Light CCTV Inframerah pada Kandang Burung Walet"** dengan model deteksi objek **YOLO12n**.

Dashboard ini menampilkan dan membandingkan 10 model (5 skenario × 2 konfigurasi epoch), inspeksi dataset Original vs Zero-DCE vs Zero-DCE + CBAM, serta inferensi deteksi burung walet pada gambar, video, dan kamera.

## Prasyarat

- Python **3.10 atau lebih baru**
- `pip` (disarankan menggunakan virtual environment)
- FFmpeg (opsional, untuk konversi video hasil deteksi agar dapat diputar di browser)
- Kamera/webcam (opsional, untuk mode Kamera)

## Instalasi

1. Buka terminal di folder proyek ini.

2. Buat virtual environment (opsional tetapi disarankan):

```bash
# Windows (PowerShell / CMD)
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

> Jika menggunakan Python Launcher di Windows, Anda bisa memakai `py -3.10 -m venv .venv`.

3. Pasang dependensi:

```bash
pip install -r requirements.txt
```

Dependensi utama: `streamlit`, `ultralytics` (YOLO), `opencv-python-headless`, `pillow`, `numpy`, `pandas`.

## Menjalankan Dashboard

Pastikan terminal berada di folder utama proyek (folder yang berisi `main.py`, `100 Epoch`, `200 Epoch`, dan `Dataset`), lalu jalankan:

```bash
streamlit run main.py
```

Browser akan terbuka otomatis di `http://localhost:8501`. Jika tidak terbuka, buka alamat tersebut secara manual.

Untuk menghentikan server, tekan `Ctrl + C` di terminal.

> Catatan: saat pertama kali dibuka, dashboard akan membaca statistik dataset, file `results.csv`, notebook evaluasi, dan menganalisis kualitas citra. Proses ini bisa memakan waktu beberapa detik. Hasilnya disimpan di cache sehingga pembukaan berikutnya lebih cepat.

## Halaman Dashboard

| Halaman | Isi |
| --- | --- |
| **Ringkasan** | Statistik dataset, tabel peringkat seluruh model, ringkasan model terbaik, dan grafik perbandingan skor test/validasi. |
| **Perbandingan Model** | Filter berdasarkan epoch dan skenario; kurva metrik validasi, kurva loss, perbandingan skor akhir (validasi dan test), evaluasi lintas dataset, serta selisih terhadap Baseline. |
| **Detail Model** | Kurva training, ringkasan epoch, validasi (PR/F1/P/R curve, confusion matrix, batch visual), evaluasi test dari folder `val`/`val-2`, batch training, unduhan `best.pt`, `last.pt`, `results.csv`, dan `args.yaml`. |
| **Inspeksi Dataset** | Statistik dataset Original, Zero-DCE, dan Zero-DCE + CBAM, kecocokan nama file dan anotasi, analisis kecerahan/kontras/entropi, histogram luminansi, perbandingan gambar berdampingan dengan opsi bounding box, serta distribusi label. |
| **Deteksi Walet** | Inferensi YOLO12n pada gambar, video, atau kamera menggunakan weight model yang dipilih. |

Skenario model yang dikenali:

- **Baseline** — YOLO12n pada citra Original
- **CBAM** — YOLO12n + CBAM pada citra Original
- **Zero-DCE** — YOLO12n pada citra hasil enhancement Zero-DCE
- **Zero-DCE + CBAM** — YOLO12n + CBAM pada citra hasil enhancement Zero-DCE
- **Preprocess Zero-DCE + CBAM** — YOLO12n pada citra hasil preprocessing Zero-DCE yang dimodifikasi CBAM

## Menyiapkan Dataset dari File ZIP

Dashboard membutuhkan tiga dataset yang sudah diekstrak di dalam folder `Dataset/` dengan nama folder yang persis seperti berikut:

- `Dataset/TESIS_WALET_MURNI-4_original/` — dataset citra asli
- `Dataset/TESIS_WALET_MURNI-4_zerodce/` — dataset citra hasil enhancement Zero-DCE
- `Dataset/TESIS_WALET_MURNI-4_zerodce_cbam/` — dataset citra hasil preprocessing Zero-DCE + CBAM

Dataset `TESIS_WALET_MURNI-4_zerodce_cbam` boleh berada langsung di folder tersebut atau terbungkus folder `content/` (dashboard mendeteksi keduanya otomatis).

Ketiga file ZIP sudah memiliki folder utama di dalamnya, sehingga cukup diekstrak langsung ke folder `Dataset/`.

### 1. Letakkan file ZIP di folder `Dataset/`

Pastikan ketiga file berikut berada di dalam folder `Dataset/` (sejajar dengan `main.py`):

- `Dataset/TESIS_WALET_MURNI-4_original.zip`
- `Dataset/TESIS_WALET_MURNI-4_zerodce.zip`
- `Dataset/TESIS_WALET_MURNI-4_zerodce_cbam.zip`

### 2. Ekstrak file ZIP

Pilih salah satu cara sesuai sistem operasi Anda. Jalankan perintah dari folder utama proyek (folder yang berisi `main.py`).

**Windows (PowerShell):**

```powershell
Expand-Archive -Path "Dataset\TESIS_WALET_MURNI-4_original.zip" -DestinationPath "Dataset" -Force
Expand-Archive -Path "Dataset\TESIS_WALET_MURNI-4_zerodce.zip" -DestinationPath "Dataset" -Force
Expand-Archive -Path "Dataset\TESIS_WALET_MURNI-4_zerodce_cbam.zip" -DestinationPath "Dataset" -Force
```

**Windows (CMD):**

```cmd
tar -xf "Dataset\TESIS_WALET_MURNI-4_original.zip" -C "Dataset"
tar -xf "Dataset\TESIS_WALET_MURNI-4_zerodce.zip" -C "Dataset"
tar -xf "Dataset\TESIS_WALET_MURNI-4_zerodce_cbam.zip" -C "Dataset"
```

**macOS / Linux:**

```bash
unzip Dataset/TESIS_WALET_MURNI-4_original.zip -d Dataset
unzip Dataset/TESIS_WALET_MURNI-4_zerodce.zip -d Dataset
unzip Dataset/TESIS_WALET_MURNI-4_zerodce_cbam.zip -d Dataset
```

**Python (semua sistem operasi):**

```bash
python -c "import zipfile; zipfile.ZipFile('Dataset/TESIS_WALET_MURNI-4_original.zip').extractall('Dataset')"
python -c "import zipfile; zipfile.ZipFile('Dataset/TESIS_WALET_MURNI-4_zerodce.zip').extractall('Dataset')"
python -c "import zipfile; zipfile.ZipFile('Dataset/TESIS_WALET_MURNI-4_zerodce_cbam.zip').extractall('Dataset')"
```

### 3. Pastikan struktur hasil ekstrak sesuai

Setelah diekstrak, struktur folder `Dataset/` harus terlihat seperti ini:

```text
Dataset/
├── TESIS_WALET_MURNI-4_original/
│   ├── data.yaml
│   ├── README.dataset.txt
│   ├── README.roboflow.txt
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── TESIS_WALET_MURNI-4_zerodce/
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── TESIS_WALET_MURNI-4_zerodce_cbam/
│   ├── data.yaml (atau content/data.yaml)
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── (file ZIP boleh tetap disimpan atau dihapus setelah diekstrak)
```

Hal yang perlu dipastikan:

- `data.yaml`, `train/`, `valid/`, dan `test/` berada **langsung** di bawah `Dataset/TESIS_WALET_MURNI-4_original/`, `Dataset/TESIS_WALET_MURNI-4_zerodce/`, dan `Dataset/TESIS_WALET_MURNI-4_zerodce_cbam/` (khusus dataset terakhir, boleh terbungkus folder `content/`).
- Di dalam setiap folder split (`train`, `valid`, `test`) terdapat subfolder `images/` dan `labels/` yang berdampingan.
- Nama file label (`.txt`) harus sama dengan nama file gambar (`.jpg`) tanpa ekstensi.
- Jumlah gambar per dataset: **491 train**, **46 valid**, dan **24 test** (total 561 gambar). Anotasi label pada dataset Original, Zero-DCE, dan Zero-DCE + CBAM identik.
- Jika hasil ekstrak masih bertingkat, misalnya terbentuk `Dataset/TESIS_WALET_MURNI-4_original/TESIS_WALET_MURNI-4_original/train/...`, pindahkan isi folder bagian dalam ke folder luarnya agar `data.yaml` dan folder split berada langsung di bawah `Dataset/TESIS_WALET_MURNI-4_original/`.
- Jika nama folder hasil ekstrak berbeda, ganti namanya menjadi persis `TESIS_WALET_MURNI-4_original`, `TESIS_WALET_MURNI-4_zerodce`, dan `TESIS_WALET_MURNI-4_zerodce_cbam`, karena dashboard mengenali dataset dari nama folder tersebut.

Verifikasi cepat jumlah gambar (PowerShell):

```powershell
(Get-ChildItem "Dataset\TESIS_WALET_MURNI-4_original\train\images" -File).Count
(Get-ChildItem "Dataset\TESIS_WALET_MURNI-4_original\valid\images" -File).Count
(Get-ChildItem "Dataset\TESIS_WALET_MURNI-4_original\test\images" -File).Count
```

> Catatan: `data.yaml` pada dataset Zero-DCE masih berisi path lama (`path: /content/TESIS_WALET_MURNI-4_zerodce`). Dashboard tidak membutuhkan nilai path tersebut karena hanya membaca struktur folder `Dataset/`, tetapi path itu perlu disesuaikan bila Anda ingin melatih ulang model dari folder lokal.

## Struktur Folder yang Dibutuhkan

Dashboard menemukan model dan dataset secara otomatis berdasarkan struktur folder berikut. Jangan mengubah nama folder utama agar data terbaca.

```text
.
├── main.py
├── requirements.txt
├── 100 Epoch/
│   ├── YOLO12n_Baseline_Model_100-Epoch/.../runs/detect/Walet_Detection/results.csv
│   ├── YOLO12n_CBAM_Model_100-Epoch/.../results.csv
│   ├── YOLO12n_Zero_DCE_Model_100-Epoch/.../results.csv
│   ├── YOLO12n_Zero_DCE+CBAM_100-Epoch/.../results.csv
│   ├── YOLO12n_Preprocess_Zero_DCE_CBAM_100_Epoch/.../results.csv
│   └── *.ipynb
├── 200 Epoch/
│   ├── YOLO12n_Baseline_Model_200-Epoch/.../results.csv
│   ├── YOLO12n_CBAM-200-Epoch/.../results.csv
│   ├── YOLO12n_Zero_DCE-200-Epoch/.../results.csv
│   ├── YOLO12n_Zero_DCE+CBAM_200-Epoch/.../results.csv
│   ├── YOLO12n_Preprocess_Zero_DCE_CBAM_200_Epoch/.../results.csv
│   └── *.ipynb
└── Dataset/
    ├── TESIS_WALET_MURNI-4_original/
    │   ├── train/{images,labels}
    │   ├── valid/{images,labels}
    │   ├── test/{images,labels}
    │   └── data.yaml
    ├── TESIS_WALET_MURNI-4_zerodce/
    │   ├── train/{images,labels}
    │   ├── valid/{images,labels}
    │   ├── test/{images,labels}
    │   └── data.yaml
    └── TESIS_WALET_MURNI-4_zerodce_cbam/
        ├── train/{images,labels}
        ├── valid/{images,labels}
        ├── test/{images,labels}
        └── data.yaml (atau content/data.yaml)
```

Setiap run model harus memiliki:

- `results.csv` (metrik training per epoch)
- `args.yaml` (konfigurasi training)
- `weights/best.pt` dan `weights/last.pt`
- Artefak evaluasi berupa `BoxPR_curve.svg`, `BoxF1_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `confusion_matrix.svg`, dan `confusion_matrix_normalized.svg`

Metrik test diambil dari output sel `model.val` di notebook (`split="test"`). Folder `val`, `val-2`, `val-3`, dst. (yang berisi artefak) digunakan sebagai artefak visual evaluasi test.

## Troubleshooting

- **`ModuleNotFoundError` saat menjalankan Streamlit**
  Pastikan virtual environment sudah aktif dan jalankan `pip install -r requirements.txt`.

- **`ImportError: libGL.so.1: cannot open shared object file` di Streamlit Cloud**
  `ultralytics` memasang `opencv-python` (bukan headless) yang membutuhkan library sistem `libGL`. File `packages.txt` di root proyek sudah berisi `libgl1` dan `libglib2.0-0` agar Streamlit Cloud memasangnya saat build. Setelah menambahkan `packages.txt`, lakukan *Reboot app* / *Redeploy* agar dependensi sistem terpasang.

- **`ModuleNotFoundError: No module named 'cv2'` di Streamlit Cloud**
  Pastikan `requirements.txt` berisi `opencv-python-headless` dan framework sudah melakukan *Clear cache* lalu *Reboot app*.

- **Model atau dataset tidak muncul**
  Periksa kembali nama folder `100 Epoch`, `200 Epoch`, dan `Dataset` serta keberadaan file `results.csv` di dalam folder run.

- **Video hasil deteksi tidak bisa diputar di browser**
  Pasang FFmpeg dan pastikan perintah `ffmpeg` tersedia di PATH. Tanpa FFmpeg, video hasil tetap dapat diunduh, tetapi mungkin tidak diputar di semua browser.

- **Kamera tidak bisa diakses**
  Browser akan meminta izin kamera. Pastikan izin diberikan dan perangkat memiliki webcam.

- **Deteksi gambar/video terasa lambat**
  Inferensi memakai YOLO12n dengan `imgsz=640`. Waktu proses bergantung pada spesifikasi perangkat dan panjang video. Anda dapat menaikkan confidence threshold untuk mengurangi deteksi.

- **Port 8501 sudah digunakan**
  Jalankan pada port lain:

  ```bash
  streamlit run main.py --server.port 8502
  ```
