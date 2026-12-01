# Sistem Real-Time Monitoring Kepatuhan APD (Alat Pelindung Diri)
### Berbasis Deep Learning YOLOv8 & OpenCV untuk Praktikum Pengolahan Citra Digital (PCD)

---

## 📌 Deskripsi Proyek
Proyek ini mengimplementasikan sistem visi komputer (*Computer Vision*) dan pembelajaran mendalam (*Deep Learning*) untuk mendeteksi serta memantau tingkat kepatuhan penggunaan Alat Pelindung Diri (APD) pada pekerja konstruksi/industri secara **real-time** melalui kamera webcam atau rekaman video.

Target deteksi utama:
1. **Pekerja / Manusia** (`Person`)
2. **Helm Proyek** (`Hardhat` / `Safety Helmet`)
3. **Rompi Keselamatan** (`Safety Vest`)

---

## 🚦 Aturan Logika Kepatuhan (Compliance Rule)
Sistem melakukan analisis geometri spasial (*Spatial Checking / Bounding Box Intersection*):
* **Kepala / Upper Body Zone**: Memvalidasi apakah helm berada di sepertiga bagian atas tubuh pekerja.
* **Badan / Torso Zone**: Memvalidasi apakah rompi berada di area dada hingga pinggang pekerja.

| Status | Warna Indikator | Kondisi Logika | Aksi Sistem |
| :--- | :--- | :--- | :--- |
| **PATUH (SAFE)** | 🟢 Hijau | Memakai Helm **DAN** Rompi | Dicatat sebagai pekerja aman |
| **PERINGATAN (WARNING)** | 🟡 Kuning | Memakai salah satu (Helm saja / Rompi saja) | Ditandai APD kurang lengkap |
| **PELANGGARAN (VIOLATION)** | 🔴 Merah | **TIDAK** memakai Helm maupun Rompi | Muncul banner peringatan & auto-snapshot |

---

## 📁 Struktur Direktori Proyek
```text
monitoring_apd/
├── models/                     # Tempat penyimpanan bobot model YOLOv8 (.pt)
│   └── best.pt                 # Model terlatih APD terbaik (YOLOv8)
├── samples/                    # Sampel gambar uji & hasil demo
│   ├── ds1_hard_hat_workers0.png
│   ├── demo_pengujian_dosen.jpg
│   └── ...
├── violations/                 # Folder penyimpanan otomatis foto bukti pelanggaran
├── compliance_logic.py         # Modul analisis geometri spasial & aturan K3 (Hybrid PCD HSV)
├── visualizer.py               # Modul overlay HUD profesional (OpenCV)
├── main.py                     # Skrip program utama (webcam / video / citra statis)
├── requirements.txt            # Daftar dependensi library Python
└── README.md                   # Dokumentasi teknis lengkap
```

---

## ⚙️ Panduan Setup Terminal & Instalasi

### 1. Masuk ke Direktori Proyek
Buka PowerShell atau Command Prompt, arahkan ke folder proyek:
```powershell
cd "d:\Semester 5\Pengolahan Citra Digital\monitoring_apd"
```

### 2. (Opsional) Membuat Virtual Environment
Jika ingin mengisolasi lingkungan Python:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Menginstal Dependensi
Pastikan library yang dibutuhkan terpasang:
```powershell
pip install -r requirements.txt
```

---

## 🚀 Cara Menjalankan Program (Instan & Otomatis)

### Cara Termudah (Menggunakan Skrip Otomatis):
Cukup jalankan salah satu perintah berikut di PowerShell atau Command Prompt:
```powershell
# Jalankan menu interaktif lengkap
.\run.ps1

# Atau jalankan langsung video CCTV
.\run.ps1 -Source "samples/uji_cctv.mp4"

# Atau jalankan webcam
.\run.ps1 -Source 0

# Atau double-click run.bat di File Explorer
.\run.bat
```

---

## 💻 Cara Menjalankan Manual (Python CLI)

### 1. Menjalankan Uji Video CCTV
```powershell
python main.py --source samples/uji_cctv.mp4
```

### 2. Menjalankan dengan Webcam Default (Index 0)
```powershell
python main.py --source 0
```

### 3. Menjalankan dengan Webcam USB Eksternal (Index 1)
```powershell
python main.py --source 1
```

### 4. Menguji Menggunakan File Gambar Sampel
```powershell
python main.py --source samples/uji_cctv.jpg
```

---

## 🎮 Kontrol Tombol Pintas Keyboard (Interactive Hotkeys)
Saat jendela webcam OpenCV aktif, Anda dapat menekan tombol:
* `[Q]` : Keluar dari program dengan aman.
* `[S]` : Mengambil snapshot manual frame saat ini.
* `[V]` : Mengaktifkan / Menonaktifkan auto-save bukti pelanggaran.
* `[R]` : Mereset counter statistik kepatuhan ke angka 0.

