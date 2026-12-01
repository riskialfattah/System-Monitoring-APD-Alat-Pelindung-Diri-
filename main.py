"""
=============================================================================
PROGRAM UTAMA: MONITORING KEPATUHAN APD REAL-TIME (YOLOv8 + OpenCV)
=============================================================================
Judul Proyek:
"Implementasi Computer Vision Berbasis Deep Learning untuk Monitoring 
Kepatuhan Penggunaan Alat Pelindung Diri (APD) Helm dan Rompi Safety secara Real-Time"

Deskripsi:
Skrip ini menjalankan inferensi Computer Vision secara real-time dari video stream
webcam, file video, atau berkas citra statis (JPG/PNG).

Fitur:
1. Deteksi Real-Time APD (Helm, Rompi, Orang) menggunakan model YOLOv8.
2. Analisis Spasial Kepatuhan (IoA & Posisi Kepala/Dada):
   - PATUH       (Hijau)  : Memakai Helm DAN Rompi.
   - PERINGATAN  (Kuning) : Memakai Helm saja ATAU Rompi saja.
   - PELANGGARAN (Merah)  : Tidak memakai Helm maupun Rompi.
3. Dashboard HUD Interaktif (FPS, Counter Patuh/Peringatan/Pelanggaran, % Kepatuhan).
4. Auto-Snapshot Pelanggaran: Menyimpan foto bukti pelanggaran ke folder /violations
   disertai jeda waktu (cooldown) anti-spam.
5. Dukungan Citra Statis (Foto CCTV / Uji Dokumen):
   Otomatis menyimpan hasil deteksi ke folder samples/hasil_<nama_file>.jpg.
6. Kontrol Keyboard Pintas:
   - [Q] / [ESC] : Keluar dari program
   - [S]         : Ambil screenshot manual kapan saja
   - [V]         : Aktifkan / Nonaktifkan auto-save snapshot
   - [R]         : Reset counter statistik ke 0

Penulis: Senior Computer Vision Engineer
=============================================================================
"""

import os
import sys
import time
import argparse
import glob
from typing import Tuple
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

# Tambahkan direktori root proyek ke path agar modul lokal selalu ditemukan
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from compliance_logic import ComplianceEngine
from visualizer import APDVisualizer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}


def parse_arguments():
    """Mengelola argumen baris perintah (CLI arguments)."""
    parser = argparse.ArgumentParser(
        description="Sistem Real-Time Monitoring Kepatuhan APD (Helm & Rompi) - PCD YOLOv8"
    )
    parser.add_argument(
        "--source", 
        type=str, 
        default="0",
        help="Sumber input: '0' untuk webcam default, '1' untuk webcam USB, atau path file gambar/video (contoh: samples/uji_cctv.jpg)"
    )
    default_model = os.path.join(BASE_DIR, "models", "best.pt")
    parser.add_argument(
        "--model", 
        type=str, 
        default=default_model,
        help="Path ke file bobot model YOLOv8 (.pt), default: models/best.pt"
    )
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25,
        help="Ambang batas kepercayaan (Confidence Threshold), default: 0.25"
    )
    parser.add_argument(
        "--cooldown", 
        type=float, 
        default=3.5,
        help="Jeda waktu (detik) antar auto-snapshot pelanggaran, default: 3.5 detik"
    )
    parser.add_argument(
        "--no-autosave", 
        action="store_true",
        help="Nonaktifkan penyimpanan otomatis foto pelanggaran saat startup"
    )
    parser.add_argument(
        "--width", 
        type=int, 
        default=1280,
        help="Resolusi lebar frame kamera yang diinginkan (default: 1280)"
    )
    parser.add_argument(
        "--height", 
        type=int, 
        default=720,
        help="Resolusi tinggi frame kamera yang diinginkan (default: 720)"
    )
    return parser.parse_args()


class APDMonitoringApp:
    """
    Kelas utama pengelola siklus hidup aplikasi monitoring APD:
    Inisialisasi Input -> Inferensi YOLOv8 -> Logika K3 -> Visualisasi -> Handler I/O.
    """
    def __init__(self, args):
        self.args = args
        self.model_path = args.model
        self.conf_threshold = args.conf
        self.cooldown_sec = args.cooldown
        self.auto_save = not args.no_autosave
        
        # Folder penyimpanan pelanggaran & snapshot
        self.violations_dir = os.path.join(BASE_DIR, "violations")
        os.makedirs(self.violations_dir, exist_ok=True)

        # Inisialisasi modul logika dan renderer
        print("[INFO] Menginisialisasi Compliance Engine...")
        self.engine = ComplianceEngine(iou_threshold=0.20)
        
        print("[INFO] Menginisialisasi Visualizer HUD...")
        self.visualizer = APDVisualizer()

        # Inisialisasi Model YOLOv8
        self.model = self._load_yolo_model(self.model_path)

        # Variabel Status & Manajemen Waktu
        self.last_violation_snapshot_time = 0.0
        self.total_saved_violations = 0
        self.fps_smoothed = 0.0
        self.prev_frame_time = time.time()

    def _load_yolo_model(self, model_path: str) -> YOLO:
        """Memuat bobot model YOLOv8 dan memvalidasi keberadaan file."""
        if not os.path.exists(model_path):
            print(f"\n[ERROR] File model '{model_path}' tidak ditemukan!")
            print("        Pastikan file bobot 'best.pt' tersedia di folder models/.")
            sys.exit(1)

        print(f"[INFO] Memuat model YOLOv8 dari: {model_path} ...")
        model = YOLO(model_path)
        print(f"[SUKSES] Model aktif: {model_path}")
        print(f"         Jumlah Kelas Terdaftar: {len(model.names)}")
        return model

    def _resolve_source_path(self, source_str: str) -> Tuple[str, str]:
        """
        Menyelesaikan lokasi file input secara cerdas dan toleran terhadap typo.
        Mengembalikan tuple: (resolved_path, input_type)
        input_type: 'webcam', 'image', 'video'
        """
        # 1. Cek apakah index webcam (angka)
        if source_str.isdigit():
            return source_str, "webcam"

        # 2. Cek path langsung (absolut atau relatif terhadap direktori kerja aktif)
        candidates = [
            source_str,
            os.path.join(BASE_DIR, source_str),
            os.path.join(BASE_DIR, "samples", source_str),
            os.path.join(BASE_DIR, "samples", os.path.basename(source_str))
        ]

        # 3. Tangani potensi typo ekstensi (misal: 'uji_cctv.jp' -> 'uji_cctv.jpg')
        base_without_ext, ext = os.path.splitext(source_str)
        if ext.lower() in [".jp", ".jpe"]:
            candidates.insert(0, base_without_ext + ".jpg")
            candidates.insert(1, os.path.join(BASE_DIR, "samples", os.path.basename(base_without_ext) + ".jpg"))

        for cand in candidates:
            if os.path.exists(cand) and os.path.isfile(cand):
                cand_ext = os.path.splitext(cand)[1].lower()
                if cand_ext in IMAGE_EXTENSIONS:
                    return os.path.abspath(cand), "image"
                else:
                    return os.path.abspath(cand), "video"

        # Jika masih tidak ditemukan, berikan pesan kesalahan edukatif & tampilkan file yang tersedia
        print(f"\n[ERROR] Sumber file '{source_str}' tidak ditemukan!")
        samples_dir = os.path.join(BASE_DIR, "samples")
        if os.path.exists(samples_dir):
            available_files = [f for f in os.listdir(samples_dir) if not f.startswith("hasil_")]
            print("[INFO] Berkas yang tersedia di folder samples/:")
            for f in available_files:
                print(f"       - samples/{f}")
            print("\nContoh perintah yang benar:")
            if available_files:
                print(f"       python main.py --source samples/{available_files[0]}")
            print("       python main.py --source 0  (untuk Webcam)")
        sys.exit(1)

    def save_violation_snapshot(self, frame: np.ndarray, is_manual: bool = False):
        """Menyimpan foto frame pelanggaran atau snapshot manual dengan timestamp."""
        now = datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S_%f")[:19]
        prefix = "MANUAL_SNAPSHOT" if is_manual else "PELANGGARAN_APD"
        filename = f"{prefix}_{timestamp_str}.jpg"
        save_path = os.path.join(self.violations_dir, filename)

        cv2.imwrite(save_path, frame)
        if is_manual:
            print(f"\n[FOTO] Snapshot manual disimpan: {save_path}")
        else:
            self.total_saved_violations += 1
            print(f"\n[ALERT] Bukti Pelanggaran disimpan (#{self.total_saved_violations}): {save_path}")

    def run_image_mode(self, image_path: str):
        """Mode pemrosesan khusus untuk citra statis (JPG/PNG)."""
        print(f"\n[INFO] Membuka citra statis: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] OpenCV gagal membaca berkas citra: {image_path}")
            return

        print("[INFO] Menjalankan inferensi YOLOv8 pada citra...")
        start_t = time.time()
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        inference_time_ms = (time.time() - start_t) * 1000.0
        fps_est = 1000.0 / max(inference_time_ms, 1e-3)

        # Analisis Spasial (dengan Verifikasi Warna Citra PCD)
        analysis = self.engine.analyze_frame(results[0].boxes, self.model.names, frame=frame)

        # Render Visualisasi
        annotated_frame = self.visualizer.render(
            frame=frame,
            analysis_result=analysis,
            fps=fps_est,
            auto_save=False
        )

        # Simpan otomatis salinan beranotasi ke folder samples/
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_save_path = os.path.join(BASE_DIR, "samples", f"hasil_{base_name}.jpg")
        cv2.imwrite(out_save_path, annotated_frame)
        print(f"[SUKSES] Hasil visualisasi deteksi disimpan di:")
        print(f"         {out_save_path}")

        # Simpan bukti pelanggaran BERANOTASI ke folder violations/ jika ada pelanggaran
        if analysis.get("has_violation", False) and self.auto_save:
            self.save_violation_snapshot(annotated_frame, is_manual=False)

        # Tampilkan ringkasan pada terminal
        counts = analysis["counts"]
        print("\n" + "=" * 55)
        print("          RINGKASAN ANALISIS CITRA APD          ")
        print("=" * 55)
        print(f"Total Pekerja Terdeteksi : {counts['total_persons']}")
        print(f"Jumlah Patuh (Hijau)     : {counts['safe']}")
        print(f"Jumlah Peringatan (Kuning): {counts['warning']}")
        print(f"Jumlah Pelanggaran (Merah): {counts['violation']}")
        print(f"Tingkat Kepatuhan        : {counts['compliance_rate']:.1f}%")
        print("=" * 55)

        # Tampilkan GUI OpenCV dengan rasio aspek asli agar tidak gepeng/melebar
        window_name = f"Hasil Deteksi APD - {os.path.basename(image_path)}"
        h_img, w_img = annotated_frame.shape[:2]
        scale = min(1280 / w_img, 720 / h_img)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, int(w_img * scale), int(h_img * scale))
        cv2.imshow(window_name, annotated_frame)

        print("\n[INFO] Menampilkan jendela GUI. Tekan tombol [Q] atau [ESC] pada keyboard untuk menutup jendela.")
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord('q'), ord('Q'), 27): # 'q' atau ESC
                break
            elif key in (ord('s'), ord('S')):
                self.save_violation_snapshot(annotated_frame, is_manual=True)

        cv2.destroyAllWindows()
        print("[INFO] Jendela ditutup. Selesai.")

    def run_video_mode(self, resolved_source: str, is_webcam: bool):
        """Mode pemrosesan berulang (streaming) untuk Webcam dan Video."""
        if is_webcam:
            cam_idx = int(resolved_source)
            print(f"[INFO] Membuka Webcam Index: {cam_idx} ...")
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                print(f"[INFO] CAP_DSHOW gagal, mencoba default backend...")
                cap = cv2.VideoCapture(cam_idx)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        else:
            print(f"[INFO] Membuka video: {resolved_source}")
            cap = cv2.VideoCapture(resolved_source)

        if not cap.isOpened():
            print(f"[FATAL] Gagal membuka sumber video: {resolved_source}")
            print("        Pastikan webcam terhubung dan tidak sedang digunakan aplikasi lain.")
            return

        window_name = "Sistem Monitoring Kepatuhan APD - Praktikum PCD"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        print("\n=======================================================")
        print("SISTEM MONITORING APD REAL-TIME BERHASIL DIMULAI")
        print("Kontrol Keyboard:")
        print("  [Q] : Keluar")
        print("  [S] : Ambil Snapshot Manual")
        print("  [V] : Toggle Auto-Save Pelanggaran")
        print("  [R] : Reset Statistik Counter")
        print("=======================================================\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    if not is_webcam:
                        # Putar ulang video jika habis (looping playback)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        print("[PERINGATAN] Gagal membaca frame webcam. Mencoba kembali...")
                        time.sleep(0.05)
                        continue

                # 1. Hitung FPS dengan pemulusan eksponensial (EMA)
                curr_time = time.time()
                time_delta = curr_time - self.prev_frame_time
                self.prev_frame_time = curr_time
                instant_fps = 1.0 / max(time_delta, 1e-5)
                self.fps_smoothed = (0.85 * self.fps_smoothed) + (0.15 * instant_fps) if self.fps_smoothed > 0 else instant_fps

                # 2. Inferensi YOLOv8
                results = self.model(frame, conf=self.conf_threshold, verbose=False)
                yolo_boxes = results[0].boxes

                # 3. Logika Spasial K3 (dengan Verifikasi Warna Citra PCD)
                analysis = self.engine.analyze_frame(yolo_boxes, self.model.names, frame=frame)

                # 4. Render HUD Display & Bounding Boxes
                annotated_frame = self.visualizer.render(
                    frame=frame,
                    analysis_result=analysis,
                    fps=self.fps_smoothed,
                    auto_save=self.auto_save,
                    snapshot_cooldown=max(0.0, self.cooldown_sec - (curr_time - self.last_violation_snapshot_time))
                )

                # 5. Auto-Snapshot Bukti Pelanggaran Beranotasi Lengkap (Bounding Box & Alert)
                if analysis.get("has_violation", False) and self.auto_save:
                    time_since_last = curr_time - self.last_violation_snapshot_time
                    if time_since_last >= self.cooldown_sec:
                        self.last_violation_snapshot_time = curr_time
                        self.save_violation_snapshot(annotated_frame, is_manual=False)

                # 6. Tampilkan Jendela OpenCV
                cv2.imshow(window_name, annotated_frame)

                # 7. Tangani Input Keyboard
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    print("\n[INFO] Pengguna menghentikan monitoring.")
                    break
                elif key in (ord('s'), ord('S')):
                    self.save_violation_snapshot(annotated_frame, is_manual=True)
                elif key in (ord('v'), ord('V')):
                    self.auto_save = not self.auto_save
                    status_str = "DIAKTIFKAN" if self.auto_save else "DINONAKTIFKAN"
                    print(f"[INFO] Auto-Save Snapshot Pelanggaran: {status_str}")
                elif key in (ord('r'), ord('R')):
                    self.engine.reset_statistics()
                    print("[INFO] Counter statistik berhasil di-reset ke 0.")

        except KeyboardInterrupt:
            print("\n[INFO] Program dihentikan melalui terminal.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Kamera dilepas dan semua jendela OpenCV ditutup.")

    def run(self):
        """Memilih alur kerja berdasarkan jenis sumber input."""
        resolved_source, source_type = self._resolve_source_path(self.args.source)
        if source_type == "image":
            self.run_image_mode(resolved_source)
        else:
            self.run_video_mode(resolved_source, is_webcam=(source_type == "webcam"))


def main():
    args = parse_arguments()
    app = APDMonitoringApp(args)
    app.run()


if __name__ == "__main__":
    main()
