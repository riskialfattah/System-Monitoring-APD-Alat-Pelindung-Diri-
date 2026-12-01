"""
=============================================================================
MODUL VISUALISASI COMPUTER VISION / HUD OVERLAY RENDERER
=============================================================================
Deskripsi:
Modul ini bertugas menggambar antarmuka visual (Overlay Heads-Up Display)
pada frame video OpenCV secara profesional, modern, dan informatif:
1. Bounding Box Person dengan warna sesuai status kepatuhan (Hijau, Kuning, Merah).
2. Corner Brackets (sudut modern CCTV/Smart Vision).
3. Header Tag & Detail APD (Helm & Rompi) per individu.
4. Bounding Box Spesifik Komponen APD:
   - Helm Terpasang: Kotak Biru Sian / Hijau [V] Helm Safety
   - Tanpa Helm: Kotak Merah [X] Tanpa Helm Safety
   - Rompi Terpasang: Kotak Oranye / Hijau [V] Rompi Safety
   - Tanpa Rompi: Kotak Merah [X] Tanpa Rompi Safety
5. Top HUD Dashboard semi-transparan (Alpha Blending) berisi:
   - Judul Proyek
   - Counter Real-Time (Patuh, Peringatan, Pelanggaran)
   - Persentase Kepatuhan (%)
   - Live FPS Counter
6. Bottom Status Bar berisi panduan tombol interaktif keyboard.
7. Banner Peringatan jika terdeteksi pelanggaran.

Penulis: Senior Computer Vision Engineer (untuk Praktikum PCD)
=============================================================================
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple


class APDVisualizer:
    """
    Renderer visual untuk menampilkan hasil deteksi dan analisis kepatuhan APD.
    """
    def __init__(self):
        # Palet Warna Standar (Format BGR OpenCV)
        self.COLOR_SAFE = (46, 204, 113)       # Hijau Emerald
        self.COLOR_WARNING = (0, 215, 255)     # Kuning Amber
        self.COLOR_VIOLATION = (30, 30, 235)   # Merah Crimson
        self.COLOR_HARDHAT = (255, 210, 0)     # Biru Sian / Biru Terang
        self.COLOR_VEST = (0, 140, 255)        # Oranye Terang
        self.COLOR_DARK_BG = (20, 24, 28)      # Abu-abu Gelap (HUD Bar)
        self.COLOR_WHITE = (255, 255, 255)
        self.COLOR_BLACK = (10, 10, 10)

        # Font OpenCV
        self.FONT = cv2.FONT_HERSHEY_SIMPLEX

    def draw_corner_rect(self, img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], 
                         color: Tuple[int, int, int], thickness: int = 2, corner_len: int = 15):
        """
        Menggambar bounding box dengan aksen sudut (Corner Brackets) bergaya Smart Camera CCTV.
        """
        x1, y1 = pt1
        x2, y2 = pt2
        w = x2 - x1
        h = y2 - y1
        c_len = min(corner_len, int(w * 0.25), int(h * 0.25))

        # Kotak utama tipis
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # 4 Sudut tebal (Corner Brackets)
        t = thickness
        # Top-Left
        cv2.line(img, (x1, y1), (x1 + c_len, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + c_len), color, t, cv2.LINE_AA)
        # Top-Right
        cv2.line(img, (x2, y1), (x2 - c_len, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + c_len), color, t, cv2.LINE_AA)
        # Bottom-Left
        cv2.line(img, (x1, y2), (x1 + c_len, y2), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - c_len), color, t, cv2.LINE_AA)
        # Bottom-Right
        cv2.line(img, (x2, y2), (x2 - c_len, y2), color, t, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - c_len), color, t, cv2.LINE_AA)

    def draw_top_hud(self, frame: np.ndarray, counts: Dict[str, Any], fps: float) -> np.ndarray:
        """
        Menggambar Dashboard Top Bar semi-transparan di bagian atas frame.
        """
        h, w = frame.shape[:2]
        hud_height = 80
        
        # Buat overlay gelap semi-transparan (Alpha Blending)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_height), self.COLOR_DARK_BG, -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        # Garis pemisah bawah HUD
        cv2.line(frame, (0, hud_height), (w, hud_height), (60, 68, 76), 1, cv2.LINE_AA)

        # 1. Judul Aplikasi (Kiri Atas)
        title_text = "SISTEM MONITORING KEPATUHAN APD REAL-TIME"
        cv2.putText(frame, title_text, (18, 28), self.FONT, 0.65, self.COLOR_WHITE, 2, cv2.LINE_AA)
        
        sub_title = "Laboratorium Pengolahan Citra Digital (YOLOv8 + OpenCV)"
        cv2.putText(frame, sub_title, (18, 48), self.FONT, 0.42, (170, 180, 190), 1, cv2.LINE_AA)

        # 2. Indikator FPS
        fps_color = self.COLOR_SAFE if fps >= 20.0 else (self.COLOR_WARNING if fps >= 12.0 else self.COLOR_VIOLATION)
        fps_str = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_str, (18, 68), self.FONT, 0.45, fps_color, 1, cv2.LINE_AA)

        # 3. Kumpulan Kartu Statistik Counter
        safe_cnt = counts.get("safe", 0)
        warn_cnt = counts.get("warning", 0)
        viol_cnt = counts.get("violation", 0)
        comp_rate = counts.get("compliance_rate", 100.0)

        if comp_rate >= 80.0:
            rate_color = self.COLOR_SAFE
        elif comp_rate >= 50.0:
            rate_color = self.COLOR_WARNING
        else:
            rate_color = self.COLOR_VIOLATION

        card_w = 95
        card_h = 56
        spacing = 10
        start_x = w - 15 - (card_w * 4 + spacing * 3)
        if start_x < 360:
            start_x = 360

        metrics = [
            ("PATUH", f"{safe_cnt}", self.COLOR_SAFE),
            ("PERINGATAN", f"{warn_cnt}", self.COLOR_WARNING),
            ("PELANGGARAN", f"{viol_cnt}", self.COLOR_VIOLATION),
            ("KEPATUHAN", f"{comp_rate:.0f}%", rate_color)
        ]

        for i, (label, val, col) in enumerate(metrics):
            cx = start_x + i * (card_w + spacing)
            cy = 12
            cv2.rectangle(frame, (cx, cy), (cx + card_w, cy + card_h), (35, 40, 48), -1)
            cv2.rectangle(frame, (cx, cy), (cx + card_w, cy + card_h), col, 1, cv2.LINE_AA)
            cv2.putText(frame, label, (cx + 6, cy + 18), self.FONT, 0.36, (200, 205, 210), 1, cv2.LINE_AA)
            cv2.putText(frame, val, (cx + 8, cy + 45), self.FONT, 0.75, col, 2, cv2.LINE_AA)

        return frame

    def draw_bottom_bar(self, frame: np.ndarray, auto_save: bool, snapshot_cooldown: float) -> np.ndarray:
        """
        Menggambar Bottom Bar semi-transparan berisi instruksi tombol pintas.
        """
        h, w = frame.shape[:2]
        bar_h = 32
        y1 = h - bar_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y1), (w, h), (15, 18, 22), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.line(frame, (0, y1), (w, y1), (50, 58, 66), 1, cv2.LINE_AA)

        save_status = "AKTIF" if auto_save else "NONAKTIF"
        help_text = (
            f"[Q] Keluar  |  [S] Snapshot Manual  |  [V] Auto-Save Snapshot: {save_status}  |  [R] Reset Statistik"
        )
        cv2.putText(frame, help_text, (15, h - 10), self.FONT, 0.40, self.COLOR_WHITE, 1, cv2.LINE_AA)
        return frame

    def draw_sub_label(self, frame: np.ndarray, text: str, pt1: Tuple[int, int], 
                       box_color: Tuple[int, int, int], text_color: Tuple[int, int, int] = (255, 255, 255)):
        """Utilitas menggambar label dengan latar belakang kotak kecil agar jelas terbaca."""
        x, y = pt1
        (tw, th), bl = cv2.getTextSize(text, self.FONT, 0.38, 1)
        bg_y1 = max(0, y - th - 6)
        bg_y2 = y
        bg_x2 = x + tw + 8
        cv2.rectangle(frame, (x, bg_y1), (bg_x2, bg_y2), box_color, -1)
        cv2.putText(frame, text, (x + 4, y - 4), self.FONT, 0.38, text_color, 1, cv2.LINE_AA)

    def draw_person_compliance(self, frame: np.ndarray, person_eval) -> np.ndarray:
        """
        Menggambar anotasi lengkap untuk satu objek individu pekerja.
        """
        p = person_eval.box
        x1, y1 = int(p.x1), int(p.y1)
        x2, y2 = int(p.x2), int(p.y2)
        color = person_eval.color

        # 1. Bounding Box Utama Pekerja dengan Corner Brackets
        self.draw_corner_rect(frame, (x1, y1), (x2, y2), color, thickness=3, corner_len=18)

        # 2. Header Badge Status (di atas bounding box)
        status_text = f"[{person_eval.status}] {person_eval.detail_text}"
        (tw, th), baseline = cv2.getTextSize(status_text, self.FONT, 0.48, 1)

        badge_y1 = max(82, y1 - th - 12)
        badge_y2 = badge_y1 + th + 10
        badge_x2 = x1 + tw + 16

        cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        text_color = self.COLOR_BLACK if person_eval.status_id == "WARNING" else self.COLOR_WHITE
        cv2.putText(frame, status_text, (x1 + 8, badge_y2 - 6), self.FONT, 0.48, text_color, 1, cv2.LINE_AA)

        # 3. Sub-Badge Info APD di bawah kaki
        info_helmet = "[V] Helm" if person_eval.has_hardhat else "[X] Helm"
        info_vest = "[V] Rompi" if person_eval.has_vest else "[X] Rompi"
        sub_text = f"{info_helmet} | {info_vest}"

        sub_y = y2 + 16 if y2 + 20 < frame.shape[0] - 35 else y2 - 8
        cv2.putText(frame, sub_text, (x1 + 4, sub_y), self.FONT, 0.42, color, 1, cv2.LINE_AA)

        # 4. GAMBAR KOMPONEN KEPALA (HELM vs TANPA HELM)
        if person_eval.has_hardhat and person_eval.hardhat_box is not None:
            hb = person_eval.hardhat_box
            hx1, hy1, hx2, hy2 = int(hb.x1), int(hb.y1), int(hb.x2), int(hb.y2)
            cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), self.COLOR_HARDHAT, 2, cv2.LINE_AA)
            self.draw_sub_label(frame, f"[V] Helm Safety ({hb.conf:.2f})", (hx1, hy1), self.COLOR_HARDHAT, self.COLOR_BLACK)
        elif not person_eval.has_hardhat and person_eval.no_hardhat_box is not None:
            nh = person_eval.no_hardhat_box
            nx1, ny1, nx2, ny2 = int(nh.x1), int(nh.y1), int(nh.x2), int(nh.y2)
            # Kotak merah tegas penanda pelanggaran helm
            cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), self.COLOR_VIOLATION, 2, cv2.LINE_AA)
            self.draw_sub_label(frame, "[X] Tanpa Helm Safety", (nx1, ny1), self.COLOR_VIOLATION, self.COLOR_WHITE)

        # 5. GAMBAR KOMPONEN BADAN (ROMPI vs TANPA ROMPI)
        if person_eval.has_vest and person_eval.vest_box is not None:
            vb = person_eval.vest_box
            vx1, vy1, vx2, vy2 = int(vb.x1), int(vb.y1), int(vb.x2), int(vb.y2)
            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), self.COLOR_VEST, 2, cv2.LINE_AA)
            self.draw_sub_label(frame, f"[V] Rompi Safety ({vb.conf:.2f})", (vx1, vy1), self.COLOR_VEST, self.COLOR_WHITE)
        elif not person_eval.has_vest and person_eval.no_vest_box is not None:
            nv = person_eval.no_vest_box
            nvx1, nvy1, nvx2, nvy2 = int(nv.x1), int(nv.y1), int(nv.x2), int(nv.y2)
            # Kotak merah tegas penanda pelanggaran rompi
            cv2.rectangle(frame, (nvx1, nvy1), (nvx2, nvy2), self.COLOR_VIOLATION, 2, cv2.LINE_AA)
            self.draw_sub_label(frame, "[X] Tanpa Rompi Safety", (nvx1, nvy1), self.COLOR_VIOLATION, self.COLOR_WHITE)

        return frame

    def draw_violation_banner(self, frame: np.ndarray) -> np.ndarray:
        """
        Menampilkan banner peringatan berkedip/menyala jika ada pelanggaran aktif.
        """
        h, w = frame.shape[:2]
        banner_h = 28
        y1 = 81
        y2 = y1 + banner_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y1), (w, y2), (20, 20, 220), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        alert_text = "[PERINGATAN K3] TERDETEKSI PELANGGARAN APD PADA AREA KERJA!"
        (tw, th), _ = cv2.getTextSize(alert_text, self.FONT, 0.48, 2)
        tx = max(10, (w - tw) // 2)
        cv2.putText(frame, alert_text, (tx, y1 + 19), self.FONT, 0.48, self.COLOR_WHITE, 2, cv2.LINE_AA)
        return frame

    def render(self, frame: np.ndarray, analysis_result: Dict[str, Any], fps: float, 
               auto_save: bool = True, snapshot_cooldown: float = 0.0) -> np.ndarray:
        """
        Fungsi orkestrasi visual: menggabungkan semua komponen overlay ke frame.
        """
        annotated_frame = frame.copy()

        # 1. Gambar setiap individu pekerja
        persons = analysis_result.get("persons", [])
        for person in persons:
            self.draw_person_compliance(annotated_frame, person)

        # 2. Gambar Top HUD Dashboard
        counts = analysis_result.get("counts", {})
        self.draw_top_hud(annotated_frame, counts, fps)

        # 3. Banner Peringatan jika ada pelanggaran
        if analysis_result.get("has_violation", False):
            self.draw_violation_banner(annotated_frame)

        # 4. Bottom Navigation Bar
        self.draw_bottom_bar(annotated_frame, auto_save, snapshot_cooldown)

        return annotated_frame
