"""
=============================================================================
MODUL LOGIKA KEPATUHAN ALAT PELINDUNG DIRI (APD) / PPE COMPLIANCE ENGINE
=============================================================================
Deskripsi:
Modul ini bertugas menerima hasil bounding box deteksi objek dari model YOLOv8,
kemudian melakukan analisis spasial (Spatial Checking / Bounding Box Intersection)
antara objek 'Person' (Pekerja) dengan objek APD:
1. 'Hardhat' (Helm Keselamatan) pada area kepala / upper body.
2. 'Safety Vest' (Rompi Keselamatan) pada area dada / torso.
3. 'NO-Hardhat' (Pelanggaran: Kepala Tanpa Helm).
4. 'NO-Safety Vest' (Pelanggaran: Badan Tanpa Rompi).

Fitur Hybrid Vision (PCD):
- Memadukan Deep Learning (YOLOv8) dengan Pengolahan Citra Digital Klasik
  (Segmentasi Ruang Warna HSV High-Visibility Orange & Neon Yellow) untuk
  memastikan rompi keselamatan terverifikasi dengan akurat.
- Menyediakan bounding box pelanggaran spesifik pada kepala (Tanpa Helm)
  dan badan (Tanpa Rompi) agar visualisasi sangat jelas bagi penguji/dosen.

Penulis: Senior Computer Vision Engineer (untuk Praktikum PCD)
=============================================================================
"""

from typing import List, Dict, Tuple, Any, Optional
import cv2
import numpy as np


class BoundingBox:
    """
    Kelas representasi Bounding Box koordinat [x1, y1, x2, y2].
    Menyediakan method kalkulasi geometri (luas, titik pusat, rasio irisan).
    """
    def __init__(self, x1: float, y1: float, x2: float, y2: float, conf: float, class_id: int, class_name: str):
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.conf = float(conf)
        self.class_id = int(class_id)
        self.class_name = class_name.lower().strip()

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Titik tengah (centroid) dari bounding box [cx, cy]."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def intersection_area(self, other: 'BoundingBox') -> float:
        """Menghitung luas irisan (overlap) dengan bounding box lain."""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        return inter_w * inter_h

    def intersection_over_self(self, other: 'BoundingBox') -> float:
        """
        Intersection over Area (IoA) terhadap luas diri sendiri.
        Digunakan untuk menguji seberapa besar bagian APD berada di dalam area tubuh.
        """
        if self.area <= 0:
            return 0.0
        return self.intersection_area(other) / self.area


class PersonCompliance:
    """
    Menyimpan status evaluasi kepatuhan untuk satu individu (Person).
    """
    def __init__(self, person_box: BoundingBox):
        self.box = person_box
        
        # Bounding box APD Positif (Terpasang)
        self.hardhat_box: Optional[BoundingBox] = None
        self.vest_box: Optional[BoundingBox] = None
        
        # Bounding box APD Negatif (Pelanggaran Spesifik)
        self.no_hardhat_box: Optional[BoundingBox] = None
        self.no_vest_box: Optional[BoundingBox] = None
        
        # Boolean penanda APD
        self.has_hardhat: bool = False
        self.has_vest: bool = False
        
        # Status kepatuhan
        self.status: str = "PELANGGARAN" # PATUH | PERINGATAN | PELANGGARAN
        self.status_id: str = "VIOLATION" # SAFE | WARNING | VIOLATION
        self.color: Tuple[int, int, int] = (30, 30, 235) # BGR format: Merah
        self.detail_text: str = "Tidak Memakai APD"

    def evaluate_status(self):
        """
        Menentukan status kepatuhan berdasarkan aturan (Compliance Rule):
        1. PATUH (Hijau)       : Menggunakan Helm DAN Rompi.
        2. PERINGATAN (Kuning) : Hanya menggunakan salah satu (Helm saja ATAU Rompi saja).
        3. PELANGGARAN (Merah) : Tidak menggunakan Helm maupun Rompi.
        """
        if self.has_hardhat and self.has_vest:
            self.status = "PATUH"
            self.status_id = "SAFE"
            self.color = (40, 200, 60)      # BGR: Hijau Emerald Segar
            self.detail_text = "Lengkap (Helm & Rompi)"
            # Jika patuh, bersihkan box negatif
            self.no_hardhat_box = None
            self.no_vest_box = None
        elif self.has_hardhat and not self.has_vest:
            self.status = "PERINGATAN"
            self.status_id = "WARNING"
            self.color = (0, 215, 255)      # BGR: Kuning Amber
            self.detail_text = "Kurang Rompi Safety"
            self.no_hardhat_box = None
            # Pastikan box tanpa rompi terdefinisi untuk divisualisasikan merah
            if self.no_vest_box is None:
                pw, ph = self.box.width, self.box.height
                vx1 = self.box.x1 + (0.08 * pw)
                vx2 = self.box.x2 - (0.08 * pw)
                vy1 = self.box.y1 + (0.24 * ph)
                vy2 = self.box.y1 + (0.68 * ph)
                self.no_vest_box = BoundingBox(vx1, vy1, vx2, vy2, 0.85, -1, "no-safety vest")
        elif not self.has_hardhat and self.has_vest:
            self.status = "PERINGATAN"
            self.status_id = "WARNING"
            self.color = (0, 215, 255)      # BGR: Kuning Amber
            self.detail_text = "Kurang Helm Safety"
            self.no_vest_box = None
            # Pastikan box tanpa helm terdefinisi untuk divisualisasikan merah
            if self.no_hardhat_box is None:
                pw, ph = self.box.width, self.box.height
                hx1 = self.box.x1 + (0.12 * pw)
                hx2 = self.box.x2 - (0.12 * pw)
                hy1 = self.box.y1
                hy2 = self.box.y1 + (0.22 * ph)
                self.no_hardhat_box = BoundingBox(hx1, hy1, hx2, hy2, 0.85, -1, "no-hardhat")
        else:
            self.status = "PELANGGARAN"
            self.status_id = "VIOLATION"
            self.color = (30, 30, 235)      # BGR: Merah Terang
            self.detail_text = "Tidak Memakai APD"
            pw, ph = self.box.width, self.box.height
            # Pastikan kedua box pelanggaran terdefinisi
            if self.no_hardhat_box is None:
                hx1 = self.box.x1 + (0.12 * pw)
                hx2 = self.box.x2 - (0.12 * pw)
                hy1 = self.box.y1
                hy2 = self.box.y1 + (0.22 * ph)
                self.no_hardhat_box = BoundingBox(hx1, hy1, hx2, hy2, 0.85, -1, "no-hardhat")
            if self.no_vest_box is None:
                vx1 = self.box.x1 + (0.08 * pw)
                vx2 = self.box.x2 - (0.08 * pw)
                vy1 = self.box.y1 + (0.24 * ph)
                vy2 = self.box.y1 + (0.68 * ph)
                self.no_vest_box = BoundingBox(vx1, vy1, vx2, vy2, 0.85, -1, "no-safety vest")


class ComplianceEngine:
    """
    Engine utama untuk analisis spasial dan penegakan aturan kepatuhan APD.
    Mendukung deteksi multi-orang dalam satu frame dan pemetaan APD secara optimal.
    """
    def __init__(self, iou_threshold: float = 0.20):
        self.iou_threshold = iou_threshold
        
        # Kategori nama kelas yang didukung (fleksibel terhadap variasi label dataset)
        self.PERSON_CLASSES = {"person", "worker"}
        self.HARDHAT_CLASSES = {"hardhat", "hard-hat", "helmet", "safety helmet"}
        self.NO_HARDHAT_CLASSES = {"no-hardhat", "no_hardhat", "no hardhat", "without-hardhat"}
        self.VEST_CLASSES = {"safety vest", "safety-vest", "vest"}
        self.NO_VEST_CLASSES = {"no-safety vest", "no-vest", "no_vest", "no safety vest"}
        
        # Statistik kumulatif sesi
        self.total_frames_processed = 0
        self.cumulative_violations = 0
        self.cumulative_safe = 0
        self.cumulative_warning = 0

    def parse_detections(self, yolo_boxes, names_dict: Dict[int, str]) -> Dict[str, List[BoundingBox]]:
        """
        Memisahkan hasil deteksi mentah YOLO ke dalam kategori objek:
        'persons', 'hardhats', 'vests', 'no_hardhats', 'no_vests', dan 'others'.
        """
        categorized = {
            "persons": [],
            "hardhats": [],
            "vests": [],
            "no_hardhats": [],
            "no_vests": [],
            "others": []
        }

        if yolo_boxes is None or len(yolo_boxes) == 0:
            return categorized

        for box in yolo_boxes:
            cls_id = int(box.cls[0].item()) if hasattr(box.cls[0], 'item') else int(box.cls[0])
            conf = float(box.conf[0].item()) if hasattr(box.conf[0], 'item') else float(box.conf[0])
            xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy[0], 'tolist') else list(box.xyxy[0])
            
            raw_name = names_dict.get(cls_id, f"class_{cls_id}").lower().strip()
            bbox = BoundingBox(xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, cls_id, raw_name)

            if raw_name in self.PERSON_CLASSES:
                categorized["persons"].append(bbox)
            elif raw_name in self.HARDHAT_CLASSES:
                categorized["hardhats"].append(bbox)
            elif raw_name in self.VEST_CLASSES:
                categorized["vests"].append(bbox)
            elif raw_name in self.NO_HARDHAT_CLASSES:
                categorized["no_hardhats"].append(bbox)
            elif raw_name in self.NO_VEST_CLASSES:
                categorized["no_vests"].append(bbox)
            else:
                categorized["others"].append(bbox)

        return categorized

    @staticmethod
    def get_head_zone(person_box: BoundingBox) -> BoundingBox:
        """Menghitung area spasial kepala (Head Zone) dari objek Person."""
        pw = person_box.width
        ph = person_box.height
        hx1 = person_box.x1 - (0.15 * pw)
        hx2 = person_box.x2 + (0.15 * pw)
        hy1 = person_box.y1 - (0.25 * ph)
        hy2 = person_box.y1 + (0.38 * ph)
        return BoundingBox(hx1, hy1, hx2, hy2, person_box.conf, -1, "head_zone")

    @staticmethod
    def get_torso_zone(person_box: BoundingBox) -> BoundingBox:
        """Menghitung area spasial dada/badan (Torso Zone) dari objek Person."""
        pw = person_box.width
        ph = person_box.height
        tx1 = person_box.x1 - (0.15 * pw)
        tx2 = person_box.x2 + (0.15 * pw)
        ty1 = person_box.y1 + (0.18 * ph)
        ty2 = person_box.y1 + (0.80 * ph)
        return BoundingBox(tx1, ty1, tx2, ty2, person_box.conf, -1, "torso_zone")

    @staticmethod
    def verify_hivis_vest_color(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Tuple[bool, float, Optional[BoundingBox]]:
        """
        Teknik Pengolahan Citra Digital (PCD) Klasik:
        Menganalisis rasio warna rompi keselamatan (Fluorescent Orange & Neon Lime/Yellow)
        pada ruang warna HSV di area torso pekerja.
        """
        if frame is None or frame.size == 0:
            return False, 0.0, None

        img_h, img_w = frame.shape[:2]
        pw = x2 - x1
        ph = y2 - y1

        # Potong area torso (dada hingga pinggang)
        tx1 = max(0, int(x1 + 0.12 * pw))
        tx2 = min(img_w, int(x2 - 0.12 * pw))
        ty1 = max(0, int(y1 + 0.20 * ph))
        ty2 = min(img_h, int(y1 + 0.62 * ph))

        if tx2 <= tx1 or ty2 <= ty1:
            return False, 0.0, None

        torso_roi = frame[ty1:ty2, tx1:tx2]
        hsv = cv2.cvtColor(torso_roi, cv2.COLOR_BGR2HSV)

        # Masker 1: Warna Oranye Safety (High-Vis Orange: Hue 5-24, S >= 110, V >= 90)
        mask_orange = cv2.inRange(hsv, np.array([5, 110, 90]), np.array([24, 255, 255]))
        # Masker 2: Warna Kuning Stabilo (High-Vis Neon Lime/Yellow: Hue 24-42, S >= 110, V >= 90)
        mask_yellow = cv2.inRange(hsv, np.array([24, 110, 90]), np.array([42, 255, 255]))
        # Masker 3: Warna Merah / Pink Stabilo (High-Vis Red/Pink: Hue 0-5 dan 165-179, S >= 110, V >= 90)
        mask_red1 = cv2.inRange(hsv, np.array([0, 110, 90]), np.array([5, 255, 255]))
        mask_red2 = cv2.inRange(hsv, np.array([165, 110, 90]), np.array([179, 255, 255]))

        combined_mask = mask_orange | mask_yellow | mask_red1 | mask_red2
        hivis_pixels = np.count_nonzero(combined_mask)
        total_pixels = torso_roi.shape[0] * torso_roi.shape[1]
        ratio = hivis_pixels / max(1, total_pixels)

        # Ambang batas deteksi rompi APD: minimal 25% dari area inti torso berwarna high-vis
        if ratio >= 0.25:
            vest_bbox = BoundingBox(tx1, ty1, tx2, ty2, conf=min(0.98, ratio * 2.5), class_id=3, class_name="safety vest")
            return True, ratio, vest_bbox

        return False, ratio, None

    def _cluster_unassigned_ppe_to_persons(self, 
                                           hardhats: List[BoundingBox], 
                                           vests: List[BoundingBox],
                                           no_hardhats: List[BoundingBox],
                                           no_vests: List[BoundingBox],
                                           frame: Optional[np.ndarray] = None) -> List[PersonCompliance]:
        """
        Metode cerdas untuk merekonstruksi posisi pekerja dari APD yang terdeteksi.
        """
        reconstructed: List[PersonCompliance] = []
        used_vests = set()
        used_no_vests = set()

        # -------------------------------------------------------------
        # 1. Rekonstruksi Pekerja yang Memakai Helm (Hardhat)
        # -------------------------------------------------------------
        for hh in hardhats:
            hcx, hcy = hh.center
            matched_vest_idx = None
            min_dist = float('inf')

            for v_idx, vest in enumerate(vests):
                if v_idx in used_vests:
                    continue
                vcx, vcy = vest.center
                if vcy > hcy and abs(vcx - hcx) < max(hh.width, vest.width) * 1.3:
                    dist = ((vcx - hcx)**2 + (vcy - hcy)**2)**0.5
                    if dist < min_dist:
                        min_dist = dist
                        matched_vest_idx = v_idx

            if matched_vest_idx is not None:
                used_vests.add(matched_vest_idx)
                vest = vests[matched_vest_idx]
                px1 = min(hh.x1, vest.x1) - (0.1 * vest.width)
                py1 = hh.y1
                px2 = max(hh.x2, vest.x2) + (0.1 * vest.width)
                py2 = vest.y2 + (vest.height * 1.1)
                p_box = BoundingBox(px1, py1, px2, py2, min(hh.conf, vest.conf), 9, "person")
                p_comp = PersonCompliance(p_box)
                p_comp.has_hardhat = True
                p_comp.hardhat_box = hh
                p_comp.has_vest = True
                p_comp.vest_box = vest
                reconstructed.append(p_comp)
            else:
                # Estimasi tubuh pekerja berhelm
                hw, hh_h = hh.width, hh.height
                px1 = hh.x1 - (0.6 * hw)
                py1 = hh.y1
                px2 = hh.x2 + (0.6 * hw)
                py2 = hh.y2 + (4.6 * hh_h)
                p_box = BoundingBox(px1, py1, px2, py2, hh.conf, 9, "person")
                p_comp = PersonCompliance(p_box)
                p_comp.has_hardhat = True
                p_comp.hardhat_box = hh

                # Cek verifikasi warna rompi pada frame (PCD HSV Check)
                if frame is not None:
                    has_v, r, v_box = self.verify_hivis_vest_color(frame, px1, py1, px2, py2)
                    if has_v and v_box is not None:
                        p_comp.has_vest = True
                        p_comp.vest_box = v_box

                reconstructed.append(p_comp)

        # -------------------------------------------------------------
        # 2. Rekonstruksi Pekerja Tanpa Helm (NO-Hardhat)
        # -------------------------------------------------------------
        for nh in no_hardhats:
            overlap_existing = False
            for r in reconstructed:
                if nh.intersection_over_self(r.box) > 0.35:
                    overlap_existing = True
                    break
            if overlap_existing:
                continue

            nh_cx, nh_cy = nh.center
            # Pasangkan dengan NO-Safety Vest di bawahnya jika ada
            matched_no_vest = None
            min_nv_dist = float('inf')
            for nv_idx, nv in enumerate(no_vests):
                if nv_idx in used_no_vests:
                    continue
                nv_cx, nv_cy = nv.center
                if nv_cy > nh_cy and abs(nv_cx - nh_cx) < max(nh.width, nv.width) * 1.3:
                    dist = ((nv_cx - nh_cx)**2 + (nv_cy - nh_cy)**2)**0.5
                    if dist < min_nv_dist:
                        min_nv_dist = dist
                        matched_no_vest = (nv_idx, nv)

            nw, nh_h = nh.width, nh.height
            if matched_no_vest is not None:
                used_no_vests.add(matched_no_vest[0])
                nv = matched_no_vest[1]
                px1 = min(nh.x1, nv.x1) - (0.05 * nv.width)
                py1 = nh.y1
                px2 = max(nh.x2, nv.x2) + (0.05 * nv.width)
                py2 = nv.y2 + (nv.height * 1.1)
                p_box = BoundingBox(px1, py1, px2, py2, min(nh.conf, nv.conf), 9, "person")
                p_comp = PersonCompliance(p_box)
                p_comp.no_hardhat_box = nh
                p_comp.no_vest_box = nv
                reconstructed.append(p_comp)
            else:
                px1 = nh.x1 - (0.6 * nw)
                py1 = nh.y1
                px2 = nh.x2 + (0.6 * nw)
                py2 = nh.y2 + (4.6 * nh_h)
                p_box = BoundingBox(px1, py1, px2, py2, nh.conf, 9, "person")
                p_comp = PersonCompliance(p_box)
                p_comp.no_hardhat_box = nh
                reconstructed.append(p_comp)

        return reconstructed

    def analyze_frame(self, yolo_boxes, names_dict: Dict[int, str], frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Fungsi utama analisis kepatuhan per frame:
        1. Parsing deteksi YOLOv8.
        2. Mencocokkan APD ke objek Person.
        3. Menghitung status kepatuhan (PATUH, PERINGATAN, PELANGGARAN).
        4. Menghitung persentase kepatuhan (Compliance Rate %).
        """
        self.total_frames_processed += 1
        categorized = self.parse_detections(yolo_boxes, names_dict)
        
        persons = categorized["persons"]
        hardhats = categorized["hardhats"]
        vests = categorized["vests"]
        no_hardhats = categorized["no_hardhats"]
        no_vests = categorized["no_vests"]

        evaluated_persons: List[PersonCompliance] = []

        if len(persons) > 0:
            evaluated_persons = [PersonCompliance(p) for p in persons]
            matched_hardhats = set()
            matched_vests = set()

            # 1. Matching Helm ke Person
            for p_eval in evaluated_persons:
                head_zone = self.get_head_zone(p_eval.box)
                best_hh = None
                best_score = -1.0

                for idx, hh in enumerate(hardhats):
                    if idx in matched_hardhats:
                        continue
                    cx, cy = hh.center
                    in_head_zone = (head_zone.x1 <= cx <= head_zone.x2) and (head_zone.y1 <= cy <= head_zone.y2)
                    ioa = hh.intersection_over_self(head_zone)

                    if in_head_zone or ioa >= self.iou_threshold:
                        score = ioa + (1.0 if in_head_zone else 0.0)
                        if score > best_score:
                            best_score = score
                            best_hh = (idx, hh)

                if best_hh is not None:
                    matched_hardhats.add(best_hh[0])
                    p_eval.has_hardhat = True
                    p_eval.hardhat_box = best_hh[1]
                else:
                    # Cari apakah ada no-hardhat di kepala
                    for nh in no_hardhats:
                        if nh.intersection_over_self(head_zone) > 0.2:
                            p_eval.no_hardhat_box = nh
                            break

            # 2. Matching Rompi ke Person
            for p_eval in evaluated_persons:
                torso_zone = self.get_torso_zone(p_eval.box)
                best_vest = None
                best_score = -1.0

                for idx, vest in enumerate(vests):
                    if idx in matched_vests:
                        continue
                    cx, cy = vest.center
                    in_torso_zone = (torso_zone.x1 <= cx <= torso_zone.x2) and (torso_zone.y1 <= cy <= torso_zone.y2)
                    ioa = vest.intersection_over_self(torso_zone)

                    if in_torso_zone or ioa >= self.iou_threshold:
                        score = ioa + (1.0 if in_torso_zone else 0.0)
                        if score > best_score:
                            best_score = score
                            best_vest = (idx, vest)

                if best_vest is not None:
                    matched_vests.add(best_vest[0])
                    p_eval.has_vest = True
                    p_eval.vest_box = best_vest[1]
                else:
                    # Verifikasi warna rompi melalui analisis citra PCD
                    if frame is not None:
                        has_v, r, v_box = self.verify_hivis_vest_color(frame, p_eval.box.x1, p_eval.box.y1, p_eval.box.x2, p_eval.box.y2)
                        if has_v and v_box is not None:
                            p_eval.has_vest = True
                            p_eval.vest_box = v_box

                    # Cari apakah ada no-vest di torso
                    if not p_eval.has_vest:
                        for nv in no_vests:
                            if nv.intersection_over_self(torso_zone) > 0.2:
                                p_eval.no_vest_box = nv
                                break

        else:
            # JIKA TIDAK ADA BBOX PERSON, LAKUKAN SPATIAL CLUSTERING APD
            evaluated_persons = self._cluster_unassigned_ppe_to_persons(
                hardhats, vests, no_hardhats, no_vests, frame=frame
            )

        # Evaluasi status setiap pekerja
        frame_safe = 0
        frame_warning = 0
        frame_violation = 0

        for p_eval in evaluated_persons:
            p_eval.evaluate_status()
            if p_eval.status_id == "SAFE":
                frame_safe += 1
            elif p_eval.status_id == "WARNING":
                frame_warning += 1
            else:
                frame_violation += 1

        total_persons = len(evaluated_persons)
        if total_persons > 0:
            compliance_rate = (frame_safe / total_persons) * 100.0
        else:
            compliance_rate = 100.0

        # Akumulasi sesi
        self.cumulative_safe += frame_safe
        self.cumulative_warning += frame_warning
        self.cumulative_violations += frame_violation

        return {
            "persons": evaluated_persons,
            "raw_counts": {
                "persons_raw": len(persons),
                "hardhats": len(hardhats),
                "vests": len(vests),
                "no_hardhats": len(no_hardhats),
                "no_vests": len(no_vests)
            },
            "counts": {
                "total_persons": total_persons,
                "safe": frame_safe,
                "warning": frame_warning,
                "violation": frame_violation,
                "compliance_rate": compliance_rate
            },
            "has_violation": frame_violation > 0,
            "has_warning": frame_warning > 0
        }

    def reset_statistics(self):
        """Mereset total statistik kumulatif ke 0."""
        self.total_frames_processed = 0
        self.cumulative_violations = 0
        self.cumulative_safe = 0
        self.cumulative_warning = 0
