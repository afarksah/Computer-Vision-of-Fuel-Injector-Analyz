"""
SprayClassifier
===============
Tahap 4 dari pipeline.

Klasifikasi kondisi nozzle berdasarkan fitur:
  - NORMAL  : Nozzle baik, performa optimal
  - REPAIR  : Nozzle perlu servis/pembersihan
  - REPLACE : Nozzle harus diganti

Pendekatan:
  Rule-based scoring (MVP) → mudah di-tune tanpa training data.
  Setiap fitur diberi skor penalti, total skor menentukan label.
  
  Catatan: Setelah data tersedia, bisa diganti/ditambah ML model
  (RandomForest, SVM, atau fine-tuned CNN) tanpa mengubah interface.
"""

from dataclasses import dataclass
from typing import List, Tuple
from src.utils.logger import setup_logger

logger = setup_logger("classifier")


# ── Threshold Defaults ─────────────────────────────────────────────────────────
# Semua threshold ini bisa di-override dari config

DEFAULTS = {
    "target_cone_angle"    : 15.0,   # derajat
    "cone_angle_tolerance" : 5.0,    # ±derajat dari target → masih normal
    "min_symmetry_index"   : 0.80,   # di bawah ini → issue
    "min_spray_density"    : 0.20,   # terlalu rendah → tersumbat
    "max_spray_density"    : 0.85,   # terlalu tinggi → mungkin bocor
}

# Penalty score threshold:
#   0 - 30  → NORMAL
#  31 - 65  → REPAIR
#  66+      → REPLACE
NORMAL_MAX  = 30
REPAIR_MAX  = 65


class SprayClassifier:

    def __init__(self, config: dict):
        self.target_angle    = config.get("target_cone_angle",     DEFAULTS["target_cone_angle"])
        self.angle_tol       = config.get("cone_angle_tolerance",  DEFAULTS["cone_angle_tolerance"])
        self.min_symmetry    = config.get("min_symmetry_index",    DEFAULTS["min_symmetry_index"])
        self.min_density     = config.get("min_spray_density",     DEFAULTS["min_spray_density"])
        self.max_density     = config.get("max_spray_density",     DEFAULTS["max_spray_density"])
        logger.info("SprayClassifier siap | rule-based scoring")

    def classify(self, features) -> Tuple[str, float, List[str], List[str]]:
        """
        Klasifikasikan kondisi nozzle.

        Returns:
            (label, confidence, issues, recommendations)
        """
        from src.pipeline import SprayFeatures

        if not features.spray_present:
            if features.has_leakage:
                return (
                    "REPAIR",
                    0.70,
                    ["Terdeteksi tetesan saat nozzle idle (leakage)"],
                    [
                        "Bersihkan nozzle dengan ultrasonic cleaner",
                        "Cek kondisi seal dan O-ring",
                        "Lakukan pressure test ulang",
                    ],
                )
            return (
                "REPLACE",
                0.85,
                ["Tidak ada spray terdeteksi — nozzle mungkin tersumbat total"],
                [
                    "Rendam nozzle dalam cairan pembersih injector",
                    "Jika tidak ada perubahan setelah pembersihan → ganti baru",
                ],
            )

        # ── Scoring Rule-Based ─────────────────────────────────────────────────
        penalty = 0
        issues: List[str] = []
        recommendations: List[str] = []

        # 1. Cone Angle
        angle_diff = abs(features.cone_angle - self.target_angle)
        if angle_diff > self.angle_tol * 2:
            penalty += 40
            issues.append(
                f"Cone angle jauh dari target: {features.cone_angle:.1f}° "
                f"(target: {self.target_angle:.1f}° ±{self.angle_tol:.1f}°)"
            )
            recommendations.append("Ganti nozzle — deformasi spray angle tidak dapat diperbaiki")
        elif angle_diff > self.angle_tol:
            penalty += 20
            issues.append(
                f"Cone angle sedikit meleset: {features.cone_angle:.1f}° "
                f"(target: {self.target_angle:.1f}°)"
            )
            recommendations.append("Bersihkan nozzle — endapan mungkin memengaruhi sudut spray")

        # 2. Symmetry Index
        if features.symmetry_index < self.min_symmetry - 0.15:
            penalty += 35
            issues.append(f"Spray sangat asimetri: {features.symmetry_index:.2f} (min: {self.min_symmetry:.2f})")
            recommendations.append("Cek dan bersihkan lubang nozzle — kemungkinan tersumbat sebagian")
        elif features.symmetry_index < self.min_symmetry:
            penalty += 18
            issues.append(f"Simetri spray rendah: {features.symmetry_index:.2f} (min: {self.min_symmetry:.2f})")
            recommendations.append("Lakukan pembersihan nozzle dan uji ulang")

        # 3. Spray Density
        if features.spray_density < self.min_density:
            penalty += 30
            issues.append(f"Spray terlalu tipis (density: {features.spray_density:.2f}) — nozzle mungkin tersumbat")
            recommendations.append("Rendam dalam cairan pembersih injector, lalu uji tekanan")
        elif features.spray_density > self.max_density:
            penalty += 20
            issues.append(f"Spray terlalu padat (density: {features.spray_density:.2f}) — kemungkinan bocor/drip")
            recommendations.append("Cek tekanan sistem bahan bakar dan kondisi needle valve")

        # 4. Leakage
        if features.has_leakage:
            penalty += 25
            issues.append("Terdeteksi tetesan (leakage) di luar area spray utama")
            recommendations.append("Periksa seal nozzle dan lakukan leak-down test")

        # ── Penentuan Label ────────────────────────────────────────────────────
        if penalty <= NORMAL_MAX:
            label = "NORMAL"
            # Confidence tinggi kalau semua fitur bagus
            confidence = 0.95 - (penalty / NORMAL_MAX) * 0.15
        elif penalty <= REPAIR_MAX:
            label = "REPAIR"
            confidence = 0.85 - ((penalty - NORMAL_MAX) / (REPAIR_MAX - NORMAL_MAX)) * 0.20
        else:
            label = "REPLACE"
            confidence = min(0.95, 0.70 + (penalty - REPAIR_MAX) / 100)

        confidence = round(float(confidence), 4)

        logger.info(
            "  Klasifikasi: %s (%.1f%%) | penalty=%d | issues=%d",
            label, confidence * 100, penalty, len(issues)
        )

        return label, confidence, issues, recommendations