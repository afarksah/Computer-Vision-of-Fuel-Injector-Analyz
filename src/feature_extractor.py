"""
FeatureExtractor
================
Tahap 3 dari pipeline.

Ekstraksi fitur kuantitatif dari area spray:
  1. Cone Angle      — sudut semprotan (derajat)
  2. Symmetry Index  — keseimbangan kiri-kanan (0.0 - 1.0)
  3. Coverage Area   — luas area spray (pixel²)
  4. Spray Density   — kepadatan pixel spray
  5. Droplet Count   — estimasi jumlah droplet
  6. Leakage         — deteksi tetesan saat idle
"""

import cv2
import numpy as np
import math
from typing import Optional, Tuple
from src.detector import SprayRegion
from src.utils.logger import setup_logger

logger = setup_logger("feature_extractor")


class FeatureExtractor:

    def __init__(self, config: dict):
        self.target_angle    = config.get("target_cone_angle", 15.0)
        self.min_symmetry    = config.get("min_symmetry_index", 0.80)
        logger.info("FeatureExtractor siap | target angle: %.1f°", self.target_angle)

    def extract(self, processed: dict, spray_mask: np.ndarray,
                spray_region: Optional[SprayRegion]):
        """
        Ekstrak semua fitur dari frame + mask.

        Returns:
            SprayFeatures (diimpor dari pipeline)
        """
        # Import di sini untuk hindari circular import
        from src.pipeline import SprayFeatures

        if spray_region is None:
            # Cek apakah ada leakage (tetesan kecil saat nozzle harusnya off)
            leakage = self._detect_leakage(spray_mask)
            return SprayFeatures(
                spray_present=False,
                has_leakage=leakage,
            )

        frame     = processed["original"]
        enhanced  = processed["enhanced"]
        h, w      = spray_mask.shape

        # ── Hitung semua fitur ─────────────────────────────────────────────────
        cone_angle     = self._compute_cone_angle(spray_region, h)
        symmetry_idx   = self._compute_symmetry(spray_mask, spray_region, w)
        coverage_area  = float(spray_region.area)
        spray_density  = self._compute_density(spray_mask, spray_region)
        droplet_count  = self._estimate_droplets(enhanced, spray_mask)
        leakage        = self._detect_leakage(spray_mask)

        logger.debug(
            "  angle=%.1f° sym=%.2f area=%.0f density=%.2f drops=%d leak=%s",
            cone_angle, symmetry_idx, coverage_area, spray_density,
            droplet_count, leakage
        )

        return SprayFeatures(
            cone_angle     = cone_angle,
            symmetry_index = symmetry_idx,
            coverage_area  = coverage_area,
            spray_density  = spray_density,
            droplet_count  = droplet_count,
            has_leakage    = leakage,
            spray_present  = True,
        )

    # ── Cone Angle ─────────────────────────────────────────────────────────────

    def _compute_cone_angle(self, region: SprayRegion, frame_height: int) -> float:
        """
        Hitung sudut spray cone dari bounding box nozzle.

        Asumsi: nozzle di atas, spray turun ke bawah.
        Cone angle = arctan(half_width / height)
        """
        if region.h < 10:
            return 0.0

        half_width = region.w / 2.0
        height     = region.h

        angle_rad = math.atan2(half_width, height)
        angle_deg = math.degrees(angle_rad) * 2
        return round(angle_deg, 2)

    # ── Symmetry Index ─────────────────────────────────────────────────────────

    def _compute_symmetry(self, mask: np.ndarray, region: SprayRegion, frame_w: int) -> float:
        """
        Ukur simetri kiri-kanan spray terhadap sumbu vertikal tengah.

        Symmetry = 1 - (|area_kiri - area_kanan| / total_area)
        """
        if region.area < 1:
            return 0.0

        # Gunakan centroid sebagai sumbu simetri
        cx = region.centroid_x
        mask_roi = mask[region.y : region.y + region.h,
                        region.x : region.x + region.w]

        local_cx = cx - region.x
        left_area  = float(np.count_nonzero(mask_roi[:, :local_cx]))
        right_area = float(np.count_nonzero(mask_roi[:, local_cx:]))
        total = left_area + right_area

        if total == 0:
            return 0.0

        diff = abs(left_area - right_area) / total
        symmetry = round(max(0.0, 1.0 - diff), 4)
        return symmetry

    # ── Spray Density ──────────────────────────────────────────────────────────

    def _compute_density(self, mask: np.ndarray, region: SprayRegion) -> float:
        """
        Hitung kepadatan spray = pixel aktif / luas bounding box.

        Nilai rendah: spray jarang/tersumbat
        Nilai tinggi: spray padat/normal
        """
        bbox_area = region.w * region.h
        if bbox_area == 0:
            return 0.0

        active_pixels = np.count_nonzero(
            mask[region.y : region.y + region.h,
                 region.x : region.x + region.w]
        )
        density = active_pixels / bbox_area
        return round(float(density), 4)

    # ── Droplet Count ──────────────────────────────────────────────────────────

    def _estimate_droplets(self, enhanced: np.ndarray, mask: np.ndarray) -> int:
        """
        Estimasi jumlah droplet dengan blob detection (SimpleBlobDetector).

        Droplet = titik cerah kecil dalam area spray.
        """
        # Isolasi area spray saja
        masked = cv2.bitwise_and(enhanced, enhanced, mask=mask)

        # Setup blob detector
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea       = True
        params.minArea            = 5
        params.maxArea            = 500
        params.filterByCircularity= True
        params.minCircularity     = 0.3
        params.filterByConvexity  = False
        params.filterByInertia    = False

        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(masked)

        return len(keypoints)

    # ── Leakage Detection ──────────────────────────────────────────────────────

    def _detect_leakage(self, mask: np.ndarray) -> bool:
        """
        Deteksi tetesan (leakage) di luar area spray utama.

        Leakage = pixel aktif yang terisolasi di luar region spray utama.
        Threshold: jika ada pixel aktif > 2% total frame tapi kecil-kecil → leakage.
        """
        h, w = mask.shape
        total_active = np.count_nonzero(mask)
        ratio = total_active / (h * w)

        # Sangat sedikit pixel aktif = kemungkinan leakage / tetes kecil
        return bool(0.0 < ratio < 0.02)