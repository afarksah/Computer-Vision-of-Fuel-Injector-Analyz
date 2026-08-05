"""
SprayDetector
=============
Tahap 2 dari pipeline.

Tugas:
  - Deteksi keberadaan spray di frame
  - Isolasi region spray dari background
  - Hasilkan binary mask area spray

Strategi:
  1. Kombinasikan binary + background mask
  2. Morphological ops untuk clean up noise
  3. Cari contour terbesar (= area spray)
  4. Bounding box + convex hull
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from src.utils.logger import setup_logger

logger = setup_logger("detector")

# Minimum area (pixel²) agar dianggap spray, bukan noise
MIN_SPRAY_AREA = 500


@dataclass
class SprayRegion:
    """Informasi geometri region spray yang terdeteksi."""
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    contour: Optional[np.ndarray] = None
    hull: Optional[np.ndarray] = None
    area: float = 0.0
    centroid_x: int = 0
    centroid_y: int = 0


class SprayDetector:

    def __init__(self):
        # Kernel morphology
        self.kernel_open  = np.ones((5, 5), np.uint8)
        self.kernel_close = np.ones((9, 9), np.uint8)
        logger.info("SprayDetector siap")

    def detect(self, processed: dict) -> Tuple[np.ndarray, Optional[SprayRegion]]:
        """
        Deteksi area spray dari frame yang sudah dipreprocess.

        Args:
            processed: Output dari Preprocessor.process()

        Returns:
            spray_mask    : Binary mask area spray (uint8, 0/255)
            spray_region  : SprayRegion atau None jika tidak terdeteksi
        """
        binary  = processed["binary"]
        bg_mask = processed["bg_mask"]
        h, w    = binary.shape

        # 1. Gabungkan binary threshold + background mask
        combined = cv2.bitwise_or(binary, bg_mask)

        # 2. Morphological opening (buang noise kecil)
        opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self.kernel_open)

        # 3. Morphological closing (tutup gap dalam spray)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel_close)

        # 4. Dilasi ringan untuk memperluas area spray
        spray_mask = cv2.dilate(closed, self.kernel_open, iterations=2)

        # 5. Find contours
        contours, _ = cv2.findContours(
            spray_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            logger.debug("  Tidak ada kontour terdeteksi")
            return spray_mask, None

        # 6. Ambil contour terbesar
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < MIN_SPRAY_AREA:
            logger.debug("  Area terlalu kecil (%.0f px²) — bukan spray", area)
            return spray_mask, None

        # 7. Bounding box & centroid
        x, y, bw, bh = cv2.boundingRect(largest)
        M = cv2.moments(largest)
        cx = int(M["m10"] / M["m00"]) if M["m00"] > 0 else x + bw // 2
        cy = int(M["m01"] / M["m00"]) if M["m00"] > 0 else y + bh // 2

        # 8. Convex hull untuk analisis simetri
        hull = cv2.convexHull(largest)

        region = SprayRegion(
            x=x, y=y, w=bw, h=bh,
            contour=largest,
            hull=hull,
            area=area,
            centroid_x=cx,
            centroid_y=cy,
        )

        # Buat mask bersih hanya untuk region spray
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

        logger.debug("  Spray terdeteksi | area: %.0f px² | centroid: (%d,%d)", area, cx, cy)
        return clean_mask, region