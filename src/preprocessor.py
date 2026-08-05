"""
Preprocessor
============
Tahap 1 dari pipeline.

Tugas:
  - Convert color space
  - Noise reduction
  - Contrast enhancement (CLAHE)
  - Background subtraction
  - Normalisasi ukuran frame
"""

import cv2
import numpy as np
from src.utils.logger import setup_logger

logger = setup_logger("preprocessor")

# Ukuran standar semua frame (konsistensi model)
TARGET_WIDTH  = 640
TARGET_HEIGHT = 480


class Preprocessor:

    def __init__(self):
        # CLAHE untuk enhance kontras lokal
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        # Background subtractor (MOG2 — stabil untuk video spray)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50,
            varThreshold=25,
            detectShadows=False,
        )
        logger.info("Preprocessor siap (target: %dx%d)", TARGET_WIDTH, TARGET_HEIGHT)

    def process(self, frame: np.ndarray) -> dict:
        """
        Proses satu frame. Return dict berisi berbagai representasi gambar.

        Returns:
            {
                "original"   : BGR frame asli (sudah di-resize),
                "gray"       : grayscale,
                "enhanced"   : CLAHE-enhanced grayscale,
                "blur"       : Gaussian blur untuk deteksi kontur,
                "bg_mask"    : Mask foreground dari background subtractor,
                "binary"     : Otsu threshold binary,
            }
        """
        # 1. Resize ke ukuran standar
        frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))

        # 2. Convert ke grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 3. Noise reduction - bilateral filter (jaga tepi, buang noise)
        denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

        # 4. CLAHE - enhance kontras lokal
        enhanced = self.clahe.apply(denoised)

        # 5. Gaussian blur untuk kontur detection
        blurred = cv2.GaussianBlur(enhanced, (7, 7), 0)

        # 6. Background subtraction (efektif untuk video)
        bg_mask = self.bg_subtractor.apply(frame)
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # 7. Otsu thresholding (auto-threshold berdasarkan histogram)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return {
            "original" : frame,
            "gray"     : gray,
            "enhanced" : enhanced,
            "blur"     : blurred,
            "bg_mask"  : bg_mask,
            "binary"   : binary,
        }