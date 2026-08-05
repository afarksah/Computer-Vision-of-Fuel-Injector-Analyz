"""
Visualizer
==========
Utility untuk menggambar anotasi visual di atas frame hasil analisis.

Output: gambar PNG dengan overlay:
  - Bounding box spray region
  - Cone angle lines
  - Symmetry axis
  - Status label + confidence
  - Feature values
"""

import cv2
import numpy as np
from pathlib import Path
from src.utils.logger import setup_logger

logger = setup_logger("visualizer")

# Warna BGR
COLOR_NORMAL  = (39, 174,  96)   # hijau
COLOR_REPAIR  = (39, 156, 243)   # biru/oranye (BGR of F39C12)
COLOR_REPLACE = (60,  60, 231)   # merah (BGR of E74C3C)
COLOR_WHITE   = (255, 255, 255)
COLOR_YELLOW  = (0, 220, 220)
COLOR_CYAN    = (255, 200, 0)


class Visualizer:

    def __init__(self, output_dir: Path):
        self.frame_dir = output_dir / "frames"
        self.frame_dir.mkdir(parents=True, exist_ok=True)

    def save_annotated_frame(self, frame: np.ndarray, mask: np.ndarray,
                              result, frame_idx: int):
        """Buat dan simpan frame dengan anotasi analisis."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        label = result.label
        color = {
            "NORMAL" : COLOR_NORMAL,
            "REPAIR" : COLOR_REPAIR,
            "REPLACE": COLOR_REPLACE,
        }.get(label, COLOR_WHITE)

        features = result.features

        # ── Overlay mask spray (semi-transparan) ──────────────────────────────
        if mask is not None and np.any(mask):
            colored_mask = np.zeros_like(annotated)
            colored_mask[mask > 0] = color
            annotated = cv2.addWeighted(annotated, 0.8, colored_mask, 0.3, 0)

        # ── Panel info (background gelap kiri atas) ───────────────────────────
        panel_h, panel_w = 160, 280
        overlay = annotated.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (20, 20, 20), -1)
        annotated = cv2.addWeighted(annotated, 0.4, overlay, 0.6, 0)

        # ── Teks status ───────────────────────────────────────────────────────
        icon = {"NORMAL": "[OK]", "REPAIR": "[!]", "REPLACE": "[X]"}.get(label, "[?]")
        cv2.putText(annotated, f"{icon} {label}  {result.confidence:.0%}",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ── Teks fitur ────────────────────────────────────────────────────────
        if features and features.spray_present:
            texts = [
                f"Cone : {features.cone_angle:.1f} deg",
                f"Sym  : {features.symmetry_index:.2f}",
                f"Dens : {features.spray_density:.2f}",
                f"Drops: {features.droplet_count}",
            ]
            for i, txt in enumerate(texts):
                cv2.putText(annotated, txt, (16, 62 + i * 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

        # ── Frame number ──────────────────────────────────────────────────────
        cv2.putText(annotated, f"Frame #{frame_idx + 1}",
                    (w - 120, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1)

        # ── Simpan ────────────────────────────────────────────────────────────
        out_path = self.frame_dir / f"frame_{frame_idx:04d}_{label}.jpg"
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        logger.debug("  Frame tersimpan: %s", out_path.name)
        return out_path
    
