"""
Pipeline Orchestrator
=====================
Mengkoordinasikan seluruh proses:
  1. Input handling (video / gambar / folder)
  2. Preprocessing
  3. Spray detection
  4. Feature extraction
  5. Classification
  6. Report generation
"""

import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from src.preprocessor import Preprocessor
from src.detector import SprayDetector
from src.feature_extractor import FeatureExtractor
from src.classifier import SprayClassifier
from src.reporter import ReportGenerator
from src.utils.logger import setup_logger
from src.utils.visualizer import Visualizer

logger = setup_logger("pipeline")


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class SprayFeatures:
    """Hasil ekstraksi fitur dari satu frame spray."""
    cone_angle: float = 0.0          # Sudut semprotan (derajat)
    symmetry_index: float = 0.0      # 0.0 (asimetri) - 1.0 (sempurna simetris)
    coverage_area: float = 0.0       # Luas area spray (pixel²)
    spray_density: float = 0.0       # Kepadatan spray (0.0 - 1.0)
    droplet_count: int = 0           # Estimasi jumlah droplet
    has_leakage: bool = False        # Deteksi tetesan saat idle
    spray_present: bool = False      # Apakah spray terdeteksi


@dataclass
class AnalysisResult:
    """Hasil analisis lengkap satu sample."""
    label: str = "UNKNOWN"           # NORMAL / REPAIR / REPLACE
    confidence: float = 0.0         # Tingkat kepercayaan klasifikasi
    features: Optional[SprayFeatures] = None
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0
    frame_count: int = 0


@dataclass
class PipelineResult:
    """Hasil akhir seluruh pipeline."""
    results: List[AnalysisResult] = field(default_factory=list)
    final_label: str = "UNKNOWN"
    final_confidence: float = 0.0
    avg_features: Optional[SprayFeatures] = None
    total_time_s: float = 0.0
    input_path: str = ""


# ── Pipeline ───────────────────────────────────────────────────────────────────

class SprayAnalysisPipeline:

    def __init__(self, config: dict):
        self.config = config
        self.output_dir = Path(config.get("output_dir", "./output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Inisialisasi komponen
        self.preprocessor    = Preprocessor()
        self.detector        = SprayDetector()
        self.feature_extractor = FeatureExtractor(config)
        self.classifier      = SprayClassifier(config)
        self.reporter        = ReportGenerator(self.output_dir, config)
        self.visualizer      = Visualizer(self.output_dir)

        logger.info("✅ Pipeline siap | output: %s", self.output_dir)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, input_path: Path) -> PipelineResult:
        """Jalankan pipeline pada file/folder input."""
        t0 = time.time()
        logger.info("📂 Input: %s", input_path)

        frames = self._load_input(input_path)
        if not frames:
            logger.error("❌ Tidak ada frame yang bisa diproses")
            return PipelineResult(input_path=str(input_path))

        logger.info("🖼️  Total frame dimuat: %d", len(frames))
        pipeline_result = self._process_frames(frames, str(input_path))
        pipeline_result.total_time_s = time.time() - t0

        if self.config.get("generate_report"):
            self.reporter.generate(pipeline_result)

        return pipeline_result

    def run_demo(self) -> PipelineResult:
        """Jalankan pipeline dengan data sintetis (untuk demo/testing)."""
        logger.info("🔬 Membuat frame sintetis untuk demo...")
        demo_frames = self._generate_synthetic_frames()
        result = self._process_frames(demo_frames, "DEMO_SYNTHETIC")
        return result

    def print_summary(self, result: PipelineResult):
        """Cetak ringkasan hasil ke console."""
        label_emoji = {"NORMAL": "✅", "REPAIR": "⚠️", "REPLACE": "❌"}.get(result.final_label, "❓")
        border = "=" * 60

        print(f"\n{border}")
        print("  HASIL ANALISIS SPRAY NOZZLE")
        print(border)
        print(f"  Status    : {label_emoji}  {result.final_label}")
        print(f"  Confidence: {result.final_confidence:.1%}")
        print(f"  Frames    : {len(result.results)}")
        print(f"  Waktu     : {result.total_time_s:.2f} detik")

        if result.avg_features:
            f = result.avg_features
            print(f"\n  ── Rata-rata Fitur ──")
            print(f"  Cone Angle   : {f.cone_angle:.1f}°  (target ~15°)")
            print(f"  Symmetry     : {f.symmetry_index:.2f}  (min 0.80)")
            print(f"  Coverage     : {f.coverage_area:.0f} px²")
            print(f"  Spray Density: {f.spray_density:.2f}")

        # Tampilkan issues & rekomendasi dari frame terakhir yang valid
        for r in reversed(result.results):
            if r.issues:
                print(f"\n  ── Masalah Terdeteksi ──")
                for issue in r.issues:
                    print(f"  • {issue}")
                print(f"\n  ── Rekomendasi ──")
                for rec in r.recommendations:
                    print(f"  → {rec}")
                break

        print(border + "\n")

    # ── Internal ───────────────────────────────────────────────────────────────

    def _load_input(self, input_path: Path) -> List[np.ndarray]:
        """Muat frame dari file video, gambar tunggal, atau folder gambar."""
        import cv2

        frames = []
        suffixes_img = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        suffixes_vid = {".mp4", ".avi", ".mov", ".mkv"}

        if input_path.is_dir():
            img_files = sorted([
                f for f in input_path.iterdir()
                if f.suffix.lower() in suffixes_img
            ])
            logger.info("📁 Folder: %d gambar ditemukan", len(img_files))
            for f in img_files:
                img = cv2.imread(str(f))
                if img is not None:
                    frames.append(img)

        elif input_path.suffix.lower() in suffixes_vid:
            cap = cv2.VideoCapture(str(input_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            sample_interval = max(1, int(fps / 5))  # ambil 5 frame/detik
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % sample_interval == 0:
                    frames.append(frame)
                idx += 1
            cap.release()
            logger.info("🎬 Video: %d frame diambil (interval: %d)", len(frames), sample_interval)

        elif input_path.suffix.lower() in suffixes_img:
            img = cv2.imread(str(input_path))
            if img is not None:
                frames.append(img)

        return frames

    def _process_frames(self, frames: List[np.ndarray], source: str) -> PipelineResult:
        """Proses setiap frame melalui seluruh tahap pipeline."""
        results = []

        for i, frame in enumerate(frames):
            t_frame = time.time()
            logger.debug("  Frame %d/%d ...", i + 1, len(frames))

            # 1. Preprocessing
            processed = self.preprocessor.process(frame)

            # 2. Detection
            spray_mask, spray_region = self.detector.detect(processed)

            # 3. Feature Extraction
            features = self.feature_extractor.extract(processed, spray_mask, spray_region)

            # 4. Classification
            label, confidence, issues, recommendations = self.classifier.classify(features)

            elapsed_ms = (time.time() - t_frame) * 1000
            result = AnalysisResult(
                label=label,
                confidence=confidence,
                features=features,
                issues=issues,
                recommendations=recommendations,
                processing_time_ms=elapsed_ms,
                frame_count=i + 1,
            )
            results.append(result)

            # Simpan frame visual jika diminta
            if self.config.get("save_frames"):
                self.visualizer.save_annotated_frame(processed["original"], spray_mask, result, i)

        # Agregasi hasil semua frame
        final_label, final_confidence, avg_features = self._aggregate_results(results)

        return PipelineResult(
            results=results,
            final_label=final_label,
            final_confidence=final_confidence,
            avg_features=avg_features,
            input_path=source,
        )

    def _aggregate_results(self, results: List[AnalysisResult]):
        """Tentukan keputusan akhir dari semua frame."""
        if not results:
            return "UNKNOWN", 0.0, None

        # Voting mayoritas + rata-rata confidence
        from collections import Counter
        label_votes = Counter(r.label for r in results)
        final_label = label_votes.most_common(1)[0][0]
        final_confidence = np.mean([r.confidence for r in results if r.label == final_label])

        # Rata-rata fitur
        valid = [r.features for r in results if r.features and r.features.spray_present]
        if valid:
            avg_features = SprayFeatures(
                cone_angle    = float(np.mean([f.cone_angle for f in valid])),
                symmetry_index= float(np.mean([f.symmetry_index for f in valid])),
                coverage_area = float(np.mean([f.coverage_area for f in valid])),
                spray_density = float(np.mean([f.spray_density for f in valid])),
                droplet_count = int(np.mean([f.droplet_count for f in valid])),
                spray_present = True,
            )
        else:
            avg_features = SprayFeatures()

        return final_label, float(final_confidence), avg_features

    def _generate_synthetic_frames(self) -> List[np.ndarray]:
        """Buat frame sintetis untuk demo tanpa kamera fisik."""
        import cv2

        frames = []
        h, w = 480, 640

        for i in range(10):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:] = (20, 20, 20)  # background gelap

            # Simulasi spray cone dengan noise
            noise_level = 0.3 + (i * 0.05)
            cx, cy = w // 2, h // 2 - 50
            for angle in np.linspace(-15, 15, 200):
                rad = np.radians(angle + np.random.normal(0, noise_level * 3))
                length = int(150 + np.random.normal(0, noise_level * 20))
                ex = int(cx + length * np.sin(rad))
                ey = int(cy + length * np.cos(rad))
                brightness = int(180 + np.random.normal(0, 30))
                brightness = int(np.clip(brightness, 0, 255))
                cv2.line(frame, (cx, cy), (ex, ey),
                         (brightness, brightness, brightness), 1)

            # Tambah gaussian blur untuk efek droplet
            frame = cv2.GaussianBlur(frame, (5, 5), 0)
            frames.append(frame)
            logger.debug("  Synthetic frame %d/10 dibuat", i + 1)

        return frames
    