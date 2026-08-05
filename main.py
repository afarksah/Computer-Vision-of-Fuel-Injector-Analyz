"""
Fuel Spray Analysis - Main Pipeline Entry Point
================================================
Computer Vision system untuk analisis kualitas spray nozzle injector diesel.

Cara pakai:
    python main.py --input video.mp4
    python main.py --input image.jpg
    python main.py --input ./folder_gambar/
    python main.py --demo   (pakai synthetic data untuk testing)
"""

import argparse
import sys
from pathlib import Path
from src.pipeline import SprayAnalysisPipeline
from src.utils.logger import setup_logger

logger = setup_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fuel Spray Nozzle Analysis - Computer Vision Pipeline"
    )
    parser.add_argument(
        "--input", type=str,
        help="Path ke file video (.mp4/.avi), gambar (.jpg/.png), atau folder"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Jalankan dengan data sintetis untuk demo/testing"
    )
    parser.add_argument(
        "--output", type=str, default="./output",
        help="Folder output hasil analisis (default: ./output)"
    )
    parser.add_argument(
        "--threshold-angle", type=float, default=15.0,
        help="Target spray cone angle dalam derajat (default: 15.0)"
    )
    parser.add_argument(
        "--threshold-symmetry", type=float, default=0.80,
        help="Minimum symmetry index 0.0-1.0 (default: 0.80)"
    )
    parser.add_argument(
        "--save-frames", action="store_true",
        help="Simpan frame hasil analisis sebagai gambar"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Generate laporan PDF setelah analisis"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.demo and not args.input:
        print("❌ Error: Gunakan --input <path> atau --demo untuk testing")
        print("   Contoh: python main.py --input spray_video.mp4")
        print("   Contoh: python main.py --demo")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("   FUEL SPRAY ANALYSIS PIPELINE")
    logger.info("   Computer Vision for Diesel Injector QC")
    logger.info("=" * 60)

    # Konfigurasi threshold
    config = {
        "target_cone_angle": args.threshold_angle,
        "min_symmetry_index": args.threshold_symmetry,
        "output_dir": args.output,
        "save_frames": args.save_frames,
        "generate_report": args.report,
    }

    # Inisialisasi pipeline
    pipeline = SprayAnalysisPipeline(config)

    # Jalankan analisis
    if args.demo:
        logger.info("🎯 Mode DEMO - menggunakan data sintetis")
        result = pipeline.run_demo()
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error(f"❌ File/folder tidak ditemukan: {args.input}")
            sys.exit(1)
        result = pipeline.run(input_path)

    # Tampilkan summary
    pipeline.print_summary(result)


if __name__ == "__main__":
    main()