"""
scripts/run_pipeline.py
Master pipeline script — runs the full MELD pipeline end to end.
Designed to be run with the deepfake-detector venv which has CUDA torch.

Usage (from meld-emotion/ directory, inside deepfake-detector):
    "c:\Users\sammy\Desktop\data projects\deepfake-detector\.venv\Scripts\python.exe" meld-emotion/scripts/run_pipeline.py

OR from within meld-emotion/:
    "c:\Users\sammy\Desktop\data projects\deepfake-detector\.venv\Scripts\python.exe" scripts/run_pipeline.py

Steps:
    1. Validate / download dataset
    2. Extract text + audio + video features
    3. Train (3-phase)
    4. Evaluate on test set → print accuracy
"""

import argparse
import subprocess
import sys
from pathlib import Path

PYTHON = sys.executable
PROJECT = Path(__file__).parent.parent

def run(cmd: list, desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run([PYTHON] + cmd, cwd=PROJECT)
    if result.returncode != 0:
        print(f"✗ Step failed: {desc}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    print("\n" + "🚀" * 30)
    print("  MELD MULTIMODAL EMOTION RECOGNITION — FULL PIPELINE")
    print("🚀" * 30)

    if not args.skip_download:
        run(["scripts/download_data.py"], "STEP 1: Download MELD Dataset")
    else:
        print("\n⏭  Skipping download (--skip-download)")

    if not args.skip_extract:
        extra = ["--dry-run"] if args.smoke_test else []
        run(["scripts/extract_features.py"] + extra,
            "STEP 2: Extract Text + Audio + Video Features")
    else:
        print("\n⏭  Skipping feature extraction (--skip-extract)")

    if not args.skip_train:
        extra = ["--smoke-test"] if args.smoke_test else []
        run(["scripts/train.py"] + extra, "STEP 3: Train Multimodal Fusion Model")
    else:
        print("\n⏭  Skipping training (--skip-train)")

    run(["scripts/evaluate.py"], "STEP 4: Evaluate on Test Set")

    print("\n" + "✅" * 30)
    print("  PIPELINE COMPLETE! Check outputs/ for results.")
    print("✅" * 30)


if __name__ == "__main__":
    main()
