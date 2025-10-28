"""
scripts/download_data.py
Download and extract the MELD dataset from HuggingFace.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --check-only   # just verify existing data
"""

import argparse
import hashlib
import os
import sys
import tarfile
from pathlib import Path

import requests
from tqdm import tqdm

# Allow running as `python scripts/download_data.py` from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

# ─── Expected CSV sizes (sanity check) ───────────────────────────────────────
MIN_SIZES = {
    "train_sent_emo.csv": 1_000_000,   # ~2 MB
    "dev_sent_emo.csv":   100_000,
    "test_sent_emo.csv":  100_000,
}

ARCHIVE_NAME = "MELD.Raw.tar.gz"


def download_file(url: str, dest: Path, fallback_url: str | None = None) -> bool:
    """Download a file with progress bar. Returns True on success."""
    try:
        print(f"\n⬇  Downloading from:\n   {url}")
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        dest.parent.mkdir(parents=True, exist_ok=True)

        with open(dest, "wb") as f, tqdm(
            desc=dest.name, total=total, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        return True

    except Exception as e:
        print(f"✗ Download failed: {e}")
        if fallback_url:
            print(f"↩  Trying fallback URL: {fallback_url}")
            return download_file(fallback_url, dest, fallback_url=None)
        return False


def extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract .tar.gz archive with progress."""
    print(f"\n📦 Extracting {archive_path.name} → {dest_dir}")
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            members = tar.getmembers()
            with tqdm(total=len(members), desc="Extracting", unit="files") as bar:
                for member in members:
                    tar.extract(member, path=dest_dir)
                    bar.update(1)
        return True
    except Exception as e:
        print(f"✗ Extraction failed: {e}")
        return False


def validate_dataset() -> bool:
    """Check that required CSV files exist and have reasonable sizes."""
    print("\n🔍 Validating dataset...")
    all_ok = True
    for fname, min_size in MIN_SIZES.items():
        fpath = cfg.RAW_DATA_DIR / fname
        if not fpath.exists():
            print(f"  ✗ Missing: {fpath}")
            all_ok = False
        elif fpath.stat().st_size < min_size:
            print(f"  ⚠  Too small (corrupt?): {fpath} ({fpath.stat().st_size} bytes)")
            all_ok = False
        else:
            print(f"  ✓ {fname} ({fpath.stat().st_size / 1e6:.1f} MB)")

    # Check at least some audio/video dirs exist
    for split_dir in [cfg.TRAIN_AUDIO_DIR, cfg.DEV_AUDIO_DIR]:
        if split_dir.exists():
            n = len(list(split_dir.iterdir()))
            print(f"  ✓ {split_dir.name}: {n} files")
        else:
            print(f"  ⚠  Media dir not found: {split_dir}")

    if all_ok:
        print("\n✅ Dataset validation passed!")
    else:
        print("\n⚠  Dataset validation FAILED — re-run without --check-only to download.")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Download MELD dataset")
    parser.add_argument("--check-only", action="store_true",
                        help="Only validate existing data, don't download")
    args = parser.parse_args()

    print("=" * 60)
    print("  MELD Dataset Downloader")
    print("=" * 60)

    if args.check_only:
        validate_dataset()
        return

    # ── Already downloaded? ────────────────────────────────────────────────
    if cfg.TRAIN_CSV.exists() and cfg.TEST_CSV.exists():
        print("\n✓ Dataset already present.")
        validate_dataset()
        return

    # ── Download ───────────────────────────────────────────────────────────
    archive_path = cfg.DATA_DIR / ARCHIVE_NAME
    if not archive_path.exists():
        ok = download_file(
            cfg.MELD_DOWNLOAD_URL, archive_path,
            fallback_url=cfg.MELD_FALLBACK_URL
        )
        if not ok:
            print("\n✗ Download failed. Please manually download MELD.Raw.tar.gz and "
                  f"place it in:\n  {cfg.DATA_DIR}")
            sys.exit(1)
    else:
        print(f"\n✓ Archive already cached: {archive_path}")

    # ── Extract ────────────────────────────────────────────────────────────
    ok = extract_archive(archive_path, cfg.DATA_DIR)
    if not ok:
        sys.exit(1)

    # ── Validate ───────────────────────────────────────────────────────────
    if not validate_dataset():
        print("\n✗ Validation failed after extraction. The archive may be corrupt.")
        sys.exit(1)

    print("\n🎉 MELD dataset ready! Run extract_features.py next.")


if __name__ == "__main__":
    main()
