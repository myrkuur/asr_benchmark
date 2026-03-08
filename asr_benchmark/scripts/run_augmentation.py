from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.augmentation import run_augmentation_with_fixed_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create fixed train/val/test splits and augment only the train split."
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("data/raw/metadata.csv"),
    )
    parser.add_argument(
        "--raw-records-dir",
        type=Path,
        default=Path("data/raw/records"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/augmented"),
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--val-count",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--test-count",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--n-aug-per-file",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )
    parser.add_argument(
        "--noise-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--rir-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    summary = run_augmentation_with_fixed_splits(
        metadata_csv=args.metadata_csv,
        raw_records_dir=args.raw_records_dir,
        output_dir=args.output_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
        n_aug_per_file=args.n_aug_per_file,
        seed=args.seed,
        noise_dir=args.noise_dir,
        rir_dir=args.rir_dir,
    )

    print("Augmentation complete.")
    print(f"Output directory: {summary['output_dir']}")
    print(f"Train manifest: {summary['train_manifest_path']}")
    print(f"Validation manifest: {summary['val_manifest_path']}")
    print(f"Test manifest: {summary['test_manifest_path']}")


if __name__ == "__main__":
    main()