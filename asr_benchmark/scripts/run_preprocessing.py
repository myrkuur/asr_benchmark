from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import PIPELINE_FUNCS, copy_metadata, process_dataset, save_json


AVAILABLE_METHODS = list(PIPELINE_FUNCS.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run preprocessing on dataset.")
    parser.add_argument(
        "--records-dir",
        type=Path,
        default=Path("data/raw/records"),
        help="Path to raw audio records directory.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("data/raw/metadata.csv"),
        help="Path to metadata file or directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Path to processed output root.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["all"] + AVAILABLE_METHODS,
        help="Preprocessing method to apply. Use 'all' to run every method.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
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

    methods_to_run = AVAILABLE_METHODS if args.method == "all" else [args.method]

    preprocessing_time: dict[str, float] = {}
    all_summaries = []

    for method in methods_to_run:
        logging.info("Running preprocessing method: %s", method)

        method_output_dir = args.output_dir / method

        summary, file_metadata = process_dataset(
            input_dir=args.records_dir,
            output_dir=method_output_dir,
            method=method,
            overwrite=args.overwrite,
        )

        metadata_dst = method_output_dir / args.metadata_path.name
        copy_metadata(
            metadata_src=args.metadata_path,
            metadata_dst=metadata_dst,
            overwrite=args.overwrite,
        )

        save_json(summary, method_output_dir / f"preprocessing_summary_{method}.json")
        save_json(file_metadata, method_output_dir / f"file_metadata_{method}.json")

        preprocessing_time[method] = summary["seconds"]
        all_summaries.append(summary)

        print(
            f"{method}: {summary['seconds']:.2f}s | "
            f"ok={summary['n_ok']}/{summary['n_files']} | "
            f"errors={summary['failed']}"
        )

    save_json(preprocessing_time, args.output_dir / "preprocessing_time.json")
    save_json(all_summaries, args.output_dir / "preprocessing_summary_all.json")


if __name__ == "__main__":
    main()