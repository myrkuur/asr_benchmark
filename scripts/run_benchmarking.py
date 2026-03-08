from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import (
    DEFAULT_MODEL_NAMES,
    DEFAULT_PREPROCESSING_METHODS,
    run_full_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ASR benchmarking pipeline.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/benchmarking"),
    )
    parser.add_argument(
        "--whisper-lora-adapters-dir",
        type=Path,
        default=Path("results/finetuning/whisper_lora/lora_adapters"),
    )
    parser.add_argument(
        "--whisper-lora-processor-dir",
        type=Path,
        default=Path("results/finetuning/whisper_lora"),
    )
    parser.add_argument(
        "--parakeet-finetuned-checkpoint",
        type=Path,
        default=Path("results/finetuning/parakeet_augmented/artifacts/finetuned_model.nemo"),
    )
    parser.add_argument(
        "--disable-whisper-lora",
        action="store_true",
    )
    parser.add_argument(
        "--disable-parakeet-finetuned",
        action="store_true",
    )
    parser.add_argument(
        "--rover-backbone",
        type=str,
        default="whisper_large_v3_turbo",
    )
    parser.add_argument(
        "--whisper-batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--qwen-batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--nemo-batch-size",
        type=int,
        default=16,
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

    model_names = DEFAULT_MODEL_NAMES.copy()
    if args.disable_whisper_lora and "whisper_lora_finetuned" in model_names:
        model_names.remove("whisper_lora_finetuned")
    if args.disable_parakeet_finetuned and "parakeet_finetuned" in model_names:
        model_names.remove("parakeet_finetuned")

    result = run_full_benchmark(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        preprocessing_methods=DEFAULT_PREPROCESSING_METHODS,
        model_names=model_names,
        whisper_lora_adapters_dir=None if args.disable_whisper_lora else args.whisper_lora_adapters_dir,
        whisper_lora_processor_dir=None if args.disable_whisper_lora else args.whisper_lora_processor_dir,
        parakeet_finetuned_checkpoint=None if args.disable_parakeet_finetuned else args.parakeet_finetuned_checkpoint,
        rover_backbone=args.rover_backbone,
        whisper_batch_size=args.whisper_batch_size,
        qwen_batch_size=args.qwen_batch_size,
        nemo_batch_size=args.nemo_batch_size,
    )

    print("Benchmarking complete.")
    print(f"Summary CSV: {result['summary_csv']}")
    print(f"Results JSON: {result['results_json']}")


if __name__ == "__main__":
    main()