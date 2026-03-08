from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

HF_HOME = Path("/tmp/hf_home")
HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HOME / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_HOME / "transformers"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.finetune_whisper_lora import run_whisper_lora_finetuning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper with LoRA on raw data."
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("data/raw/metadata.csv"),
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/raw/records"),
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="openai/whisper-large-v3-turbo",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="transcribe",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("results/finetuning/whisper_lora/splits"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/finetuning/whisper_lora"),
    )
    parser.add_argument(
        "--max-input-length",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--train-size",
        type=float,
        default=0.6,
    )
    parser.add_argument(
        "--valid-size",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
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

    summary = run_whisper_lora_finetuning(
        metadata_csv=args.metadata_csv,
        audio_dir=args.audio_dir,
        model_id=args.model_id,
        language=args.language,
        task=args.task,
        sample_rate=args.sample_rate,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        max_input_length=args.max_input_length,
        train_size=args.train_size,
        valid_size=args.valid_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print("Fine-tuning complete.")
    print(f"Output directory: {args.output_dir}")
    print(f"Train samples: {summary['train_samples']}")
    print(f"Validation samples: {summary['validation_samples']}")
    print(f"Adapters saved to: {summary['artifacts']['adapters_dir']}")
    print(f"Processor saved to: {summary['artifacts']['processor_dir']}")


if __name__ == "__main__":
    main()