from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.finetune_parakeet import run_parakeet_finetuning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Parakeet with NeMo using fixed non-leaking splits."
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=Path("data/augmented/splits/train_augmented_manifest.json"),
        help="Augmented training manifest produced by augmentation step.",
    )
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=Path("data/augmented/splits/val_manifest.json"),
        help="Validation manifest produced by augmentation step.",
    )
    parser.add_argument(
        "--nemo-script-path",
        type=Path,
        default=Path("src/speech_to_text_finetune.py")
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("config/")
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="speech_to_text_finetune.yaml",
    )
    parser.add_argument(
        "--init-from-pretrained-model",
        type=str,
        default="nvidia/parakeet-tdt-0.6b-v3",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/finetuning/parakeet_augmented"),
    )
    parser.add_argument("--source-lang", type=str, default="en")
    parser.add_argument("--target-lang", type=str, default="en")
    parser.add_argument("--pnc", type=str, default="False")
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--validation-batch-size", type=int, default=1)
    parser.add_argument("--accumulate-grad-batches", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--check-val-every-n-epoch", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=7)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--train-num-workers", type=int, default=0)
    parser.add_argument("--validation-num-workers", type=int, default=0)
    parser.add_argument("--train-pin-memory", type=str, default="false")
    parser.add_argument("--validation-pin-memory", type=str, default="false")
    parser.add_argument("--update-tokenizer", type=str, default="false")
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

    summary = run_parakeet_finetuning(
        train_manifest_path=args.train_manifest,
        validation_manifest_path=args.validation_manifest,
        nemo_script_path=args.nemo_script_path,
        config_path=args.config_path,
        config_name=args.config_name,
        init_from_pretrained_model=args.init_from_pretrained_model,
        output_dir=args.output_dir,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        pnc=args.pnc,
        train_batch_size=args.train_batch_size,
        validation_batch_size=args.validation_batch_size,
        accumulate_grad_batches=args.accumulate_grad_batches,
        warmup_ratio=args.warmup_ratio,
        precision=args.precision,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        max_epochs=args.max_epochs,
        devices=args.devices,
        accelerator=args.accelerator,
        train_num_workers=args.train_num_workers,
        validation_num_workers=args.validation_num_workers,
        train_pin_memory=args.train_pin_memory,
        validation_pin_memory=args.validation_pin_memory,
        update_tokenizer=args.update_tokenizer,
    )

    print("Parakeet fine-tuning complete.")
    print(f"Output directory: {args.output_dir}")
    print(f"Copied checkpoint: {summary['copied_checkpoint_path']}")


if __name__ == "__main__":
    main()