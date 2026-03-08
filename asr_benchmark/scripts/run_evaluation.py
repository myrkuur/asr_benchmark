from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_pair, save_json, summarize_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ASR evaluation on prediction records.")
    parser.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="Path to JSON file containing evaluation samples.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/evaluation"),
        help="Directory to save evaluation outputs.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="evaluation",
        help="Prefix for saved output files.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def load_input_records(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must contain a list of records.")
    return data


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    records = load_input_records(args.input_json)
    logging.info("Loaded %d evaluation records", len(records))

    detailed_results = []

    for idx, record in enumerate(records):
        if "reference" not in record or "prediction" not in record:
            logging.warning("Skipping record %d because it lacks 'reference' or 'prediction'", idx)
            continue

        reserved_keys = {"reference", "prediction", "inference_time_sec", "audio_length_sec"}
        extra_metadata = {k: v for k, v in record.items() if k not in reserved_keys}

        result = evaluate_pair(
            reference=record["reference"],
            prediction=record["prediction"],
            inference_time_sec=record.get("inference_time_sec"),
            audio_length_sec=record.get("audio_length_sec"),
            extra_metadata=extra_metadata,
        )
        detailed_results.append(result)

    summary = summarize_results(detailed_results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = args.output_dir / f"{args.prefix}_detailed.json"
    summary_path = args.output_dir / f"{args.prefix}_summary.json"

    save_json(detailed_results, detailed_path)
    save_json(summary, summary_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved detailed results to: {detailed_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()