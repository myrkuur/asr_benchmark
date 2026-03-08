from __future__ import annotations

import json
import logging
import time
import wave
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import evaluate_predictions
from src.models import (
    batch_transcribe_single_model,
    clear_model_memory,
    load_model_by_name,
)

logger = logging.getLogger(__name__)


DEFAULT_PREPROCESSING_METHODS = [
    "normalization",
    "highpass",
    "spectral_gating_denoise",
    "rnnoise_denoise",
    "deepfilternet_denoise",
    "wpe_dereverb",
    "meta_denoiser",
    "meta_denoiser_oa_blend",
]


DEFAULT_MODEL_NAMES = [
    "whisper_large_v3_turbo",
    "qwen",
    "canary",
    "parakeet",
    "whisper_lora_finetuned",
    "parakeet_finetuned",
]


def save_json(data: Any, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def total_wav_duration(paths: list[str]) -> float:
    total_seconds = 0.0
    for path in paths:
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            total_seconds += frames / float(rate)
    return float(total_seconds)


def load_raw_metadata(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    metadata_csv = raw_dir / "metadata.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    required_cols = {"file_name", "transcript"}
    if not required_cols.issubset(df.columns):
        raise ValueError("metadata.csv must contain columns: file_name, transcript")

    return df


def get_audio_paths_for_setting(
    df: pd.DataFrame,
    setting_name: str,
    raw_dir: str | Path,
    processed_dir: str | Path,
) -> list[str]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    file_names = df["file_name"].astype(str).tolist()

    if setting_name == "no_prep":
        return [str((raw_dir / "records" / f).resolve()) for f in file_names]

    return [str((processed_dir / setting_name / f).resolve()) for f in file_names]


def load_preprocessing_time(processed_dir: str | Path) -> dict[str, float]:
    processed_dir = Path(processed_dir)
    timing_path = processed_dir / "preprocessing_time.json"
    if not timing_path.exists():
        return {}
    return json.loads(timing_path.read_text(encoding="utf-8"))


def rover_from_predictions(
    predictions: dict[str, str],
    backbone: str,
    ignore_keys: tuple[str, ...] = ("rover",),
) -> str:
    import math
    import re
    from collections import Counter
    from typing import Optional

    eps = "<eps>"
    ws = re.compile(r"\s+")

    def normalize_for_rover(text: str) -> str:
        if text is None:
            return ""
        t = text.strip().lower()
        t = re.sub(r"[^\w\s']+", " ", t)
        t = ws.sub(" ", t).strip()
        return t

    def tokenize(text: str) -> list[str]:
        t = normalize_for_rover(text)
        return t.split() if t else []

    def align_tokens(ref: list[str], hyp: list[str]) -> list[tuple[Optional[str], Optional[str]]]:
        n, m = len(ref), len(hyp)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        bt = [[None] * (m + 1) for _ in range(n + 1)]

        for i in range(1, n + 1):
            dp[i][0] = i
            bt[i][0] = "D"
        for j in range(1, m + 1):
            dp[0][j] = j
            bt[0][j] = "I"

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                same = ref[i - 1] == hyp[j - 1]
                cost_sub = dp[i - 1][j - 1] + (0 if same else 1)
                cost_ins = dp[i][j - 1] + 1
                cost_del = dp[i - 1][j] + 1

                best = cost_sub
                op = "M" if same else "S"
                if cost_ins < best:
                    best = cost_ins
                    op = "I"
                if cost_del < best:
                    best = cost_del
                    op = "D"

                dp[i][j] = best
                bt[i][j] = op

        i, j = n, m
        aligned = []
        while i > 0 or j > 0:
            op = bt[i][j]
            if op in ("M", "S"):
                aligned.append((ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
            elif op == "I":
                aligned.append((None, hyp[j - 1]))
                j -= 1
            elif op == "D":
                aligned.append((ref[i - 1], None))
                i -= 1
            else:
                if i > 0:
                    aligned.append((ref[i - 1], None))
                    i -= 1
                else:
                    aligned.append((None, hyp[j - 1]))
                    j -= 1

        aligned.reverse()
        return aligned

    def best_path_tokens(confnet):
        out = []
        for bin_counts in confnet:
            best_tok = eps
            best_sc = -math.inf
            for tok, sc in bin_counts.items():
                if tok == eps:
                    continue
                if sc > best_sc:
                    best_sc = sc
                    best_tok = tok
            out.append(best_tok if best_sc > -math.inf else eps)
        return out

    items = [(k, v) for k, v in predictions.items() if k not in ignore_keys]
    if not items:
        return ""

    keys = [k for k, _ in items]
    if backbone not in keys:
        raise ValueError(f"Backbone '{backbone}' not found in predictions keys: {keys}")

    confnet = []
    backbone_tokens = tokenize(predictions[backbone])
    for tok in backbone_tokens:
        c = Counter()
        c[tok] += 1.0
        confnet.append(c)

    merge_keys = [k for k in keys if k != backbone]
    for key in merge_keys:
        hyp_tokens = tokenize(predictions[key])

        if not confnet:
            for tok in hyp_tokens:
                c = Counter()
                c[tok] += 1.0
                confnet.append(c)
            continue

        current_backbone = best_path_tokens(confnet)
        alignment = align_tokens(current_backbone, hyp_tokens)

        new_confnet = []
        bin_ptr = 0
        for ref_tok, hyp_tok in alignment:
            if ref_tok is None:
                c = Counter()
                c[hyp_tok if hyp_tok is not None else eps] += 1.0
                new_confnet.append(c)
            else:
                c = confnet[bin_ptr].copy() if bin_ptr < len(confnet) else Counter()
                c[hyp_tok if hyp_tok is not None else eps] += 1.0
                new_confnet.append(c)
                bin_ptr += 1

        confnet = new_confnet

    out_tokens = []
    for bin_counts in confnet:
        if not bin_counts:
            continue

        best_tok = None
        best_sc = -float("inf")
        for tok, sc in bin_counts.items():
            if tok == eps:
                continue
            if sc > best_sc:
                best_sc = sc
                best_tok = tok

        if best_tok is not None:
            out_tokens.append(best_tok)

    return " ".join(out_tokens).strip()


def run_single_setting_benchmark(
    setting_name: str,
    df: pd.DataFrame,
    raw_dir: str | Path,
    processed_dir: str | Path,
    preprocessing_time_lookup: dict[str, float],
    output_dir: str | Path,
    model_names: list[str],
    whisper_lora_adapters_dir: str | Path | None,
    whisper_lora_processor_dir: str | Path | None,
    parakeet_finetuned_checkpoint: str | Path | None,
    rover_model_names: list[str],
    rover_backbone: str,
    whisper_batch_size: int = 16,
    qwen_batch_size: int = 16,
    nemo_batch_size: int = 16,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    references = df["transcript"].astype(str).tolist()
    audio_paths = get_audio_paths_for_setting(
        df=df,
        setting_name=setting_name,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )

    total_audio_duration = total_wav_duration(audio_paths)
    prep_time = 0.0 if setting_name == "no_prep" else float(preprocessing_time_lookup.get(setting_name, 0.0))

    timing: dict[str, float] = {"total_audio_duration": total_audio_duration}
    metrics: dict[str, Any] = {}
    predictions_by_model: dict[str, list[str]] = {}

    for model_name in model_names:
        if model_name == "whisper_lora_finetuned" and whisper_lora_adapters_dir is None:
            continue
        if model_name == "parakeet_finetuned" and parakeet_finetuned_checkpoint is None:
            continue

        logger.info("Loading model %s for setting %s", model_name, setting_name)
        model_obj = load_model_by_name(
            model_name=model_name,
            whisper_lora_adapters_dir=whisper_lora_adapters_dir,
            whisper_lora_processor_dir=whisper_lora_processor_dir,
            parakeet_finetuned_checkpoint=parakeet_finetuned_checkpoint,
        )

        try:
            started = time.time()
            preds = batch_transcribe_single_model(
                model_name=model_name,
                model_obj=model_obj,
                wav_paths=audio_paths,
                whisper_batch_size=whisper_batch_size,
                qwen_batch_size=qwen_batch_size,
                nemo_batch_size=nemo_batch_size,
            )
            elapsed = time.time() - started
        finally:
            del model_obj
            clear_model_memory()

        predictions_by_model[model_name] = preds
        timing[model_name] = float(elapsed + prep_time)

        metrics[model_name] = evaluate_predictions(
            references=references,
            predictions=preds,
            inference_time_sec=timing[model_name],
            total_audio_duration_sec=total_audio_duration,
        )

    rover_rows = []
    active_rover_models = [name for name in rover_model_names if name in predictions_by_model]
    for i in range(len(df)):
        row_preds = {name: str(predictions_by_model[name][i]) for name in active_rover_models}
        rover_rows.append(rover_from_predictions(row_preds, backbone=rover_backbone))

    rover_total_time = sum(timing[name] for name in active_rover_models)
    timing["rover"] = float(rover_total_time)
    metrics["rover"] = evaluate_predictions(
        references=references,
        predictions=rover_rows,
        inference_time_sec=rover_total_time,
        total_audio_duration_sec=total_audio_duration,
    )

    preds_df = df.copy()
    for model_name, preds in predictions_by_model.items():
        preds_df[f"{setting_name}_{model_name}"] = preds
    preds_df[f"{setting_name}_rover"] = rover_rows

    preds_output_path = output_dir / f"{setting_name}_predictions.csv"
    preds_df.to_csv(preds_output_path, index=False)

    result = {
        "setting": setting_name,
        "timing": timing,
        "metrics": metrics,
        "predictions_csv": str(preds_output_path),
        "rover_model_names": active_rover_models,
        "rover_backbone": rover_backbone,
    }

    save_json(result, output_dir / f"{setting_name}_benchmark.json")
    return result


def run_full_benchmark(
    raw_dir: str | Path,
    processed_dir: str | Path,
    output_dir: str | Path,
    preprocessing_methods: list[str] | None = None,
    model_names: list[str] | None = None,
    whisper_lora_adapters_dir: str | Path | None = None,
    whisper_lora_processor_dir: str | Path | None = None,
    parakeet_finetuned_checkpoint: str | Path | None = None,
    rover_model_names: list[str] | None = None,
    rover_backbone: str = "whisper_large_v3_turbo",
    whisper_batch_size: int = 16,
    qwen_batch_size: int = 16,
    nemo_batch_size: int = 16,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_metadata(raw_dir)
    preprocessing_methods = preprocessing_methods or DEFAULT_PREPROCESSING_METHODS
    model_names = model_names or DEFAULT_MODEL_NAMES
    preprocessing_time_lookup = load_preprocessing_time(processed_dir)

    rover_model_names = rover_model_names or [
        "whisper_large_v3_turbo",
        "qwen",
        "canary",
        "parakeet",
    ]

    settings = ["no_prep"] + preprocessing_methods
    all_results: dict[str, Any] = {}

    for setting_name in settings:
        logger.info("Benchmarking setting: %s", setting_name)
        all_results[setting_name] = run_single_setting_benchmark(
            setting_name=setting_name,
            df=df,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            preprocessing_time_lookup=preprocessing_time_lookup,
            output_dir=output_dir,
            model_names=model_names,
            whisper_lora_adapters_dir=whisper_lora_adapters_dir,
            whisper_lora_processor_dir=whisper_lora_processor_dir,
            parakeet_finetuned_checkpoint=parakeet_finetuned_checkpoint,
            rover_model_names=rover_model_names,
            rover_backbone=rover_backbone,
            whisper_batch_size=whisper_batch_size,
            qwen_batch_size=qwen_batch_size,
            nemo_batch_size=nemo_batch_size,
        )

    rows = []
    for setting_name, result in all_results.items():
        for model_name, model_metrics in result["metrics"].items():
            rows.append(
                {
                    "setting": setting_name,
                    "model": model_name,
                    "wer": model_metrics["wer"],
                    "cer": model_metrics["cer"],
                    "f1": model_metrics["f1"],
                    "rtf": model_metrics["rtf"],
                    "num_samples": model_metrics["num_samples"],
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_csv = output_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    save_json(all_results, output_dir / "benchmark_results.json")

    return {
        "results": all_results,
        "summary_csv": str(summary_csv),
        "results_json": str(output_dir / "benchmark_results.json"),
    }