from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jiwer
from jiwer import cer, wer
from sklearn.metrics import f1_score

ASR_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)

WER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)

CER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfChars(),
    ]
)


def normalize_text(text: str) -> str:
    return ASR_TRANSFORM(text)


def compute_wer(reference: str, prediction: str) -> float:
    return float(
        wer(
            reference,
            prediction,
            reference_transform=WER_TRANSFORM,
            hypothesis_transform=WER_TRANSFORM,
        )
    )


def compute_cer(reference: str, prediction: str) -> float:
    return float(
        cer(
            reference,
            prediction,
            reference_transform=CER_TRANSFORM,
            hypothesis_transform=CER_TRANSFORM,
        )
    )


def compute_f1_asr(reference: str, prediction: str) -> float:
    """
    Word-presence F1 using normalized text.

    This keeps the same logic as your original notebook:
    - normalize text
    - split into words
    - build vocabulary from union of words
    - compute binary presence vectors
    """
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    ref_words = reference.split()
    pred_words = prediction.split()

    vocab = sorted(set(ref_words + pred_words))

    if not vocab:
        return 1.0

    y_true = [1 if word in ref_words else 0 for word in vocab]
    y_pred = [1 if word in pred_words else 0 for word in vocab]

    return float(f1_score(y_true, y_pred, zero_division=0))


def compute_rtf(inference_time_sec: float, audio_length_sec: float) -> float:
    if audio_length_sec <= 0:
        raise ValueError("audio_length_sec must be greater than 0.")
    return float(inference_time_sec) / float(audio_length_sec)


def evaluate_predictions(
    references: list[str],
    predictions: list[str],
    inference_time_sec: float | None = None,
    total_audio_duration_sec: float | None = None,
) -> dict[str, Any]:
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length.")

    n = len(references)
    if n == 0:
        return {
            "wer": None,
            "cer": None,
            "f1": None,
            "rtf": None,
            "num_samples": 0,
        }

    wer_value = sum(compute_wer(references[i], predictions[i]) for i in range(n)) / n
    cer_value = sum(compute_cer(references[i], predictions[i]) for i in range(n)) / n
    f1_value = sum(compute_f1_asr(references[i], predictions[i]) for i in range(n)) / n

    rtf_value = None
    if inference_time_sec is not None and total_audio_duration_sec is not None:
        rtf_value = compute_rtf(inference_time_sec, total_audio_duration_sec)

    return {
        "wer": float(wer_value),
        "cer": float(cer_value),
        "f1": float(f1_value),
        "rtf": float(rtf_value) if rtf_value is not None else None,
        "num_samples": n,
    }

def evaluate_pair(
    reference: str,
    prediction: str,
    inference_time_sec: float | None = None,
    audio_length_sec: float | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "reference": reference,
        "prediction": prediction,
        "normalized_reference": normalize_text(reference),
        "normalized_prediction": normalize_text(prediction),
        "wer": compute_wer(reference, prediction),
        "cer": compute_cer(reference, prediction),
        "f1_asr": compute_f1_asr(reference, prediction),
    }

    if inference_time_sec is not None:
        result["inference_time_sec"] = float(inference_time_sec)

    if audio_length_sec is not None:
        result["audio_length_sec"] = float(audio_length_sec)

    if inference_time_sec is not None and audio_length_sec is not None:
        result["rtf"] = compute_rtf(inference_time_sec, audio_length_sec)

    if extra_metadata:
        result.update(extra_metadata)

    return result


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {
            "num_samples": 0,
            "avg_wer": None,
            "avg_cer": None,
            "avg_f1_asr": None,
            "avg_rtf": None,
        }

    def mean_of(key: str) -> float | None:
        values = [item[key] for item in results if key in item and item[key] is not None]
        if not values:
            return None
        return float(sum(values) / len(values))

    return {
        "num_samples": len(results),
        "avg_wer": mean_of("wer"),
        "avg_cer": mean_of("cer"),
        "avg_f1_asr": mean_of("f1_asr"),
        "avg_rtf": mean_of("rtf"),
    }


def save_json(data: Any, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
