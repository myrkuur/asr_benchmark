from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from audiomentations import (
    AddBackgroundNoise,
    AddGaussianNoise,
    ApplyImpulseResponse,
    ClippingDistortion,
    Compose,
    Gain,
    HighPassFilter,
    LowPassFilter,
    PitchShift,
    Shift,
    TimeStretch,
)

logger = logging.getLogger(__name__)


DEFAULT_SEED = 2026


def save_json(data: Any, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_mono_wav(path: str | Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path))
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)

    max_abs = np.max(np.abs(y)) if len(y) else 0.0
    if max_abs > 1.0:
        y = y / max_abs

    return y, sr


def write_wav(path: str | Path, y: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0).astype(np.float32), sr)


def fix_length(y_aug: np.ndarray, target_len: int) -> np.ndarray:
    if len(y_aug) == target_len:
        return y_aug
    if len(y_aug) > target_len:
        return y_aug[:target_len]
    return np.pad(y_aug, (0, target_len - len(y_aug)), mode="constant")


def build_augmenter(
    noise_dir: str | Path | None = None,
    rir_dir: str | Path | None = None,
    snr_min: float = 3.0,
    snr_max: float = 20.0,
    speed_min: float = 0.9,
    speed_max: float = 1.1,
    pitch_min: float = -2.0,
    pitch_max: float = 2.0,
    gaussian_noise_min: float = 0.001,
    gaussian_noise_max: float = 0.015,
) -> Compose:
    transforms = []

    if noise_dir is not None and Path(noise_dir).exists():
        transforms.append(
            AddBackgroundNoise(
                sounds_path=str(noise_dir),
                min_snr_in_db=snr_min,
                max_snr_in_db=snr_max,
                p=0.5,
            )
        )

    transforms.append(
        AddGaussianNoise(
            min_amplitude=gaussian_noise_min,
            max_amplitude=gaussian_noise_max,
            p=0.3,
        )
    )

    if rir_dir is not None and Path(rir_dir).exists():
        transforms.append(
            ApplyImpulseResponse(
                ir_path=str(rir_dir),
                p=0.3,
            )
        )

    transforms.append(
        TimeStretch(
            min_rate=speed_min,
            max_rate=speed_max,
            p=0.5,
            leave_length_unchanged=True,
        )
    )

    transforms.append(
        PitchShift(
            min_semitones=pitch_min,
            max_semitones=pitch_max,
            p=0.3,
        )
    )

    transforms.append(
        Gain(
            min_gain_db=-6,
            max_gain_db=6,
            p=0.4,
        )
    )

    transforms.append(
        Shift(
            min_shift=-0.1,
            max_shift=0.1,
            p=0.4,
            rollover=False,
        )
    )

    transforms.append(
        ClippingDistortion(
            min_percentile_threshold=1,
            max_percentile_threshold=10,
            p=0.2,
        )
    )

    transforms.append(
        LowPassFilter(
            min_cutoff_freq=2000,
            max_cutoff_freq=7500,
            p=0.2,
        )
    )

    transforms.append(
        HighPassFilter(
            min_cutoff_freq=20,
            max_cutoff_freq=400,
            p=0.2,
        )
    )

    return Compose(transforms)


def split_metadata(
    metadata_csv: str | Path,
    train_count: int = 300,
    val_count: int = 100,
    test_count: int = 100,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metadata_csv = Path(metadata_csv)
    df = pd.read_csv(metadata_csv)

    required_cols = {"file_name", "transcript"}
    if not required_cols.issubset(df.columns):
        raise ValueError("metadata.csv must contain columns: file_name, transcript")

    total_needed = train_count + val_count + test_count
    if len(df) < total_needed:
        raise ValueError(
            f"Not enough rows in metadata.csv. Needed {total_needed}, found {len(df)}."
        )

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_df = df.iloc[:train_count].copy()
    val_df = df.iloc[train_count : train_count + val_count].copy()
    test_df = df.iloc[train_count + val_count : train_count + val_count + test_count].copy()

    return train_df, val_df, test_df


def dataframe_to_manifest_records(
    df: pd.DataFrame,
    records_dir: str | Path,
) -> list[dict[str, Any]]:
    records_dir = Path(records_dir)

    records = []
    for _, row in df.iterrows():
        wav_path = records_dir / str(row["file_name"])
        if not wav_path.exists():
            logger.warning("Missing audio file for manifest: %s", wav_path)
            continue

        info = sf.info(str(wav_path))
        duration = float(info.frames) / float(info.samplerate)

        records.append(
            {
                "audio_filepath": str(wav_path.resolve()),
                "duration": duration,
                "text": str(row["transcript"]),
            }
        )

    return records


def augment_training_split(
    train_df: pd.DataFrame,
    raw_records_dir: str | Path,
    output_records_dir: str | Path,
    n_aug_per_file: int = 3,
    seed: int = DEFAULT_SEED,
    noise_dir: str | Path | None = None,
    rir_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    np.random.seed(seed)
    random.seed(seed)

    raw_records_dir = Path(raw_records_dir)
    output_records_dir = Path(output_records_dir)
    output_records_dir.mkdir(parents=True, exist_ok=True)

    augmenter = build_augmenter(noise_dir=noise_dir, rir_dir=rir_dir)

    rows: list[dict[str, str]] = []
    file_metadata: list[dict[str, Any]] = []

    for _, row in train_df.iterrows():
        fname = str(row["file_name"])
        transcript = str(row["transcript"])
        src = raw_records_dir / fname

        if not src.exists():
            file_metadata.append(
                {
                    "source_file": fname,
                    "output_file": None,
                    "kind": "missing_source",
                    "status": "skipped",
                    "transcript": transcript,
                    "error": f"Missing source file: {src}",
                }
            )
            continue

        y, sr = read_mono_wav(src)

        write_wav(output_records_dir / fname, y, sr)
        rows.append({"file_name": fname, "transcript": transcript})
        file_metadata.append(
            {
                "source_file": fname,
                "output_file": fname,
                "kind": "original_train_copy",
                "status": "success",
                "transcript": transcript,
                "sample_rate": sr,
                "num_samples": int(len(y)),
                "augmentation_index": None,
            }
        )

        stem = Path(fname).stem
        for i in range(n_aug_per_file):
            y_aug = augmenter(samples=y, sample_rate=sr)
            y_aug = fix_length(y_aug, len(y))

            out_name = f"{stem}__aug{i:02d}.wav"
            write_wav(output_records_dir / out_name, y_aug, sr)

            rows.append({"file_name": out_name, "transcript": transcript})
            file_metadata.append(
                {
                    "source_file": fname,
                    "output_file": out_name,
                    "kind": "augmented_train_copy",
                    "status": "success",
                    "transcript": transcript,
                    "sample_rate": sr,
                    "num_samples": int(len(y_aug)),
                    "augmentation_index": i,
                }
            )

    return pd.DataFrame(rows), file_metadata


def run_augmentation_with_fixed_splits(
    metadata_csv: str | Path,
    raw_records_dir: str | Path,
    output_dir: str | Path,
    train_count: int = 300,
    val_count: int = 100,
    test_count: int = 100,
    n_aug_per_file: int = 3,
    seed: int = DEFAULT_SEED,
    noise_dir: str | Path | None = None,
    rir_dir: str | Path | None = None,
) -> dict[str, Any]:
    started_at = time.time()

    metadata_csv = Path(metadata_csv)
    raw_records_dir = Path(raw_records_dir)
    output_dir = Path(output_dir)

    splits_dir = output_dir / "splits"
    augmented_train_dir = output_dir / "train_augmented"

    splits_dir.mkdir(parents=True, exist_ok=True)
    augmented_train_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = split_metadata(
        metadata_csv=metadata_csv,
        train_count=train_count,
        val_count=val_count,
        test_count=test_count,
        seed=seed,
    )

    train_df.to_csv(splits_dir / "train_raw.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    augmented_train_df, file_metadata = augment_training_split(
        train_df=train_df,
        raw_records_dir=raw_records_dir,
        output_records_dir=augmented_train_dir / "records",
        n_aug_per_file=n_aug_per_file,
        seed=seed,
        noise_dir=noise_dir,
        rir_dir=rir_dir,
    )

    augmented_train_df.to_csv(augmented_train_dir / "metadata.csv", index=False)

    train_manifest = dataframe_to_manifest_records(
        augmented_train_df,
        augmented_train_dir / "records",
    )
    val_manifest = dataframe_to_manifest_records(val_df, raw_records_dir)
    test_manifest = dataframe_to_manifest_records(test_df, raw_records_dir)

    save_json(train_manifest, splits_dir / "train_augmented_manifest.json")
    save_json(val_manifest, splits_dir / "val_manifest.json")
    save_json(test_manifest, splits_dir / "test_manifest.json")
    save_json(file_metadata, augmented_train_dir / "augmentation_file_metadata.json")

    summary = {
        "metadata_csv": str(metadata_csv),
        "raw_records_dir": str(raw_records_dir),
        "output_dir": str(output_dir),
        "train_count": train_count,
        "val_count": val_count,
        "test_count": test_count,
        "n_aug_per_file": n_aug_per_file,
        "seed": seed,
        "num_train_raw": len(train_df),
        "num_val_raw": len(val_df),
        "num_test_raw": len(test_df),
        "num_augmented_train_rows": len(augmented_train_df),
        "train_manifest_path": str(splits_dir / "train_augmented_manifest.json"),
        "val_manifest_path": str(splits_dir / "val_manifest.json"),
        "test_manifest_path": str(splits_dir / "test_manifest.json"),
        "elapsed_seconds": round(time.time() - started_at, 6),
    }

    save_json(summary, output_dir / "augmentation_summary.json")
    return summary