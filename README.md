# Speech-to-Text Finetuning and Benchmarking Pipeline

This project builds an end-to-end ASR workflow:
- audio preprocessing (multiple denoise/enhancement methods),
- data augmentation with fixed splits,
- finetuning (`Parakeet` and `Whisper + LoRA`),
- benchmarking across base + finetuned models,
- optional standalone evaluation utilities.

The command order below is the intended workflow and matches how the code is wired.

## 1) Prerequisites

- Python `==3.11`
- `uv` package manager
- NVIDIA GPU + CUDA recommended (required for practical training/benchmark speed)
- Enough disk for generated audio + model artifacts

Install `uv`:

```bash
pip install uv
```

Install dependencies:

```bash
uv sync
```

## Experiment Environment

These experiments were run on:
- CPU: AMD EPYC 7502 (32 cores / 64 threads)
- GPU: NVIDIA GeForce RTX 3060 (12 GB VRAM, driver 570.133.20)
- RAM: 125 GiB

## 2) Expected Data Layout

Place your dataset like this:

```text
data/
  raw/
    metadata.csv
    records/
      <audio_1>.wav
      <audio_2>.wav
      ...
```

`metadata.csv` must include these columns:
- `file_name` (wav filename relative to `records/`)
- `transcript` (ground truth text)

## 3) Pipeline Run Order

### Step A: Preprocessing

Runs all preprocessing methods by default:

```bash
uv run python -m scripts.run_preprocessing
```

Outputs:
- `data/processed/<method>/*.wav`
- `data/processed/preprocessing_time.json`
- `data/processed/preprocessing_summary_all.json`
- per-method summaries/metadata in each method directory

Implemented methods:
- `normalization`
- `highpass`
- `spectral_gating_denoise`
- `rnnoise_denoise`
- `deepfilternet_denoise`
- `wpe_dereverb`
- `meta_denoiser`
- `meta_denoiser_oa_blend`



### Step B: Augmentation + Fixed Splits

Creates train/val/test splits and augments train only:

```bash
uv run python -m scripts.run_augmentation
```

Default split sizes:
- train: `300`
- val: `100`
- test: `100`
- augmentations per train file: `3`

Outputs (default `data/augmented`):
- `splits/train_augmented_manifest.json`
- `splits/val_manifest.json`
- `splits/test_manifest.json`
- `train_augmented/records/*.wav`
- `train_augmented/metadata.csv`
- `augmentation_summary.json`

### Step C: Finetune Parakeet (NeMo)

Uses manifests from Step B:

```bash
uv run python -m scripts.run_finetune_parakeet
```

Default pretrained init:
- `nvidia/parakeet-tdt-0.6b-v3`

Outputs (default `results/finetuning/parakeet_augmented`):
- `manifests/train.jsonl`
- `manifests/validation.jsonl`
- `nemo_experiments/...` (NeMo training outputs)
- `artifacts/finetuned_model.nemo` (copied latest checkpoint)
- `training_summary.json`
- `train_stdout.log` / `train_stderr.log`

### Step D: Finetune Whisper with LoRA

```bash
uv run python -m scripts.run_finetune_whisper_lora
```

The script auto-sets cache env vars to `/tmp/hf_home` if they are not set:
- `HF_HOME`
- `HUGGINGFACE_HUB_CACHE`
- `TRANSFORMERS_CACHE`

Outputs (default `results/finetuning/whisper_lora`):
- `splits/train.csv`, `valid.csv`, `test.csv`
- `trainer_output/` (HF Trainer outputs)
- `lora_adapters/` (LoRA weights/config)
- processor/tokenizer files in output root
- `training_summary.json`

### Step E: Benchmarking

Runs all models over:
- raw audio (`no_prep`) and
- each preprocessing setting in `data/processed`

```bash
uv run python -m scripts.run_benchmarking
```

Default model set:
- `whisper_large_v3_turbo`
- `qwen`
- `canary`
- `parakeet`
- `whisper_lora_finetuned`
- `parakeet_finetuned`
- plus `rover` fusion output

Outputs (default `results/benchmarking`):
- `<setting>_predictions.csv`
- `<setting>_benchmark.json`
- `benchmark_summary.csv`
- `benchmark_results.json`

## 4) Optional: Standalone Evaluation Utility

Evaluate any list of prediction pairs:

```bash
uv run python -m scripts.run_evaluation \
  --input-json path/to/records.json \
  --output-dir results/evaluation \
  --prefix my_eval
```

Input format (`records.json`) is a list of objects with:
- `reference`
- `prediction`
- optional `inference_time_sec`, `audio_length_sec`, and extra metadata fields

Metrics include:
- WER
- CER
- F1 (word presence)
- RTF (if timing + audio duration provided)

## 5) Repository Structure

```text
.
├── config/
│   └── speech_to_text_finetune.yaml
├── data/
│   ├── raw/
│   │   ├── metadata.csv
│   │   └── records/
│   ├── processed/
│   │   └── <preprocessing_method>/
│   └── augmented/
│       ├── splits/
│       └── train_augmented/
├── notebooks/
│   └── report.ipynb
├── results/
│   ├── finetuning/
│   │   ├── parakeet_augmented/
│   │   └── whisper_lora/
│   └── benchmarking/
├── scripts/
│   ├── run_preprocessing.py
│   ├── run_augmentation.py
│   ├── run_finetune_parakeet.py
│   ├── run_finetune_whisper_lora.py
│   ├── run_benchmarking.py
│   └── run_evaluation.py
├── src/
│   ├── preprocessing.py
│   ├── augmentation.py
│   ├── finetune_parakeet.py
│   ├── finetune_whisper_lora.py
│   ├── models.py
│   ├── benchmarking.py
│   ├── evaluation.py
│   └── speech_to_text_finetune.py
├── pyproject.toml
└── README.md
```

## 6) Notes and Troubleshooting

- Ensure every `file_name` in `metadata.csv` exists under `data/raw/records`.
- Augmentation will fail if metadata has fewer rows than `train_count + val_count + test_count`.
- Benchmarking expects processed files for all configured preprocessing methods; run preprocessing first.
- If Parakeet finetuning fails, check:
  - `results/finetuning/parakeet_augmented/train_stderr.log`
  - `results/finetuning/parakeet_augmented/train_stdout.log`
- If disk cache issues occur for Hugging Face models, export custom cache paths before training.
