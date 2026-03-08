from __future__ import annotations

import gc
from pathlib import Path
from typing import List

import librosa
import torch
from nemo.collections.asr.models import ASRModel, EncDecRNNTBPEModel
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from transformers import AutoProcessor, WhisperForConditionalGeneration

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

WHISPER_ID = "openai/whisper-large-v3-turbo"
QWEN_ID = "Qwen/Qwen3-ASR-1.7B"
CANARY_ID = "nvidia/canary-1b-v2"
PARAKEET_ID = "nvidia/parakeet-tdt-0.6b-v3"


def clear_model_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# -------------------------------------------------------------------
# Loaders
# -------------------------------------------------------------------
def load_whisper_large_v3_turbo():
    model = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_ID,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(DEVICE)
    model.eval()

    processor = AutoProcessor.from_pretrained(WHISPER_ID)

    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="en",
        task="transcribe",
    )

    return {"model": model, "processor": processor}


def load_whisper_lora_finetuned(
    adapters_dir: str | Path,
    processor_dir: str | Path | None = None,
):
    base_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID)
    model = PeftModel.from_pretrained(base_model, str(adapters_dir))
    model.to(DEVICE)
    model.eval()

    if processor_dir is not None:
        processor = AutoProcessor.from_pretrained(str(processor_dir))
    else:
        processor = AutoProcessor.from_pretrained(WHISPER_ID)

    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="en",
        task="transcribe",
    )

    return {"model": model, "processor": processor}


def load_qwen():
    return Qwen3ASRModel.from_pretrained(
        QWEN_ID,
        dtype=DTYPE,
        device_map=DEVICE,
        max_inference_batch_size=32,
        max_new_tokens=256,
    )


def load_canary():
    return ASRModel.from_pretrained(model_name=CANARY_ID)


def load_parakeet():
    return ASRModel.from_pretrained(PARAKEET_ID)


def load_parakeet_finetuned(nemo_checkpoint_path: str | Path):
    return EncDecRNNTBPEModel.restore_from(str(nemo_checkpoint_path))


def load_model_by_name(
    model_name: str,
    whisper_lora_adapters_dir: str | Path | None = None,
    whisper_lora_processor_dir: str | Path | None = None,
    parakeet_finetuned_checkpoint: str | Path | None = None,
):
    if model_name == "whisper_large_v3_turbo":
        return load_whisper_large_v3_turbo()
    if model_name == "whisper_lora_finetuned":
        if whisper_lora_adapters_dir is None:
            raise ValueError("whisper_lora_adapters_dir is required.")
        return load_whisper_lora_finetuned(
            adapters_dir=whisper_lora_adapters_dir,
            processor_dir=whisper_lora_processor_dir,
        )
    if model_name == "qwen":
        return load_qwen()
    if model_name == "canary":
        return load_canary()
    if model_name == "parakeet":
        return load_parakeet()
    if model_name == "parakeet_finetuned":
        if parakeet_finetuned_checkpoint is None:
            raise ValueError("parakeet_finetuned_checkpoint is required.")
        return load_parakeet_finetuned(parakeet_finetuned_checkpoint)

    raise ValueError(f"Unknown model name: {model_name}")


# -------------------------------------------------------------------
# Whisper helpers
# -------------------------------------------------------------------
def _load_audio_for_whisper(wav_path: str, sample_rate: int = 16000):
    audio, sr = librosa.load(wav_path, sr=sample_rate, mono=True)
    return audio, sr


def transcribe_whisper_large_v3_turbo(model_bundle, wav_path: str) -> str:
    model = model_bundle["model"]
    processor = model_bundle["processor"]

    audio, sr = _load_audio_for_whisper(wav_path)

    inputs = processor(
        audio=audio,
        sampling_rate=sr,
        return_tensors="pt",
    )

    input_features = inputs["input_features"].to(model.device)
    if torch.cuda.is_available():
        input_features = input_features.to(dtype=next(model.parameters()).dtype)

    with torch.no_grad():
        predicted_ids = model.generate(input_features=input_features)

    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return text


def batch_transcribe_whisper_large_v3_turbo(
    model_bundle,
    wav_paths: List[str],
    batch_size: int = 8,
) -> List[str]:
    if not wav_paths:
        return []

    model = model_bundle["model"]
    processor = model_bundle["processor"]

    texts: List[str] = []

    for i in range(0, len(wav_paths), batch_size):
        chunk = wav_paths[i:i + batch_size]

        audios = []
        for wav_path in chunk:
            audio, sr = _load_audio_for_whisper(wav_path)
            audios.append(audio)

        inputs = processor(
            audio=audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )

        input_features = inputs["input_features"].to(model.device)
        if torch.cuda.is_available():
            input_features = input_features.to(dtype=next(model.parameters()).dtype)

        with torch.no_grad():
            predicted_ids = model.generate(input_features=input_features)

        batch_texts = processor.batch_decode(predicted_ids, skip_special_tokens=True)
        texts.extend(batch_texts)

    return texts


def transcribe_whisper_lora_finetuned(
    model_bundle,
    wav_path: str,
    language: str = "en",
    task: str = "transcribe",
) -> str:
    model = model_bundle["model"]
    processor = model_bundle["processor"]

    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=language,
        task=task,
    )

    audio, sr = _load_audio_for_whisper(wav_path)

    inputs = processor(
        audio=audio,
        sampling_rate=sr,
        return_tensors="pt",
    )

    input_features = inputs["input_features"].to(model.device)
    if torch.cuda.is_available():
        input_features = input_features.to(dtype=next(model.parameters()).dtype)

    with torch.no_grad():
        predicted_ids = model.generate(input_features=input_features)

    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return text


def batch_transcribe_whisper_lora_finetuned(
    model_bundle,
    wav_paths: List[str],
    batch_size: int = 8,
    language: str = "en",
    task: str = "transcribe",
) -> List[str]:
    if not wav_paths:
        return []

    model = model_bundle["model"]
    processor = model_bundle["processor"]

    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=language,
        task=task,
    )

    texts: List[str] = []

    for i in range(0, len(wav_paths), batch_size):
        chunk = wav_paths[i:i + batch_size]

        audios = []
        for wav_path in chunk:
            audio, sr = _load_audio_for_whisper(wav_path)
            audios.append(audio)

        inputs = processor(
            audio=audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )

        input_features = inputs["input_features"].to(model.device)
        if torch.cuda.is_available():
            input_features = input_features.to(dtype=next(model.parameters()).dtype)

        with torch.no_grad():
            predicted_ids = model.generate(input_features=input_features)

        batch_texts = processor.batch_decode(predicted_ids, skip_special_tokens=True)
        texts.extend(batch_texts)

    return texts


# -------------------------------------------------------------------
# Other models
# -------------------------------------------------------------------
def transcribe_qwen(model, wav_path: str) -> str:
    results = model.transcribe(audio=wav_path, language=None)
    return results[0].text


def batch_transcribe_qwen(
    model,
    wav_paths: List[str],
    batch_size: int = 8,
    language=None,
) -> List[str]:
    if not wav_paths:
        return []

    texts: List[str] = []
    for i in range(0, len(wav_paths), batch_size):
        chunk = wav_paths[i:i + batch_size]
        results = model.transcribe(audio=chunk, language=language)
        texts.extend([r.text for r in results])
    return texts


def transcribe_canary(model, wav_path: str) -> str:
    output = model.transcribe([wav_path], verbose=False)
    return output[0].text


def batch_transcribe_canary(
    model,
    wav_paths: List[str],
    batch_size: int = 8,
) -> List[str]:
    if not wav_paths:
        return []

    texts: List[str] = []
    for i in range(0, len(wav_paths), batch_size):
        chunk = wav_paths[i:i + batch_size]
        hyps = model.transcribe(chunk, verbose=False)
        texts.extend([h.text for h in hyps])
    return texts


def transcribe_parakeet(model, wav_path: str) -> str:
    output = model.transcribe([wav_path], verbose=False)
    return output[0].text


def batch_transcribe_parakeet(
    model,
    wav_paths: List[str],
    batch_size: int = 8,
) -> List[str]:
    if not wav_paths:
        return []

    texts: List[str] = []
    for i in range(0, len(wav_paths), batch_size):
        chunk = wav_paths[i:i + batch_size]
        hyps = model.transcribe(chunk, verbose=False)
        texts.extend([h.text for h in hyps])
    return texts


def batch_transcribe_parakeet_finetuned(
    model,
    wav_paths: List[str],
    batch_size: int = 8,
) -> List[str]:
    return batch_transcribe_parakeet(model, wav_paths, batch_size=batch_size)


# -------------------------------------------------------------------
# Unified dispatch
# -------------------------------------------------------------------
def batch_transcribe_single_model(
    model_name: str,
    model_obj,
    wav_paths: List[str],
    whisper_batch_size: int = 16,
    qwen_batch_size: int = 16,
    nemo_batch_size: int = 16,
) -> List[str]:
    if model_name == "whisper_large_v3_turbo":
        return batch_transcribe_whisper_large_v3_turbo(
            model_obj, wav_paths, batch_size=whisper_batch_size
        )
    if model_name == "whisper_lora_finetuned":
        return batch_transcribe_whisper_lora_finetuned(
            model_obj, wav_paths, batch_size=whisper_batch_size
        )
    if model_name == "qwen":
        return batch_transcribe_qwen(
            model_obj, wav_paths, batch_size=qwen_batch_size, language=None
        )
    if model_name == "canary":
        return batch_transcribe_canary(
            model_obj, wav_paths, batch_size=nemo_batch_size
        )
    if model_name == "parakeet":
        return batch_transcribe_parakeet(
            model_obj, wav_paths, batch_size=nemo_batch_size
        )
    if model_name == "parakeet_finetuned":
        return batch_transcribe_parakeet_finetuned(
            model_obj, wav_paths, batch_size=nemo_batch_size
        )

    raise ValueError(f"Unknown model name: {model_name}")