from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import soundfile as sf
import webrtcvad

logger = logging.getLogger(__name__)

AudioPath = str | Path


def _to_path(path: AudioPath) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _ensure_parent_dir(path: AudioPath) -> None:
    _to_path(path).parent.mkdir(parents=True, exist_ok=True)


def _validate_audio_array(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.size == 0:
        return y.astype(np.float32, copy=False)
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    return y.astype(np.float32, copy=False)


def _peak_scale(y: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    y = _validate_audio_array(y)
    if y.size == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak <= 0.0:
        return y
    target_peak = float(10 ** (peak_dbfs / 20.0))
    return (y / peak * target_peak).astype(np.float32, copy=False)


def _match_channels(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]

    ca, cb = a.shape[1], b.shape[1]
    if ca == cb:
        return a, b
    if ca == 1 and cb > 1:
        return np.repeat(a, cb, axis=1), b
    if cb == 1 and ca > 1:
        return a, np.repeat(b, ca, axis=1)

    raise ValueError(f"Channel mismatch cannot be reconciled: {ca} vs {cb}")


def get_audio_duration_seconds(path: AudioPath) -> float | None:
    try:
        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return None


def normalize(
    in_wav: AudioPath,
    out_wav: AudioPath,
    target_sr: int = 16000,
    peak_dbfs: float = -1.0,
    vad_aggressiveness: int = 2,
    vad_frame_ms: int = 30,
    vad_padding_ms: int = 150,
    min_speech_ms: int = 200,
) -> tuple[np.ndarray, int]:
    """
    Baseline preprocessing:
    - load mono at target_sr
    - trim leading/trailing silence with WebRTC VAD on pre-normalized signal
    - peak scale after trimming
    - save
    """
    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    if vad_frame_ms not in (10, 20, 30):
        raise ValueError("vad_frame_ms must be 10, 20, or 30.")
    if target_sr not in (8000, 16000, 32000, 48000):
        raise ValueError("WebRTC VAD requires target_sr in {8000,16000,32000,48000}.")
    if vad_aggressiveness not in (0, 1, 2, 3):
        raise ValueError("vad_aggressiveness must be 0, 1, 2, or 3.")
    if vad_padding_ms < 0 or min_speech_ms < 0:
        raise ValueError("vad_padding_ms and min_speech_ms must be non-negative.")
    if peak_dbfs > 0:
        warnings.warn("peak_dbfs > 0 may clip audio. Consider <= 0 dBFS.", stacklevel=2)

    y, sr = librosa.load(str(in_wav), sr=target_sr, mono=True)
    y = _validate_audio_array(y)

    if y.size == 0:
        sf.write(str(out_wav), y, target_sr)
        return y, target_sr

    vad = webrtcvad.Vad(vad_aggressiveness)
    frame_len = int(target_sr * vad_frame_ms / 1000)

    if frame_len <= 0 or len(y) < frame_len:
        y_out = _peak_scale(y, peak_dbfs=peak_dbfs)
        sf.write(str(out_wav), y_out, target_sr)
        return y_out, target_sr

    y16 = (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    raw_bytes = y16.tobytes()

    frame_bytes = frame_len * 2
    n_frames = len(raw_bytes) // frame_bytes

    if n_frames == 0:
        y_out = _peak_scale(y, peak_dbfs=peak_dbfs)
        sf.write(str(out_wav), y_out, target_sr)
        return y_out, target_sr

    speech_flags = []
    for i in range(n_frames):
        start = i * frame_bytes
        end = (i + 1) * frame_bytes
        frame = raw_bytes[start:end]
        speech_flags.append(vad.is_speech(frame, target_sr))

    if any(speech_flags):
        first = next(i for i, s in enumerate(speech_flags) if s)
        last = len(speech_flags) - 1 - next(i for i, s in enumerate(reversed(speech_flags)) if s)

        pad_frames = int(vad_padding_ms / vad_frame_ms)
        start_f = max(0, first - pad_frames)
        end_f = min(n_frames - 1, last + pad_frames)

        start_s = start_f * frame_len
        end_s = (end_f + 1) * frame_len
        y_trim = y[start_s:end_s]

        if len(y_trim) < int(target_sr * min_speech_ms / 1000):
            y_trim = y
    else:
        y_trim = y

    y_out = _peak_scale(y_trim, peak_dbfs=peak_dbfs)
    sf.write(str(out_wav), y_out, target_sr)
    return y_out, target_sr


def pydub_highpass(in_wav: AudioPath, out_wav: AudioPath, cutoff_hz: int = 80) -> str:
    from pydub import AudioSegment

    if cutoff_hz <= 0:
        raise ValueError("cutoff_hz must be > 0")

    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    audio = AudioSegment.from_wav(str(in_wav))
    audio = audio.set_channels(1)
    filtered = audio.high_pass_filter(cutoff_hz)
    filtered.export(str(out_wav), format="wav")
    return str(out_wav)


def spectral_gating_denoise_wav(
    in_wav: AudioPath,
    out_wav: AudioPath,
    stationary: bool = False,
    time_constant_s: float = 1.0,
) -> tuple[np.ndarray, int]:
    import noisereduce as nr

    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    if time_constant_s <= 0:
        raise ValueError("time_constant_s must be > 0")

    data, rate = sf.read(str(in_wav), always_2d=True, dtype="float32")

    if data.shape[0] == 0:
        sf.write(str(out_wav), data, rate)
        return data, rate

    denoised_channels = []
    for ch in range(data.shape[1]):
        den_ch = nr.reduce_noise(
            y=data[:, ch],
            sr=rate,
            stationary=stationary,
            time_constant_s=time_constant_s,
        )
        denoised_channels.append(_validate_audio_array(den_ch))

    reduced_noise = np.stack(denoised_channels, axis=1)
    reduced_noise = np.clip(reduced_noise, -1.0, 1.0).astype(np.float32, copy=False)

    out_data = reduced_noise[:, 0] if reduced_noise.shape[1] == 1 else reduced_noise
    sf.write(str(out_wav), out_data, rate)
    return out_data, rate


@lru_cache(maxsize=4)
def _get_rnnoise(sample_rate: int):
    from pyrnnoise import RNNoise
    return RNNoise(sample_rate=sample_rate)


def rnnoise_denoise_wav(
    in_wav: AudioPath,
    out_wav: AudioPath,
    sample_rate: int = 16000,
    return_speech_probs: bool = False,
):
    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")

    denoiser = _get_rnnoise(sample_rate=sample_rate)
    speech_probs = []

    for speech_prob in denoiser.denoise_wav(str(in_wav), str(out_wav)):
        if return_speech_probs:
            speech_probs.append(float(speech_prob))

    if return_speech_probs:
        return str(out_wav), speech_probs
    return str(out_wav)


@lru_cache(maxsize=1)
def _get_df_bundle():
    from df.enhance import init_df
    return init_df()


def deepfilternet_denoise_wav(in_wav: AudioPath, out_wav: AudioPath) -> str:
    from df.enhance import enhance, load_audio, save_audio

    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    model, df_state, _ = _get_df_bundle()
    audio, _ = load_audio(str(in_wav), sr=df_state.sr())
    enhanced_audio = enhance(model, df_state, audio)
    save_audio(str(out_wav), enhanced_audio, df_state.sr())
    return str(out_wav)


_VALID_META_MODELS = {"dns48", "dns64", "master64"}


@lru_cache(maxsize=6)
def _get_meta_model(model_name: str, device: str):
    from denoiser import pretrained

    if model_name not in _VALID_META_MODELS:
        raise ValueError("model_name must be one of: 'dns48', 'dns64', 'master64'")

    if model_name == "dns48":
        model = pretrained.dns48()
    elif model_name == "dns64":
        model = pretrained.dns64()
    else:
        model = pretrained.master64()

    model = model.to(device).eval()
    return model


def meta_denoiser_wav(
    in_wav: AudioPath,
    out_wav: AudioPath,
    model_name: str = "dns64",
    device: str | None = None,
) -> str:
    import torch
    import torchaudio
    from denoiser.dsp import convert_audio

    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = _get_meta_model(model_name=model_name, device=device)

    wav, sr = torchaudio.load(str(in_wav))
    wav = convert_audio(wav, sr, model.sample_rate, model.chin)
    wav = wav.unsqueeze(0).to(device)

    with torch.inference_mode():
        enhanced = model(wav)

    enhanced = enhanced.squeeze(0).cpu()
    torchaudio.save(str(out_wav), enhanced, model.sample_rate)
    return str(out_wav)


def wpe_dereverb_wav(
    in_wav: AudioPath,
    out_wav: AudioPath,
    size: int = 512,
    shift: int = 128,
    taps: int = 10,
    delay: int = 3,
    iterations: int = 3,
) -> str:
    from nara_wpe.wpe import wpe
    from nara_wpe.utils import istft, stft

    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    if not all(isinstance(v, int) and v > 0 for v in [size, shift, taps, delay, iterations]):
        raise ValueError("size, shift, taps, delay, iterations must be positive integers")
    if shift > size:
        warnings.warn("shift > size is unusual for STFT settings.", stacklevel=2)

    y, sr = sf.read(str(in_wav), always_2d=True, dtype="float32")
    if y.shape[0] == 0:
        sf.write(str(out_wav), y, sr)
        return str(out_wav)

    y_ch_first = y.T
    Y = stft(y_ch_first, size=size, shift=shift).transpose(2, 0, 1)
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations)
    z_ch_first = istft(Z.transpose(1, 2, 0), size=size, shift=shift)

    z = np.asarray(z_ch_first.T, dtype=np.float32)
    z = np.clip(z, -1.0, 1.0)
    sf.write(str(out_wav), z, sr)
    return str(out_wav)


def oa_blend(
    noisy_wav_path: AudioPath,
    enhanced_wav_path: AudioPath,
    output_wav_path: AudioPath,
    alpha: float = 0.5,
) -> dict[str, Any]:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1.")

    noisy_wav_path = _to_path(noisy_wav_path)
    enhanced_wav_path = _to_path(enhanced_wav_path)
    output_wav_path = _to_path(output_wav_path)
    _ensure_parent_dir(output_wav_path)

    noisy_audio, sr_noisy = sf.read(str(noisy_wav_path), always_2d=True, dtype="float32")
    enhanced_audio, sr_enhanced = sf.read(str(enhanced_wav_path), always_2d=True, dtype="float32")

    if sr_noisy != sr_enhanced:
        raise ValueError(f"Sample rates do not match: {sr_noisy} vs {sr_enhanced}")

    noisy_audio, enhanced_audio = _match_channels(noisy_audio, enhanced_audio)

    min_len = min(noisy_audio.shape[0], enhanced_audio.shape[0])
    if min_len == 0:
        raise ValueError("One of the inputs is empty.")

    if noisy_audio.shape[0] != enhanced_audio.shape[0]:
        warnings.warn(
            f"Length mismatch ({noisy_audio.shape[0]} vs {enhanced_audio.shape[0]}). Truncating to {min_len}.",
            stacklevel=2,
        )

    noisy_audio = noisy_audio[:min_len]
    enhanced_audio = enhanced_audio[:min_len]

    output_audio = alpha * enhanced_audio + (1.0 - alpha) * noisy_audio

    peak = float(np.max(np.abs(output_audio)))
    if peak > 1.0:
        output_audio = output_audio / peak

    output_audio = output_audio.astype(np.float32, copy=False)
    out_to_write = output_audio[:, 0] if output_audio.shape[1] == 1 else output_audio
    sf.write(str(output_wav_path), out_to_write, sr_noisy)

    return {
        "alpha": float(alpha),
        "sr": int(sr_noisy),
        "num_samples": int(min_len),
        "output_path": str(output_wav_path),
    }


def meta_denoiser_oa_blend(
    in_wav: AudioPath,
    out_wav: AudioPath,
    alpha: float = 0.2,
    model_name: str = "dns64",
    device: str | None = None,
) -> dict[str, Any]:
    """
    1) normalize -> temp
    2) meta_denoiser -> temp
    3) oa_blend(normalized, denoised)
    """
    in_wav = _to_path(in_wav)
    out_wav = _to_path(out_wav)
    _ensure_parent_dir(out_wav)

    with tempfile.TemporaryDirectory(prefix="meta_oa_") as tmpdir:
        tmpdir = Path(tmpdir)
        norm_path = tmpdir / "normalized.wav"
        den_path = tmpdir / "meta_denoised.wav"

        normalize(in_wav, norm_path)
        meta_denoiser_wav(norm_path, den_path, model_name=model_name, device=device)
        result = oa_blend(norm_path, den_path, out_wav, alpha=alpha)

    return result


PIPELINE_FUNCS: dict[str, Callable[[AudioPath, AudioPath], Any]] = {
    "normalization": lambda in_f, out_f: normalize(in_f, out_f),
    "highpass": lambda in_f, out_f: pydub_highpass(in_f, out_f, cutoff_hz=80),
    "spectral_gating_denoise": lambda in_f, out_f: spectral_gating_denoise_wav(in_f, out_f),
    "rnnoise_denoise": lambda in_f, out_f: rnnoise_denoise_wav(in_f, out_f, sample_rate=16000),
    "deepfilternet_denoise": lambda in_f, out_f: deepfilternet_denoise_wav(in_f, out_f),
    "wpe_dereverb": lambda in_f, out_f: wpe_dereverb_wav(in_f, out_f),
    "meta_denoiser": lambda in_f, out_f: meta_denoiser_wav(in_f, out_f, model_name="dns64"),
    "meta_denoiser_oa_blend": lambda in_f, out_f: meta_denoiser_oa_blend(in_f, out_f, alpha=0.2),
}


def process_one_file(input_path: AudioPath, output_path: AudioPath, method: str) -> dict[str, Any]:
    if method not in PIPELINE_FUNCS:
        raise ValueError(f"Unknown method '{method}'. Available methods: {list(PIPELINE_FUNCS)}")

    input_path = _to_path(input_path)
    output_path = _to_path(output_path)

    started_at = time.perf_counter()
    input_duration = get_audio_duration_seconds(input_path)

    metadata: dict[str, Any] = {
        "method": method,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_duration_seconds": input_duration,
        "output_duration_seconds": None,
        "processing_time_seconds": None,
        "status": "success",
        "error": None,
    }

    try:
        _ensure_parent_dir(output_path)
        PIPELINE_FUNCS[method](input_path, output_path)
        metadata["output_duration_seconds"] = get_audio_duration_seconds(output_path)
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        raise
    finally:
        metadata["processing_time_seconds"] = round(time.perf_counter() - started_at, 6)

    return metadata


def process_dataset(
    input_dir: AudioPath,
    output_dir: AudioPath,
    method: str,
    pattern: str = "*.wav",
    overwrite: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    input_dir = _to_path(input_dir)
    output_dir = _to_path(output_dir)

    files = sorted([p for p in input_dir.rglob(pattern) if p.is_file()])
    file_metadata: list[dict[str, Any]] = []

    processed = 0
    skipped = 0
    failed = 0
    started_at = time.perf_counter()

    for src_path in files:
        rel_path = src_path.relative_to(input_dir)
        dst_path = output_dir / rel_path

        if dst_path.exists() and not overwrite:
            skipped += 1
            file_metadata.append(
                {
                    "method": method,
                    "input_path": str(src_path),
                    "output_path": str(dst_path),
                    "input_duration_seconds": get_audio_duration_seconds(src_path),
                    "output_duration_seconds": get_audio_duration_seconds(dst_path),
                    "processing_time_seconds": 0.0,
                    "status": "skipped",
                    "error": None,
                }
            )
            continue

        try:
            metadata = process_one_file(src_path, dst_path, method)
            file_metadata.append(metadata)
            processed += 1
        except Exception as exc:
            failed += 1
            logger.exception("Failed processing %s with %s: %s", src_path, method, exc)
            file_metadata.append(
                {
                    "method": method,
                    "input_path": str(src_path),
                    "output_path": str(dst_path),
                    "input_duration_seconds": get_audio_duration_seconds(src_path),
                    "output_duration_seconds": None,
                    "processing_time_seconds": None,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    total_elapsed = round(time.perf_counter() - started_at, 6)

    summary = {
        "method": method,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total_found": len(files),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "seconds": total_elapsed,
        "n_files": len(files),
        "n_ok": len(files) - failed,
    }

    return summary, file_metadata


def copy_metadata(metadata_src: AudioPath, metadata_dst: AudioPath, overwrite: bool = False) -> None:
    metadata_src = _to_path(metadata_src)
    metadata_dst = _to_path(metadata_dst)

    if not metadata_src.exists():
        logger.warning("Metadata path does not exist: %s", metadata_src)
        return

    if metadata_src.is_file():
        if metadata_dst.exists() and not overwrite:
            return
        _ensure_parent_dir(metadata_dst)
        shutil.copy2(metadata_src, metadata_dst)
        return

    if metadata_src.is_dir():
        if metadata_dst.exists():
            if overwrite:
                shutil.rmtree(metadata_dst)
            else:
                return
        shutil.copytree(metadata_src, metadata_dst)


def save_json(data: Any, output_path: AudioPath) -> None:
    output_path = _to_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")