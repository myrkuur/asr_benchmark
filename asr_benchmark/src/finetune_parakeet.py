from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def save_json(data: Any, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_manifest_records(manifest_path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if manifest_path.suffix == ".json":
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{manifest_path} must contain a JSON list of records.")
        return data

    if manifest_path.suffix == ".jsonl":
        records = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    raise ValueError("Manifest must be .json or .jsonl")


def enrich_manifest_records(
    records: list[dict[str, Any]],
    source_lang: str = "en",
    target_lang: str = "en",
    pnc: str = "False",
) -> list[dict[str, Any]]:
    enriched = []

    for row in records:
        item = dict(row)
        item["source_lang"] = source_lang
        item["target_lang"] = target_lang
        item["pnc"] = pnc
        enriched.append(item)

    return enriched


def write_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return output_path


def prepare_manifest_file(
    input_manifest_path: str | Path,
    output_jsonl_path: str | Path,
    source_lang: str = "en",
    target_lang: str = "en",
    pnc: str = "False",
) -> dict[str, Any]:
    records = load_manifest_records(input_manifest_path)
    enriched_records = enrich_manifest_records(
        records=records,
        source_lang=source_lang,
        target_lang=target_lang,
        pnc=pnc,
    )
    output_path = write_jsonl(enriched_records, output_jsonl_path)

    return {
        "input_manifest_path": str(input_manifest_path),
        "output_jsonl_path": str(output_path),
        "num_records": len(enriched_records),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pnc": pnc,
    }


def build_nemo_finetune_command(
    nemo_script_path: str | Path,
    config_path: str | Path,
    config_name: str,
    init_from_pretrained_model: str,
    train_manifest_path: str | Path,
    validation_manifest_path: str | Path,
    experiment_dir: str | Path,
    train_batch_size: int = 1,
    validation_batch_size: int = 1,
    accumulate_grad_batches: int = 16,
    warmup_ratio: float = 0.1,
    precision: str = "bf16-mixed",
    check_val_every_n_epoch: int = 1,
    max_epochs: int = 7,
    devices: int = 1,
    accelerator: str = "gpu",
    train_num_workers: int = 0,
    validation_num_workers: int = 0,
    train_pin_memory: str = "false",
    validation_pin_memory: str = "false",
    update_tokenizer: str = "false",
) -> list[str]:
    return [
        sys.executable,
        str(nemo_script_path),
        "--config-path",
        str(config_path),
        "--config-name",
        str(config_name),
        f"+init_from_pretrained_model={init_from_pretrained_model}",
        f"model.train_ds.manifest_filepath={train_manifest_path}",
        f"model.validation_ds.manifest_filepath={validation_manifest_path}",
        f"model.tokenizer.update_tokenizer={update_tokenizer}",
        f"model.train_ds.batch_size={train_batch_size}",
        f"model.validation_ds.batch_size={validation_batch_size}",
        f"trainer.accumulate_grad_batches={accumulate_grad_batches}",
        "model.optim.sched.warmup_steps=null",
        f"model.optim.sched.warmup_ratio={warmup_ratio}",
        f"trainer.precision={precision}",
        f"trainer.check_val_every_n_epoch={check_val_every_n_epoch}",
        f"model.train_ds.num_workers={train_num_workers}",
        f"model.validation_ds.num_workers={validation_num_workers}",
        f"model.train_ds.pin_memory={train_pin_memory}",
        f"model.validation_ds.pin_memory={validation_pin_memory}",
        f"trainer.devices={devices}",
        f"trainer.accelerator={accelerator}",
        f"trainer.max_epochs={max_epochs}",
        f"exp_manager.exp_dir={experiment_dir}",
    ]


def run_subprocess(
    command: list[str],
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    logger.info("Running command:\n%s", " ".join(command))
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        env=env,
    )
    return result


def find_latest_nemo_checkpoint(experiment_dir: str | Path) -> Path | None:
    experiment_dir = Path(experiment_dir)
    candidates = sorted(
        experiment_dir.rglob("*.nemo"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def copy_checkpoint_if_found(
    experiment_dir: str | Path,
    output_path: str | Path,
) -> str | None:
    checkpoint_path = find_latest_nemo_checkpoint(experiment_dir)
    if checkpoint_path is None:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_path, output_path)
    return str(output_path)


def run_parakeet_finetuning(
    train_manifest_path: str | Path,
    validation_manifest_path: str | Path,
    nemo_script_path: str | Path,
    config_path: str | Path,
    config_name: str,
    init_from_pretrained_model: str,
    output_dir: str | Path,
    source_lang: str = "en",
    target_lang: str = "en",
    pnc: str = "False",
    train_batch_size: int = 1,
    validation_batch_size: int = 1,
    accumulate_grad_batches: int = 16,
    warmup_ratio: float = 0.1,
    precision: str = "bf16-mixed",
    check_val_every_n_epoch: int = 1,
    max_epochs: int = 7,
    devices: int = 1,
    accelerator: str = "gpu",
    train_num_workers: int = 0,
    validation_num_workers: int = 0,
    train_pin_memory: str = "false",
    validation_pin_memory: str = "false",
    update_tokenizer: str = "false",
    hydra_full_error: str = "1",
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    nemo_script_path = Path(nemo_script_path).resolve()
    config_path = Path(config_path).resolve()
    train_manifest_path = Path(train_manifest_path).resolve()
    validation_manifest_path = Path(validation_manifest_path).resolve()
    manifests_dir = output_dir / "manifests"
    experiment_dir = output_dir / "nemo_experiments"
    artifacts_dir = output_dir / "artifacts"

    manifests_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    prepared_train = prepare_manifest_file(
        input_manifest_path=train_manifest_path,
        output_jsonl_path=manifests_dir / "train.jsonl",
        source_lang=source_lang,
        target_lang=target_lang,
        pnc=pnc,
    )
    prepared_validation = prepare_manifest_file(
        input_manifest_path=validation_manifest_path,
        output_jsonl_path=manifests_dir / "validation.jsonl",
        source_lang=source_lang,
        target_lang=target_lang,
        pnc=pnc,
    )

    command = build_nemo_finetune_command(
        nemo_script_path=nemo_script_path,
        config_path=config_path,
        config_name=config_name,
        init_from_pretrained_model=init_from_pretrained_model,
        train_manifest_path=prepared_train["output_jsonl_path"],
        validation_manifest_path=prepared_validation["output_jsonl_path"],
        experiment_dir=experiment_dir,
        train_batch_size=train_batch_size,
        validation_batch_size=validation_batch_size,
        accumulate_grad_batches=accumulate_grad_batches,
        warmup_ratio=warmup_ratio,
        precision=precision,
        check_val_every_n_epoch=check_val_every_n_epoch,
        max_epochs=max_epochs,
        devices=devices,
        accelerator=accelerator,
        train_num_workers=train_num_workers,
        validation_num_workers=validation_num_workers,
        train_pin_memory=train_pin_memory,
        validation_pin_memory=validation_pin_memory,
        update_tokenizer=update_tokenizer,
    )

    env = dict(os.environ)
    env["HYDRA_FULL_ERROR"] = hydra_full_error

    started_at = datetime.utcnow().isoformat() + "Z"
    result = run_subprocess(command, env=env)
    finished_at = datetime.utcnow().isoformat() + "Z"

    stdout_log_path = output_dir / "train_stdout.log"
    stderr_log_path = output_dir / "train_stderr.log"
    stdout_log_path.write_text(result.stdout, encoding="utf-8")
    stderr_log_path.write_text(result.stderr, encoding="utf-8")

    if result.returncode != 0:
        raise RuntimeError(
            f"NeMo fine-tuning failed with exit code {result.returncode}. "
            f"See {stderr_log_path} and {stdout_log_path}"
        )

    copied_checkpoint = copy_checkpoint_if_found(
        experiment_dir=experiment_dir,
        output_path=artifacts_dir / "finetuned_model.nemo",
    )

    summary = {
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "init_from_pretrained_model": init_from_pretrained_model,
        "nemo_script_path": str(nemo_script_path),
        "config_path": str(config_path),
        "config_name": config_name,
        "output_dir": str(output_dir),
        "experiment_dir": str(experiment_dir),
        "prepared_train_manifest": prepared_train,
        "prepared_validation_manifest": prepared_validation,
        "training_settings": {
            "train_batch_size": train_batch_size,
            "validation_batch_size": validation_batch_size,
            "accumulate_grad_batches": accumulate_grad_batches,
            "warmup_ratio": warmup_ratio,
            "precision": precision,
            "check_val_every_n_epoch": check_val_every_n_epoch,
            "max_epochs": max_epochs,
            "devices": devices,
            "accelerator": accelerator,
            "train_num_workers": train_num_workers,
            "validation_num_workers": validation_num_workers,
            "train_pin_memory": train_pin_memory,
            "validation_pin_memory": validation_pin_memory,
            "update_tokenizer": update_tokenizer,
        },
        "command": command,
        "copied_checkpoint_path": copied_checkpoint,
        "stdout_log_path": str(stdout_log_path),
        "stderr_log_path": str(stderr_log_path),
    }

    save_json(summary, output_dir / "training_summary.json")
    return summary