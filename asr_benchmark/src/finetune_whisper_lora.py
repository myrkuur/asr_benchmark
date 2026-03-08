from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import librosa
import pandas as pd
import torch
from datasets import DatasetDict, load_dataset
from peft import LoraConfig, PeftConfig, PeftModel, PeftType, TaskType
from sklearn.model_selection import train_test_split
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

logger = logging.getLogger(__name__)


def save_json(data: Any, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def prepare_splits_from_metadata(
    metadata_csv: str | Path,
    audio_dir: str | Path,
    output_dir: str | Path,
    train_size: float = 0.6,
    valid_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Path]:
    metadata_csv = Path(metadata_csv)
    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if abs(train_size + valid_size + test_size - 1.0) > 1e-8:
        raise ValueError("train_size + valid_size + test_size must equal 1.0")

    df = pd.read_csv(metadata_csv)
    required_cols = {"file_name", "transcript"}
    if not required_cols.issubset(df.columns):
        raise ValueError("metadata.csv must contain columns: file_name, transcript")

    df = df.copy()
    df["path"] = df["file_name"].map(lambda x: str((audio_dir / str(x)).resolve()))
    df["text"] = df["transcript"].astype(str)
    df = df[["path", "text"]]

    before_count = len(df)
    df = df[df["path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    removed_count = before_count - len(df)
    if removed_count > 0:
        logger.warning("Dropped %d rows because audio files were missing.", removed_count)

    if len(df) == 0:
        raise ValueError("No valid audio files found after filtering missing paths.")

    train_df, tmp_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        random_state=random_state,
    )

    relative_test_size = test_size / (valid_size + test_size)
    valid_df, test_df = train_test_split(
        tmp_df,
        test_size=relative_test_size,
        random_state=random_state,
    )

    train_csv = output_dir / "train.csv"
    valid_csv = output_dir / "valid.csv"
    test_csv = output_dir / "test.csv"

    train_df.to_csv(train_csv, index=False)
    valid_df.to_csv(valid_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    return {
        "train": train_csv,
        "validation": valid_csv,
        "test": test_csv,
    }


def load_whisper_processor_and_model(
    model_id: str,
    language: str,
    task: str,
) -> tuple[WhisperProcessor, WhisperForConditionalGeneration]:
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)

    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=language,
        task=task,
    )
    model.config.use_cache = False

    return processor, model


def load_and_prepare_datasets(
    train_csv: str | Path,
    valid_csv: str | Path,
    processor: WhisperProcessor,
    sample_rate: int = 16000,
    max_input_length: float = 30.0,
) -> DatasetDict:
    raw = load_dataset(
        "csv",
        data_files={
            "train": str(train_csv),
            "validation": str(valid_csv),
        },
    )

    def validate_example(example: dict[str, Any]) -> bool:
        path = str(example["path"]).strip()
        return len(path) > 0 and Path(path).exists()

    raw["train"] = raw["train"].filter(validate_example)
    raw["validation"] = raw["validation"].filter(validate_example)

    def prepare_dataset(example: dict[str, Any]) -> dict[str, Any]:
        audio_array, sr = librosa.load(
            str(example["path"]),
            sr=sample_rate,
            mono=True,
        )

        example = processor(
            audio=audio_array,
            sampling_rate=sr,
            text=example["text"],
        )

        example["input_length"] = len(audio_array) / sr
        return example

    processed = raw.map(
        prepare_dataset,
        remove_columns=raw.column_names["train"],
        num_proc=1,
    )

    def is_audio_in_length_range(length: float) -> bool:
        return length < max_input_length

    processed["train"] = processed["train"].filter(
        is_audio_in_length_range,
        input_columns=["input_length"],
    )

    processed["validation"] = processed["validation"].filter(
        is_audio_in_length_range,
        input_columns=["input_length"],
    )

    return processed


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [
            {"input_features": feature["input_features"][0]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        # batch["input_features"] = batch["input_features"].to(torch.float16)

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1),
            -100,
        )

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


class WhisperTuner(PeftModel):
    def __init__(
        self,
        model: torch.nn.Module,
        peft_config: PeftConfig,
        adapter_name: str = "default",
    ) -> None:
        super().__init__(model, peft_config, adapter_name)
        self.base_model_prepare_inputs_for_generation = self.base_model.prepare_inputs_for_generation
        self.base_model_prepare_encoder_decoder_kwargs_for_generation = (
            self.base_model._prepare_encoder_decoder_kwargs_for_generation
        )

    def forward(
        self,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        decoder_inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        task_ids=None,
        **kwargs,
    ):
        peft_config = self.active_peft_config

        if not peft_config.is_prompt_learning:
            if peft_config.peft_type == PeftType.POLY:
                kwargs["task_ids"] = task_ids

            with self._enable_peft_forward_hooks(**kwargs):
                kwargs = {
                    k: v for k, v in kwargs.items()
                    if k not in self.special_peft_forward_args
                }
                return self.base_model(
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                    decoder_inputs_embeds=decoder_inputs_embeds,
                    labels=labels,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    **kwargs,
                )

        raise NotImplementedError("Prompt learning is not implemented for WhisperTuner.")

    def generate(self, **kwargs):
        peft_config = self.active_peft_config
        self.base_model.prepare_inputs_for_generation = self.prepare_inputs_for_generation
        self.base_model._prepare_encoder_decoder_kwargs_for_generation = (
            self._prepare_encoder_decoder_kwargs_for_generation
        )

        try:
            if not peft_config.is_prompt_learning:
                with self._enable_peft_forward_hooks(**kwargs):
                    kwargs = {
                        k: v for k, v in kwargs.items()
                        if k not in self.special_peft_forward_args
                    }
                    outputs = self.base_model.generate(**kwargs)
            else:
                raise NotImplementedError("Prompt learning is not implemented for WhisperTuner.")
        finally:
            self.base_model.prepare_inputs_for_generation = (
                self.base_model_prepare_inputs_for_generation
            )
            self.base_model._prepare_encoder_decoder_kwargs_for_generation = (
                self.base_model_prepare_encoder_decoder_kwargs_for_generation
            )

        return outputs

    def prepare_inputs_for_generation(self, *args, task_ids: torch.Tensor = None, **kwargs):
        peft_config = self.active_peft_config
        model_kwargs = self.base_model_prepare_inputs_for_generation(*args, **kwargs)

        if peft_config.peft_type == PeftType.POLY:
            model_kwargs["task_ids"] = task_ids

        if (
            model_kwargs.get("past_key_values", None) is None
            and peft_config.peft_type == PeftType.PREFIX_TUNING
        ):
            batch_size = model_kwargs["decoder_input_ids"].shape[0]
            past_key_values = self.get_prompt(batch_size)
            model_kwargs["past_key_values"] = past_key_values

        return model_kwargs


def apply_lora(model: WhisperForConditionalGeneration) -> WhisperForConditionalGeneration:
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=["q_proj", "v_proj"],
    )
    model = WhisperTuner(model, lora_config)
    model.print_trainable_parameters()
    model.config.use_cache = False
    return model


def build_compute_metrics_fn(processor: WhisperProcessor):
    metric = evaluate.load("wer")
    normalizer = BasicTextNormalizer()

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        wer_ortho = 100 * metric.compute(predictions=pred_str, references=label_str)

        pred_str_norm = [normalizer(pred) for pred in pred_str]
        label_str_norm = [normalizer(label) for label in label_str]

        pred_str_norm = [
            pred_str_norm[i]
            for i in range(len(pred_str_norm))
            if len(label_str_norm[i]) > 0
        ]
        label_str_norm = [
            label_str_norm[i]
            for i in range(len(label_str_norm))
            if len(label_str_norm[i]) > 0
        ]

        wer = 100 * metric.compute(
            predictions=pred_str_norm,
            references=label_str_norm,
        )

        return {"wer_ortho": wer_ortho, "wer": wer}

    return compute_metrics


def build_training_args(output_dir: str | Path) -> Seq2SeqTrainingArguments:
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=16,
        learning_rate=1e-5,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        gradient_checkpointing=True,
        fp16=True,
        num_train_epochs=10,
        fp16_full_eval=False,
        eval_strategy="steps",
        per_device_eval_batch_size=16,
        predict_with_generate=True,
        generation_max_length=128,
        save_steps=50,
        eval_steps=25,
        logging_steps=2,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
    )


def create_trainer(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    processed_datasets: DatasetDict,
    output_dir: str | Path,
) -> Seq2SeqTrainer:
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    compute_metrics = build_compute_metrics_fn(processor)
    training_args = build_training_args(output_dir)

    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=processed_datasets["train"],
        eval_dataset=processed_datasets["validation"],
        data_collator=data_collator,
        processing_class=processor,
        compute_metrics=compute_metrics,
    )


def save_lora_artifacts(
    trainer: Seq2SeqTrainer,
    processor: WhisperProcessor,
    output_dir: str | Path,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    adapters_dir = output_dir / "lora_adapters"

    trainer.model.save_pretrained(adapters_dir)
    processor.save_pretrained(output_dir)

    return {
        "adapters_dir": str(adapters_dir),
        "processor_dir": str(output_dir),
    }


def run_whisper_lora_finetuning(
    metadata_csv: str | Path,
    audio_dir: str | Path,
    model_id: str,
    language: str,
    task: str,
    sample_rate: int,
    splits_dir: str | Path,
    output_dir: str | Path,
    max_input_length: float = 30.0,
    train_size: float = 0.6,
    valid_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    trainer_output_dir = output_dir / "trainer_output"

    split_paths = prepare_splits_from_metadata(
        metadata_csv=metadata_csv,
        audio_dir=audio_dir,
        output_dir=splits_dir,
        train_size=train_size,
        valid_size=valid_size,
        test_size=test_size,
        random_state=random_state,
    )

    processor, model = load_whisper_processor_and_model(
        model_id=model_id,
        language=language,
        task=task,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    processed_datasets = load_and_prepare_datasets(
        train_csv=split_paths["train"],
        valid_csv=split_paths["validation"],
        processor=processor,
        sample_rate=sample_rate,
        max_input_length=max_input_length,
    )

    if len(processed_datasets["train"]) == 0:
        raise ValueError("Training dataset is empty after preprocessing/filtering.")
    if len(processed_datasets["validation"]) == 0:
        raise ValueError("Validation dataset is empty after preprocessing/filtering.")

    model = apply_lora(model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    trainer = create_trainer(
        model=model,
        processor=processor,
        processed_datasets=processed_datasets,
        output_dir=trainer_output_dir,
    )

    train_result = trainer.train()

    artifact_paths = save_lora_artifacts(
        trainer=trainer,
        processor=processor,
        output_dir=output_dir,
    )

    summary = {
        "model_id": model_id,
        "language": language,
        "task": task,
        "sample_rate": sample_rate,
        "max_input_length": max_input_length,
        "splits": {k: str(v) for k, v in split_paths.items()},
        "train_samples": len(processed_datasets["train"]),
        "validation_samples": len(processed_datasets["validation"]),
        "trainer_output_dir": str(trainer_output_dir),
        "artifacts": artifact_paths,
        "train_result_metrics": train_result.metrics,
    }

    save_json(summary, output_dir / "training_summary.json")
    return summary