"""Shared training constants and helpers (LoRA config, YAML overrides, version-tolerant config building)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

from src.utils.io import load_yaml, write_json

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SFT_ADAPTER_DIR = "./checkpoints/qwen-gsm8k-sft"
SFT_MERGED_DIR = "./checkpoints/qwen-gsm8k-sft-merged"
GRPO_OUTPUT_DIR = "./checkpoints/qwen-gsm8k-grpo"
MODEL_CONFIG_PATH = "configs/model_config.yaml"
WANDB_PROJECT = "gsm8k-llm-posttraining"

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_DEFAULTS: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": LORA_TARGET_MODULES,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

# Applied to both SFTConfig and GRPOConfig: MPS-safe dataloading, fp16 off by default.
MPS_SAFE_TRAINER_DEFAULTS: dict[str, Any] = {
    "fp16": False,
    "dataloader_num_workers": 0,
    "dataloader_pin_memory": False,
}


def build_lora_config(overrides: dict[str, Any] | None = None):
    from peft import LoraConfig

    return LoraConfig(**{**LORA_DEFAULTS, **(overrides or {})})


def load_stage_overrides(
    config_path: str | Path | None, model_config_path: str | Path | None = MODEL_CONFIG_PATH
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(training_overrides, lora_overrides)`.

    LoRA settings layer as: code defaults < `lora:` in configs/model_config.yaml < `lora:` in the stage YAML.
    Missing files are treated as empty.
    """
    cfg = load_yaml(config_path)
    shared_lora = load_yaml(model_config_path).get("lora") or {}
    return dict(cfg.get("training") or {}), {**shared_lora, **(cfg.get("lora") or {})}


def split_supported_kwargs(config_cls: type, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split kwargs into those accepted by a (TRL/transformers) dataclass config and those it lacks."""
    fields = {f.name for f in dataclasses.fields(config_cls)}
    supported = {k: v for k, v in kwargs.items() if k in fields}
    dropped = {k: v for k, v in kwargs.items() if k not in fields}
    return supported, dropped


def build_trainer_config(config_cls: type, kwargs: dict[str, Any]):
    supported, dropped = split_supported_kwargs(config_cls, kwargs)
    if dropped:
        print(
            f"[config] {config_cls.__name__} in this TRL version does not accept {sorted(dropped)}; "
            "these are enforced by the script instead or ignored."
        )
    return config_cls(**supported), dropped


def configure_reporting(kwargs: dict[str, Any]) -> None:
    report_to = kwargs.get("report_to")
    if report_to == "wandb" or (isinstance(report_to, list) and "wandb" in report_to):
        os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)


def log_history_tail(log_history: list[dict[str, Any]], n: int = 5) -> list[dict[str, Any]]:
    return log_history[-n:] if log_history else []


def write_run_summary(path: str | Path, summary: dict[str, Any]) -> None:
    write_json(summary, path)
    print(f"[summary] wrote {path}")
