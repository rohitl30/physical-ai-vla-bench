"""Pydantic schemas and YAML registry loaders for VLA models and target hardware."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Precision = Literal["fp32", "fp16", "bf16", "int8", "int4"]
ActionHeadType = Literal["discrete_ar", "diffusion", "flow_matching"]

PRECISION_BYTES_PER_PARAM: dict[Precision, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5625,  # 4-bit weight + group-wise scale/zero-point overhead (~4.5 bits/param)
}

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_PATH = DEFAULT_REPO_ROOT / "configs" / "models.yaml"
DEFAULT_HARDWARE_PATH = DEFAULT_REPO_ROOT / "configs" / "hardware.yaml"


class ModelSpec(BaseModel):
    """Published architectural specification for a Vision-Language-Action (VLA) model."""

    id: str
    display_name: str
    hf_repo: str
    organization: str
    license: str
    gated: bool = False
    gated_note: str | None = None
    total_params_b: float = Field(gt=0)
    backbone_params_b: float = Field(gt=0)
    action_head_params_b: float = Field(gt=0)
    external_frozen_encoder_params_b: float = Field(default=0.0, ge=0)
    external_frozen_encoder_note: str | None = None
    backbone_architecture: str
    vision_encoder: str
    action_head_type: ActionHeadType
    action_head_name: str
    default_denoising_steps: int = Field(ge=1)
    action_horizon: int = Field(ge=1)
    default_action_dim: int = Field(ge=1)
    max_action_dim: int = Field(ge=1)
    supports_async_chunking: bool
    native_precision: Precision
    kv_cache_layers: int = Field(ge=1)
    kv_cache_hidden_dim: int = Field(ge=1)
    typical_vision_tokens: int = Field(ge=1)
    typical_text_tokens: int = Field(ge=1)
    activation_multiplier_bytes: int = Field(default=18, ge=4)
    source_urls: list[str] = Field(default_factory=list)
    notes: str = ""

    @property
    def resident_params_b(self) -> float:
        """Worst-case resident parameter count including optional external encoders (e.g., T5)."""
        return self.total_params_b + self.external_frozen_encoder_params_b


class HardwareSpec(BaseModel):
    """Edge or cloud accelerator specification derived from vendor datasheets."""

    id: str
    display_name: str
    tier: str
    memory_gb: float = Field(gt=0)
    os_reserved_gb: float = Field(default=0.0, ge=0)
    memory_type: str
    bandwidth_gbs: float = Field(gt=0)
    peak_fp16_tflops: float = Field(gt=0)
    peak_int8_tops_dense: float = Field(gt=0)
    supports_bf16_tensor_core: bool = False
    supports_fp16_tensor_core: bool = False
    supports_int8_trt: bool = False
    supports_bnb_int4: bool = False
    notes: str = ""

    @property
    def usable_memory_gb(self) -> float:
        """Estimated memory available for model weights, KV cache, and activations."""
        return max(0.0, self.memory_gb - self.os_reserved_gb)


class ModelRegistry(BaseModel):
    models: list[ModelSpec]

    def get(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        known = ", ".join(m.id for m in self.models)
        raise KeyError(f"Unknown model_id {model_id!r}. Known: {known}")


class HardwareRegistry(BaseModel):
    hardware: list[HardwareSpec]

    def get(self, hardware_id: str) -> HardwareSpec:
        for h in self.hardware:
            if h.id == hardware_id:
                return h
        known = ", ".join(h.id for h in self.hardware)
        raise KeyError(f"Unknown hardware_id {hardware_id!r}. Known: {known}")


def load_models(path: Path = DEFAULT_MODELS_PATH) -> ModelRegistry:
    with Path(path).open("r", encoding="utf-8") as f:
        return ModelRegistry.model_validate(yaml.safe_load(f))


def load_hardware(path: Path = DEFAULT_HARDWARE_PATH) -> HardwareRegistry:
    with Path(path).open("r", encoding="utf-8") as f:
        return HardwareRegistry.model_validate(yaml.safe_load(f))
