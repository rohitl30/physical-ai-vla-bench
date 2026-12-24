"""Analytical edge memory feasibility, bandwidth roofline, and precision matrix.

Every metric produced by this module is explicitly tagged `evidence_type="analytical_estimate"`.
No GPU/Jetson latency claims are fabricated as measured values.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from vla_bench.specs import (
    PRECISION_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
)

FitStatus = Literal["FIT", "TIGHT", "OOM"]
PRECISION_ORDER: tuple[Precision, ...] = ("fp32", "fp16", "bf16", "int8", "int4")

BYTES_PER_GIB = 1024.0**3
CUDA_RUNTIME_OVERHEAD_GB = 0.35


class EdgeFitEstimate(BaseModel):
    """Single (model, hardware, precision) analytical memory and compatibility estimate."""

    evidence_type: Literal["analytical_estimate"] = "analytical_estimate"
    model_id: str
    model_name: str
    hardware_id: str
    hardware_name: str
    precision: Precision
    include_external_encoder: bool
    batch_size: int
    total_params_b: float
    weights_gb: float
    kv_cache_gb: float
    activation_gb: float
    runtime_overhead_gb: float
    total_required_gb: float
    device_memory_gb: float
    usable_memory_gb: float
    headroom_gb: float
    utilization_pct: float
    fit_status: FitStatus
    weight_bandwidth_floor_ms: float
    theoretical_max_hz_bw_only: float
    gated: bool
    compatibility_flags: list[str]
    notes: str


def estimate_weights_gb(
    model: ModelSpec,
    precision: Precision,
    include_external_encoder: bool = True,
) -> float:
    """Compute exact analytical weight footprint in GiB."""
    params_b = model.resident_params_b if include_external_encoder else model.total_params_b
    bytes_per_param = PRECISION_BYTES_PER_PARAM[precision]
    return (params_b * 1e9 * bytes_per_param) / BYTES_PER_GIB


def estimate_kv_cache_gb(
    model: ModelSpec,
    precision: Precision,
    batch_size: int = 1,
) -> float:
    """Analytical KV-cache footprint for multimodal tokens + generated action tokens.

    Assumes FP16/BF16 KV cache (2 bytes) for quantized weights and FP32 (4 bytes) for FP32.
    """
    kv_bytes = 4.0 if precision == "fp32" else 2.0
    seq_len = (
        model.typical_vision_tokens
        + model.typical_text_tokens
        + (model.default_action_dim if model.action_head_type == "discrete_ar" else 0)
    )
    total_bytes = (
        2.0 * model.kv_cache_layers * model.kv_cache_hidden_dim * seq_len * batch_size * kv_bytes
    )
    return total_bytes / BYTES_PER_GIB


def estimate_activation_gb(
    model: ModelSpec,
    precision: Precision,
    batch_size: int = 1,
) -> float:
    """Analytical vision-token + transformer peak activation buffer in GiB."""
    seq_len = model.typical_vision_tokens + model.typical_text_tokens + model.action_horizon
    precision_scale = 2.0 if precision == "fp32" else 1.0
    # Scaled by hidden width, sequence length, and architecture activation factor.
    bytes_needed = (
        batch_size
        * seq_len
        * model.kv_cache_hidden_dim
        * model.activation_multiplier_bytes
        * precision_scale
        * 1.5
    )
    # Add modest vision encoder patch workspace buffer for large dual/ViT encoders.
    vision_workspace_bytes = 128 * 1024**2 if model.total_params_b >= 2.0 else 48 * 1024**2
    return (bytes_needed + vision_workspace_bytes * batch_size) / BYTES_PER_GIB


def evaluate_edge_fit(
    model: ModelSpec,
    hardware: HardwareSpec,
    precision: Precision,
    batch_size: int = 1,
    include_external_encoder: bool = True,
) -> EdgeFitEstimate:
    """Evaluate whether a VLA model fits in target hardware memory at a given precision."""
    weights_gb = estimate_weights_gb(model, precision, include_external_encoder)
    kv_cache_gb = estimate_kv_cache_gb(model, precision, batch_size)
    activation_gb = estimate_activation_gb(model, precision, batch_size)
    runtime_overhead_gb = 0.0 if hardware.tier == "dev_cpu" else CUDA_RUNTIME_OVERHEAD_GB
    total_required_gb = weights_gb + kv_cache_gb + activation_gb + runtime_overhead_gb

    usable_gb = hardware.usable_memory_gb
    headroom_gb = usable_gb - total_required_gb
    utilization_pct = (total_required_gb / usable_gb * 100.0) if usable_gb > 0 else 999.0

    if total_required_gb > usable_gb:
        fit_status: FitStatus = "OOM"
    elif utilization_pct >= 80.0:
        fit_status = "TIGHT"
    else:
        fit_status = "FIT"

    # Memory-bandwidth lower bound for a single weight-read pass (ignores kernel launch & compute).
    # For iterative heads, effective read cost can be lower if action expert weights only are re-read.
    weight_bytes_gb_dec = weights_gb * (BYTES_PER_GIB / 1e9)
    bw_floor_ms = (weight_bytes_gb_dec / hardware.bandwidth_gbs) * 1000.0
    max_hz = (1000.0 / bw_floor_ms) if bw_floor_ms > 0 else 0.0

    flags: list[str] = []
    if model.gated:
        flags.append("GATED_BACKBONE_HF_TOKEN_REQUIRED")
    if precision == "bf16" and not hardware.supports_bf16_tensor_core:
        flags.append("NO_NATIVE_BF16_TENSOR_CORES")
    if precision == "int4" and not hardware.supports_bnb_int4:
        flags.append("NO_PREBUILT_BNB_INT4_USE_TRT_OR_AWQ")
    if precision == "int8" and hardware.tier.startswith("edge") and hardware.supports_int8_trt:
        flags.append("RECOMMEND_TENSORRT_INT8")
    if hardware.tier == "edge_low_power" and model.total_params_b >= 2.0:
        flags.append("EDGE_BANDWIDTH_CONSTRAINED")
    if model.external_frozen_encoder_params_b > 0 and include_external_encoder:
        flags.append("INCLUDES_EXTERNAL_T5_ENCODER")

    params_b = model.resident_params_b if include_external_encoder else model.total_params_b
    notes_parts = [model.notes] if model.notes else []
    if model.gated_note:
        notes_parts.append(model.gated_note)
    notes_parts.append(
        "BW floor assumes 1 full weight read per inference (analytical lower bound; real latency is higher)."
    )

    return EdgeFitEstimate(
        model_id=model.id,
        model_name=model.display_name,
        hardware_id=hardware.id,
        hardware_name=hardware.display_name,
        precision=precision,
        include_external_encoder=include_external_encoder,
        batch_size=batch_size,
        total_params_b=round(params_b, 4),
        weights_gb=round(weights_gb, 3),
        kv_cache_gb=round(kv_cache_gb, 4),
        activation_gb=round(activation_gb, 3),
        runtime_overhead_gb=round(runtime_overhead_gb, 3),
        total_required_gb=round(total_required_gb, 3),
        device_memory_gb=hardware.memory_gb,
        usable_memory_gb=round(usable_gb, 2),
        headroom_gb=round(headroom_gb, 3),
        utilization_pct=round(utilization_pct, 1),
        fit_status=fit_status,
        weight_bandwidth_floor_ms=round(bw_floor_ms, 2),
        theoretical_max_hz_bw_only=round(max_hz, 1),
        gated=model.gated,
        compatibility_flags=flags,
        notes=" ".join(notes_parts),
    )


def build_feasibility_matrix(
    models: list[ModelSpec],
    hardware_list: list[HardwareSpec],
    precisions: tuple[Precision, ...] = ("fp16", "bf16", "int8", "int4"),
    include_external_encoder: bool = True,
) -> list[EdgeFitEstimate]:
    """Compute the full analytical edge-fit matrix across models, devices, and precisions."""
    results: list[EdgeFitEstimate] = []
    for model in models:
        for hw in hardware_list:
            for prec in precisions:
                results.append(
                    evaluate_edge_fit(
                        model=model,
                        hardware=hw,
                        precision=prec,
                        include_external_encoder=include_external_encoder,
                    )
                )
    return results
