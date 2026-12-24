from vla_bench.feasibility import (
    build_feasibility_matrix,
    estimate_weights_gb,
    evaluate_edge_fit,
)
from vla_bench.specs import load_hardware, load_models


def test_weight_memory_scales_with_precision() -> None:
    smolvla = load_models().get("smolvla-base")
    fp32 = estimate_weights_gb(smolvla, "fp32")
    fp16 = estimate_weights_gb(smolvla, "fp16")
    int8 = estimate_weights_gb(smolvla, "int8")
    int4 = estimate_weights_gb(smolvla, "int4")
    assert fp32 > fp16 > int8 > int4 > 0.0
    assert abs(fp32 / fp16 - 2.0) < 1e-4
    assert abs(fp16 / int8 - 2.0) < 1e-4


def test_edge_fit_realistic_statuses_and_flags() -> None:
    models = load_models()
    hw = load_hardware()

    # OpenVLA-7B FP16 must OOM on Jetson Orin Nano 8GB and T4 16GB (usable ~14.5 GB)
    nano_fit = evaluate_edge_fit(models.get("openvla-7b"), hw.get("jetson_orin_nano_8gb"), "fp16")
    assert nano_fit.evidence_type == "analytical_estimate"
    assert nano_fit.fit_status == "OOM"
    assert "EDGE_BANDWIDTH_CONSTRAINED" in nano_fit.compatibility_flags

    t4_openvla_bf16 = evaluate_edge_fit(models.get("openvla-7b"), hw.get("nvidia_t4_16gb"), "bf16")
    assert t4_openvla_bf16.fit_status == "OOM"
    assert "NO_NATIVE_BF16_TENSOR_CORES" in t4_openvla_bf16.compatibility_flags

    # OpenVLA-7B BF16 fits comfortably on A100 80GB
    a100_fit = evaluate_edge_fit(models.get("openvla-7b"), hw.get("nvidia_a100_80gb"), "bf16")
    assert a100_fit.fit_status == "FIT"
    assert a100_fit.headroom_gb > 50.0

    # SmolVLA FP16 fits on Jetson Orin Nano 8GB
    smolvla_nano = evaluate_edge_fit(
        models.get("smolvla-base"), hw.get("jetson_orin_nano_8gb"), "fp16"
    )
    assert smolvla_nano.fit_status == "FIT"

    # GR00T-N1.7-3B carries gated backbone flag and Jetson Nano INT4 bnb warning
    groot_nano_int4 = evaluate_edge_fit(
        models.get("groot-n1.7-3b"), hw.get("jetson_orin_nano_8gb"), "int4"
    )
    assert groot_nano_int4.gated is True
    assert "GATED_BACKBONE_HF_TOKEN_REQUIRED" in groot_nano_int4.compatibility_flags
    assert "NO_PREBUILT_BNB_INT4_USE_TRT_OR_AWQ" in groot_nano_int4.compatibility_flags


def test_build_feasibility_matrix_dimensions() -> None:
    models = load_models().models
    hw = [h for h in load_hardware().hardware if h.tier != "dev_cpu"]
    matrix = build_feasibility_matrix(models, hw, precisions=("fp16", "int8", "int4"))
    assert len(matrix) == len(models) * len(hw) * 3
