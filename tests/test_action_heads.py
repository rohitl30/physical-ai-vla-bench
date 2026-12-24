import numpy as np

from vla_bench.action_heads import (
    _dequantize_256,
    _quantize_256,
    build_synthetic_dataset,
    compute_jerk,
    run_action_head_suite,
)


def test_synthetic_dataset_and_jerk() -> None:
    ds = build_synthetic_dataset(horizon=16, action_dim=7, n_train=64, n_eval=16, seed=123)
    assert ds.actions_train.shape == (64, 16, 7)
    assert ds.actions_eval.shape == (16, 16, 7)
    assert np.all(np.abs(ds.actions_eval) <= 1.0)
    assert compute_jerk(ds.actions_eval) > 0.0

    # Constant trajectory has zero jerk
    flat = np.ones((4, 10, 7), dtype=np.float32) * 0.25
    assert compute_jerk(flat) == 0.0


def test_256_bin_quantization_roundtrip_error_bounds() -> None:
    rng = np.random.default_rng(9)
    x = rng.uniform(-1.0, 1.0, size=(5000,)).astype(np.float32)
    x_hat = _dequantize_256(_quantize_256(x))
    max_err = float(np.max(np.abs(x - x_hat)))
    assert max_err <= (1.0 / 255.0) + 1e-6


def test_run_action_head_suite_produces_measured_results() -> None:
    results = run_action_head_suite(
        horizon=8,
        action_dim=7,
        hidden_dim=32,
        n_train=48,
        n_eval=12,
        diffusion_steps=(10, 20),
        flow_steps=(4, 10),
        seed=7,
    )
    assert len(results) == 5
    by_id = {r.head_id: r for r in results}
    assert "discrete_256bin_ar" in by_id
    assert "ddim_diffusion_k10" in by_id
    assert "flow_matching_k4" in by_id

    for r in results:
        assert r.evidence_type == "measured"
        assert r.mean_latency_ms > 0.0
        assert r.p95_latency_ms >= r.mean_latency_ms
        assert r.effective_hz > 0.0
        assert r.peak_memory_kb > 0.0
        assert r.mse >= 0.0
        assert r.mae >= 0.0
        assert r.jerk_ratio > 0.0

    assert by_id["discrete_256bin_ar"].theoretical_quant_mse_floor is not None
    # More flow-matching steps must not be faster than fewer steps at identical hidden_dim
    assert (
        by_id["flow_matching_k10"].mean_latency_ms
        >= by_id["flow_matching_k4"].mean_latency_ms * 0.9
    )
