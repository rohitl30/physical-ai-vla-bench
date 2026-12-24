from vla_bench.control_loop import (
    run_control_loop_sweep,
    run_live_threaded_queue_check,
    simulate_control_loop,
)


def test_async_beats_sync_at_high_inference_latency() -> None:
    sync_res = simulate_control_loop(
        mode="sync",
        inference_latency_ms=400.0,
        control_rate_hz=50.0,
        chunk_horizon=50,
        total_actions=200,
    )
    async_res = simulate_control_loop(
        mode="async",
        inference_latency_ms=400.0,
        control_rate_hz=50.0,
        chunk_horizon=50,
        trigger_threshold_g=0.7,
        total_actions=200,
    )
    assert async_res.wall_time_s < sync_res.wall_time_s
    assert async_res.effective_hz > sync_res.effective_hz
    assert async_res.stall_pct < sync_res.stall_pct
    assert async_res.overlap_utilization_pct > 50.0
    assert async_res.mean_staleness_ms >= 0.0


def test_control_loop_sweep_populates_speedup() -> None:
    sweep = run_control_loop_sweep(
        latencies_ms=(50.0, 200.0),
        chunk_horizon=50,
        async_thresholds=(0.5, 0.7),
        total_actions=150,
    )
    assert len(sweep) == 6
    async_200 = [r for r in sweep if r.mode == "async" and r.inference_latency_ms == 200.0]
    assert all(r.speedup_vs_sync > 1.0 for r in async_200)


def test_live_threaded_queue_check_runs_faster_async() -> None:
    results = run_live_threaded_queue_check(
        chunk_horizon=8,
        total_actions=24,
        servo_sleep_s=0.002,
        inference_sleep_s=0.012,
        trigger_threshold_g=0.6,
    )
    assert len(results) == 2
    sync_r, async_r = results
    assert sync_r.mode == "sync"
    assert async_r.mode == "async"
    assert async_r.wall_time_ms < sync_r.wall_time_ms
    assert async_r.speedup_vs_sync > 1.0
