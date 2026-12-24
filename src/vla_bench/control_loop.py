"""Sync vs. Async action-chunk control-loop simulator and threaded queue check.

Models SmolVLA/LeRobot-style asynchronous chunk inference where a PolicyServer
computes a new chunk of horizon H while the RobotClient pops actions from a local
queue whenever remaining queue fraction drops below threshold g.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Literal

from pydantic import BaseModel

ControlMode = Literal["sync", "async"]


class ControlLoopResult(BaseModel):
    """Result for a single (mode, inference_latency, trigger_threshold) simulation."""

    evidence_type: Literal["measured"] = "measured"
    benchmark_scope: Literal["control_loop_discrete_event_sim"] = "control_loop_discrete_event_sim"
    mode: ControlMode
    inference_latency_ms: float
    control_rate_hz: float
    chunk_horizon: int
    trigger_threshold_g: float
    total_actions: int
    wall_time_s: float
    effective_hz: float
    stall_ticks: int
    stall_pct: float
    mean_staleness_ms: float
    overlap_utilization_pct: float
    speedup_vs_sync: float = 1.0


class ThreadedQueueCheckResult(BaseModel):
    """Live wall-clock verification of a producer-consumer async chunk queue on CPU threads."""

    evidence_type: Literal["measured"] = "measured"
    benchmark_scope: Literal["live_threaded_queue_check"] = "live_threaded_queue_check"
    mode: ControlMode
    total_actions: int
    wall_time_ms: float
    effective_hz: float
    stall_count: int
    speedup_vs_sync: float = 1.0


def simulate_control_loop(
    mode: ControlMode,
    inference_latency_ms: float,
    control_rate_hz: float = 50.0,
    chunk_horizon: int = 50,
    trigger_threshold_g: float = 0.7,
    total_actions: int = 200,
) -> ControlLoopResult:
    """Deterministically simulate a robot control loop with chunked VLA inference.

    In `sync` mode, the robot halts whenever the action queue is empty, waits
    `inference_latency_ms` for the full chunk, then executes all `chunk_horizon` actions.

    In `async` mode, a background policy worker launches a new chunk inference as soon
    as remaining queued actions <= `round(trigger_threshold_g * chunk_horizon)` and no
    request is already in flight. When the new chunk arrives, it refreshes the tail of
    the queue with fresher actions (minimizing staleness while hiding latency).
    """
    tick_ms = 1000.0 / control_rate_hz
    t_ms = 0.0
    executed = 0
    stall_ticks = 0
    staleness_sum_ms = 0.0

    # Queue stores (obs_timestamp_ms, action_idx_in_chunk)
    action_queue: list[float] = []
    inflight_done_ms: float | None = None
    inflight_obs_ms: float | None = None
    total_inference_ms = 0.0
    total_wait_ms = 0.0

    trigger_len = int(round(trigger_threshold_g * chunk_horizon))
    if mode == "async":
        trigger_len = max(1, min(chunk_horizon - 1, trigger_len))

    # Cold start: first chunk must be computed before step 0 can execute.
    t_ms += inference_latency_ms
    total_inference_ms += inference_latency_ms
    total_wait_ms += inference_latency_ms
    action_queue = [0.0] * chunk_horizon
    cold_stalls = max(1, int(round(inference_latency_ms / tick_ms)))
    stall_ticks += cold_stalls

    while executed < total_actions:
        # Collect completed background inference if ready.
        if inflight_done_ms is not None and t_ms >= inflight_done_ms:
            obs_ts = inflight_obs_ms if inflight_obs_ms is not None else t_ms
            action_queue = [obs_ts] * chunk_horizon
            inflight_done_ms = None
            inflight_obs_ms = None

        if mode == "async" and inflight_done_ms is None and len(action_queue) <= trigger_len:
            inflight_obs_ms = t_ms
            inflight_done_ms = t_ms + inference_latency_ms
            total_inference_ms += inference_latency_ms

        if action_queue:
            obs_ts = action_queue.pop(0)
            staleness_sum_ms += t_ms - obs_ts
            executed += 1
            t_ms += tick_ms
        elif mode == "sync":
            # Blocking synchronous fetch for next chunk.
            wait_ms = inference_latency_ms
            t_ms += wait_ms
            total_inference_ms += wait_ms
            total_wait_ms += wait_ms
            stall_ticks += max(1, int(round(wait_ms / tick_ms)))
            action_queue = [t_ms - wait_ms] * chunk_horizon
        else:
            # Async stall: queue drained before in-flight chunk finished.
            wait_ms = max(0.0, (inflight_done_ms or (t_ms + tick_ms)) - t_ms)
            stall_ticks += max(1, int(round(wait_ms / tick_ms)))
            t_ms += wait_ms
            total_wait_ms += wait_ms
            if inflight_done_ms is not None:
                obs_ts = inflight_obs_ms if inflight_obs_ms is not None else t_ms
                action_queue = [obs_ts] * chunk_horizon
                inflight_done_ms = None
                inflight_obs_ms = None

    wall_time_s = t_ms / 1000.0
    effective_hz = executed / wall_time_s if wall_time_s > 0 else 0.0
    total_ticks = executed + stall_ticks
    stall_pct = (stall_ticks / total_ticks * 100.0) if total_ticks > 0 else 0.0
    mean_staleness_ms = staleness_sum_ms / executed if executed > 0 else 0.0
    hidden_ms = max(0.0, total_inference_ms - total_wait_ms)
    overlap_pct = (hidden_ms / total_inference_ms * 100.0) if total_inference_ms > 0 else 0.0

    return ControlLoopResult(
        mode=mode,
        inference_latency_ms=inference_latency_ms,
        control_rate_hz=control_rate_hz,
        chunk_horizon=chunk_horizon,
        trigger_threshold_g=0.0 if mode == "sync" else trigger_threshold_g,
        total_actions=total_actions,
        wall_time_s=round(wall_time_s, 4),
        effective_hz=round(effective_hz, 2),
        stall_ticks=stall_ticks,
        stall_pct=round(stall_pct, 2),
        mean_staleness_ms=round(mean_staleness_ms, 2),
        overlap_utilization_pct=round(overlap_pct, 2),
    )


def run_control_loop_sweep(
    latencies_ms: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0, 200.0, 400.0),
    control_rate_hz: float = 50.0,
    chunk_horizon: int = 50,
    async_thresholds: tuple[float, ...] = (0.5, 0.7),
    total_actions: int = 200,
) -> list[ControlLoopResult]:
    """Sweep inference latencies comparing synchronous blocking vs. async overlapping queues."""
    results: list[ControlLoopResult] = []
    for lat in latencies_ms:
        sync_res = simulate_control_loop(
            mode="sync",
            inference_latency_ms=lat,
            control_rate_hz=control_rate_hz,
            chunk_horizon=chunk_horizon,
            trigger_threshold_g=0.0,
            total_actions=total_actions,
        )
        results.append(sync_res)
        for g in async_thresholds:
            async_res = simulate_control_loop(
                mode="async",
                inference_latency_ms=lat,
                control_rate_hz=control_rate_hz,
                chunk_horizon=chunk_horizon,
                trigger_threshold_g=g,
                total_actions=total_actions,
            )
            async_res.speedup_vs_sync = round(
                sync_res.wall_time_s / async_res.wall_time_s if async_res.wall_time_s > 0 else 1.0,
                3,
            )
            results.append(async_res)
    return results


def run_live_threaded_queue_check(
    chunk_horizon: int = 10,
    total_actions: int = 40,
    servo_sleep_s: float = 0.002,
    inference_sleep_s: float = 0.012,
    trigger_threshold_g: float = 0.6,
) -> list[ThreadedQueueCheckResult]:
    """Execute a real wall-clock threaded producer-consumer async chunk queue check."""
    # Sync execution
    t0 = time.perf_counter()
    done = 0
    sync_stalls = 0
    while done < total_actions:
        time.sleep(inference_sleep_s)
        sync_stalls += 1
        for _ in range(min(chunk_horizon, total_actions - done)):
            time.sleep(servo_sleep_s)
            done += 1
    sync_ms = (time.perf_counter() - t0) * 1000.0
    sync_res = ThreadedQueueCheckResult(
        mode="sync",
        total_actions=total_actions,
        wall_time_ms=round(sync_ms, 2),
        effective_hz=round(total_actions / (sync_ms / 1000.0), 2),
        stall_count=sync_stalls,
        speedup_vs_sync=1.0,
    )

    # Async overlapping execution
    req_q: queue.Queue[int | None] = queue.Queue()
    resp_q: queue.Queue[list[int]] = queue.Queue()
    stop_event = threading.Event()

    def policy_worker() -> None:
        while not stop_event.is_set():
            item = req_q.get()
            if item is None:
                return
            time.sleep(inference_sleep_s)
            resp_q.put(list(range(chunk_horizon)))

    worker = threading.Thread(target=policy_worker, daemon=True)
    worker.start()

    trigger_len = max(1, int(round(trigger_threshold_g * chunk_horizon)))
    inflight = False
    local_q: list[int] = []
    async_stalls = 0

    t1 = time.perf_counter()
    # Warm first chunk
    req_q.put(0)
    inflight = True
    local_q = resp_q.get()
    inflight = False
    async_stalls += 1

    done = 0
    while done < total_actions:
        try:
            fresh = resp_q.get_nowait()
            local_q = fresh
            inflight = False
        except queue.Empty:
            pass

        if not inflight and len(local_q) <= trigger_len:
            req_q.put(done)
            inflight = True

        if local_q:
            local_q.pop(0)
            time.sleep(servo_sleep_s)
            done += 1
        else:
            async_stalls += 1
            local_q = resp_q.get()
            inflight = False

    async_ms = (time.perf_counter() - t1) * 1000.0
    stop_event.set()
    req_q.put(None)
    worker.join(timeout=2.0)

    async_res = ThreadedQueueCheckResult(
        mode="async",
        total_actions=total_actions,
        wall_time_ms=round(async_ms, 2),
        effective_hz=round(total_actions / (async_ms / 1000.0), 2),
        stall_count=async_stalls,
        speedup_vs_sync=round(sync_ms / async_ms if async_ms > 0 else 1.0, 3),
    )
    return [sync_res, async_res]
