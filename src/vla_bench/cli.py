"""CLI entrypoint (`vla-bench`): plan, run-local, compare, and charts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vla_bench.action_heads import ActionHeadBenchmarkResult, run_action_head_suite
from vla_bench.charts import (
    DEFAULT_ASSETS_DIR,
    plot_action_head_latency_smoothness,
    plot_edge_vram_feasibility_heatmap,
    plot_sync_vs_async_control_loop,
    plot_vla_architecture_comparison,
)
from vla_bench.control_loop import (
    ControlLoopResult,
    run_control_loop_sweep,
    run_live_threaded_queue_check,
)
from vla_bench.feasibility import build_feasibility_matrix
from vla_bench.results import (
    DEFAULT_RESULTS_DIR,
    build_run_metadata,
    load_all_results,
    write_jsonl,
)
from vla_bench.specs import load_hardware, load_models


def _cmd_plan(args: argparse.Namespace) -> int:
    models = load_models().models
    hardware = [h for h in load_hardware().hardware if h.tier != "dev_cpu" or args.include_cpu]
    precisions = tuple(p.strip().lower() for p in args.precisions.split(",") if p.strip())
    estimates = build_feasibility_matrix(
        models=models,
        hardware_list=hardware,
        precisions=precisions,  # type: ignore[arg-type]
        include_external_encoder=not args.no_external_encoder,
    )
    print(
        "[ANALYTICAL ESTIMATE] VLA Edge & Cloud Memory Feasibility Matrix "
        "(weights + KV + activations + OS headroom)"
    )
    header = (
        f"{'Model':<16} {'Hardware':<22} {'Prec':<5} {'Req GB':>7} {'Usable':>7} "
        f"{'Status':<6} {'BW ms':>7} {'Flags'}"
    )
    print(header)
    print("-" * len(header))
    for e in estimates:
        flags = ",".join(e.compatibility_flags) if e.compatibility_flags else "-"
        print(
            f"{e.model_id:<16} {e.hardware_id:<22} {e.precision:<5} "
            f"{e.total_required_gb:>7.2f} {e.usable_memory_gb:>7.1f} "
            f"{e.fit_status:<6} {e.weight_bandwidth_floor_ms:>7.1f} {flags}"
        )
    return 0


def _cmd_run_local(args: argparse.Namespace) -> int:
    meta = build_run_metadata()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running real local CPU action-head microbenchmarks (H={args.horizon}, n_eval={args.n_eval})..."
    )
    head_results = run_action_head_suite(
        horizon=args.horizon,
        action_dim=7,
        hidden_dim=args.hidden_dim,
        n_train=256,
        n_eval=args.n_eval,
        seed=args.seed,
    )
    print(
        f"{'Head':<22} {'Steps':>5} {'Mean ms':>9} {'p95 ms':>8} {'Hz':>8} "
        f"{'MSE':>11} {'JerkRatio':>10} {'Peak KB':>9}"
    )
    for r in head_results:
        print(
            f"{r.head_id:<22} {r.num_steps:>5} {r.mean_latency_ms:>9.3f} {r.p95_latency_ms:>8.3f} "
            f"{r.effective_hz:>8.1f} {r.mse:>11.2e} {r.jerk_ratio:>9.3f}x {r.peak_memory_kb:>9.1f}"
        )

    print("\nRunning sync vs. async action-chunk control-loop sweep (H=50, target 50 Hz)...")
    loop_results = run_control_loop_sweep(chunk_horizon=50, control_rate_hz=50.0, total_actions=200)
    print(
        f"{'Mode':<8} {'g':>4} {'Lat ms':>7} {'Eff Hz':>8} {'Stall %':>8} "
        f"{'Stale ms':>9} {'Overlap %':>10} {'Speedup':>8}"
    )
    for r in loop_results:
        print(
            f"{r.mode:<8} {r.trigger_threshold_g:>4.1f} {r.inference_latency_ms:>7.1f} "
            f"{r.effective_hz:>8.2f} {r.stall_pct:>7.2f}% {r.mean_staleness_ms:>9.1f} "
            f"{r.overlap_utilization_pct:>9.1f}% {r.speedup_vs_sync:>7.2f}x"
        )

    print("\nRunning live wall-clock threaded producer-consumer chunk-queue verification...")
    thread_results = run_live_threaded_queue_check()
    for tr in thread_results:
        print(
            f"  {tr.mode:<6} wall={tr.wall_time_ms:>6.2f} ms | eff={tr.effective_hz:>6.1f} Hz | "
            f"stalls={tr.stall_count} | speedup={tr.speedup_vs_sync:.2f}x"
        )

    records: list[dict[str, Any]] = []
    for r in head_results:
        rec = r.model_dump()
        rec["record_type"] = "action_head_bench"
        rec["run_meta"] = meta
        records.append(rec)
    for r in loop_results:
        rec = r.model_dump()
        rec["record_type"] = "control_loop_sim"
        rec["run_meta"] = meta
        records.append(rec)
    for tr in thread_results:
        rec = tr.model_dump()
        rec["record_type"] = "threaded_queue_check"
        rec["run_meta"] = meta
        records.append(rec)

    out_path = out_dir / "local_cpu_bench.jsonl"
    write_jsonl(out_path, records)
    print(f"\nSaved {len(records)} measured records to {out_path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    records = load_all_results(Path(args.results_dir))
    if not records:
        print(f"No JSONL results found in {args.results_dir}. Run `vla-bench run-local` first.")
        return 1
    counts: dict[str, int] = {}
    for rec in records:
        key = str(rec.get("record_type", "unknown"))
        counts[key] = counts.get(key, 0) + 1
    print(f"Loaded {len(records)} records from {args.results_dir}:")
    for k, v in sorted(counts.items()):
        print(f"  - {k}: {v}")
    return 0


def _cmd_charts(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    records = load_all_results(results_dir)

    head_results = [
        ActionHeadBenchmarkResult.model_validate(r)
        for r in records
        if r.get("record_type") == "action_head_bench"
    ]
    loop_results = [
        ControlLoopResult.model_validate(r)
        for r in records
        if r.get("record_type") == "control_loop_sim"
    ]

    if not head_results or not loop_results:
        print(
            "Missing measured local results; running `run_action_head_suite` and `run_control_loop_sweep`..."
        )
        head_results = run_action_head_suite()
        loop_results = run_control_loop_sweep()

    models = load_models().models
    hardware = load_hardware().hardware

    paths = [
        plot_action_head_latency_smoothness(
            head_results, assets_dir / "action_head_latency_smoothness.png"
        ),
        plot_sync_vs_async_control_loop(
            loop_results, assets_dir / "sync_vs_async_control_loop.png"
        ),
        plot_edge_vram_feasibility_heatmap(
            models, hardware, assets_dir / "edge_vram_feasibility_heatmap.png"
        ),
        plot_vla_architecture_comparison(models, assets_dir / "vla_architecture_comparison.png"),
    ]
    for p in paths:
        print(f"Wrote {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vla-bench", description="Physical AI VLA Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Show analytical edge/cloud memory feasibility matrix")
    p_plan.add_argument("--precisions", default="fp16,int8,int4", help="Comma-separated precisions")
    p_plan.add_argument("--include-cpu", action="store_true", help="Include dev CPU row")
    p_plan.add_argument(
        "--no-external-encoder",
        action="store_true",
        help="Exclude optional external T5-Base encoder for Octo",
    )
    p_plan.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run-local", help="Run real CPU action-head and control-loop benchmarks")
    p_run.add_argument("--horizon", type=int, default=16)
    p_run.add_argument("--hidden-dim", type=int, default=128)
    p_run.add_argument("--n-eval", type=int, default=64)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_run.set_defaults(func=_cmd_run_local)

    p_cmp = sub.add_parser("compare", help="Aggregate and summarize saved JSONL results")
    p_cmp.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_cmp.set_defaults(func=_cmd_compare)

    p_charts = sub.add_parser("charts", help="Generate all four benchmark and architecture charts")
    p_charts.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_charts.add_argument("--assets-dir", default=str(DEFAULT_ASSETS_DIR))
    p_charts.set_defaults(func=_cmd_charts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
