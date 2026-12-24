"""Publication-grade Matplotlib charts with explicit MEASURED vs ANALYTICAL ESTIMATE watermarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from vla_bench.action_heads import ActionHeadBenchmarkResult
from vla_bench.control_loop import ControlLoopResult
from vla_bench.feasibility import EdgeFitEstimate, evaluate_edge_fit
from vla_bench.specs import HardwareSpec, ModelSpec, Precision

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets"

FAMILY_COLORS = {
    "discrete_ar": "#d9534f",  # coral red
    "diffusion": "#2b6cb0",  # steel blue
    "flow_matching": "#2f855a",  # emerald green
}

MODE_COLORS = {
    "sync": "#c53030",
    "async_0.5": "#2b6cb0",
    "async_0.7": "#2f855a",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _add_badge(fig: plt.Figure, text: str, color: str) -> None:
    fig.text(
        0.985,
        0.975,
        text,
        ha="right",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#ffffff",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": color, "edgecolor": "none"},
    )


def _short_head_label(r: ActionHeadBenchmarkResult) -> str:
    if r.head_family == "discrete_ar":
        return "256-bin AR\n(OpenVLA)"
    if r.head_family == "diffusion":
        return f"DDIM Diff.\nK={r.num_steps}"
    return f"Flow-Match\nK={r.num_steps}"


def plot_action_head_latency_smoothness(
    results: list[ActionHeadBenchmarkResult],
    out_path: Path,
) -> Path:
    """Plot measured local CPU action-head latency, Hz, MSE, and jerk ratio."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.subplots_adjust(hspace=0.36, wspace=0.25, top=0.86, bottom=0.10, left=0.08, right=0.97)

    labels = [_short_head_label(r) for r in results]
    x = np.arange(len(results))
    colors = [FAMILY_COLORS[r.head_family] for r in results]

    # (a) Latency (mean + p95 marker)
    ax = axes[0, 0]
    means = [r.mean_latency_ms for r in results]
    p95s = [r.p95_latency_ms for r in results]
    bars = ax.bar(x, means, color=colors, width=0.62, alpha=0.9, label="Mean latency")
    ax.scatter(x, p95s, color="#1a202c", zorder=5, s=28, marker="D", label="p95 latency")
    for b, m, p in zip(bars, means, p95s, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            max(m, p) + max(p95s) * 0.04,
            f"{m:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_title("(a) CPU Forward Latency (Lower Is Better)")
    ax.set_ylabel("Latency (ms / chunk)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, max(p95s) * 1.26)
    ax.legend(loc="upper right", fontsize=8)

    # (b) Effective Control Frequency (Hz)
    ax = axes[0, 1]
    hz_vals = [r.effective_hz for r in results]
    bars = ax.bar(x, hz_vals, color=colors, width=0.66, alpha=0.9)
    for b, hz in zip(bars, hz_vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            hz + max(hz_vals) * 0.025,
            f"{hz:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_title("(b) Action-Head Throughput (Higher Is Better)")
    ax.set_ylabel("Effective Chunks / sec (Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(hz_vals) * 1.18)

    # (c) Reconstruction MSE (log scale)
    ax = axes[1, 0]
    mses = [max(r.mse, 1e-9) for r in results]
    ax.bar(x, mses, color=colors, width=0.66, alpha=0.9)
    ax.set_yscale("log")
    quant_floors = [
        r.theoretical_quant_mse_floor for r in results if r.theoretical_quant_mse_floor is not None
    ]
    if quant_floors:
        ax.axhline(
            quant_floors[0],
            color="#9b2c2c",
            linestyle=":",
            linewidth=1.6,
            label=f"256-bin quant floor ({quant_floors[0]:.2e})",
        )
        ax.legend(loc="lower right", fontsize=7.8)
    ax.set_title("(c) Held-Out Trajectory MSE (Log Scale)")
    ax.set_ylabel("Mean Squared Error (rad/norm²)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(3e-6, max(mses) * 2.5)

    # (d) Trajectory Smoothness / Jerk Ratio
    ax = axes[1, 1]
    jerks = [r.jerk_ratio for r in results]
    bars = ax.bar(x, jerks, color=colors, width=0.62, alpha=0.9)
    ax.axhline(
        1.0, color="#1a202c", linestyle="--", linewidth=1.2, label="Ground-truth jerk (1.0x)"
    )
    for b, jr in zip(bars, jerks, strict=True):
        if 0.85 <= jr <= 1.08:
            ax.text(
                b.get_x() + b.get_width() / 2,
                jr - max(jerks) * 0.04,
                f"{jr:.2f}x",
                ha="center",
                va="top",
                fontsize=7.5,
                fontweight="bold",
                color="#ffffff",
            )
        else:
            ax.text(
                b.get_x() + b.get_width() / 2,
                jr + max(jerks) * 0.025,
                f"{jr:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
    ax.set_title("(d) Trajectory Jerk Ratio (Closer to 1.0x = Smoother)")
    ax.set_ylabel("Jerk Ratio (Pred / GT)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, max(max(jerks), 1.05) * 1.22)
    ax.legend(loc="upper right", fontsize=8)

    legend_handles = [
        Patch(facecolor=FAMILY_COLORS["discrete_ar"], label="Discrete 256-bin AR (OpenVLA-style)"),
        Patch(facecolor=FAMILY_COLORS["diffusion"], label="DDIM Diffusion (Octo-style)"),
        Patch(
            facecolor=FAMILY_COLORS["flow_matching"],
            label="Flow-Matching ODE (SmolVLA / GR00T-style)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.925),
        ncol=3,
        fontsize=8.5,
    )
    h = results[0].horizon if results else 16
    d = results[0].action_dim if results else 7
    fig.suptitle(
        f"VLA Action-Head Microbenchmark — Horizon H={h}, {d}-DoF Synthetic Trajectories",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    _add_badge(fig, "MEASURED · LOCAL CPU", "#1e40af")
    fig.text(
        0.08,
        0.02,
        "Scope: Pure-NumPy action-head forward passes on local CPU (ridge-fitted weights; excludes VLM vision/language backbone latency).",
        fontsize=8,
        color="#475569",
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_sync_vs_async_control_loop(
    results: list[ControlLoopResult],
    out_path: Path,
) -> Path:
    """Plot effective control Hz, stall %, and action staleness for sync vs async chunk queues."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0))
    fig.subplots_adjust(wspace=0.28, top=0.79, bottom=0.18, left=0.06, right=0.98)

    series_defs = [
        ("sync", 0.0, "Synchronous (blocking)", MODE_COLORS["sync"], "o", "-"),
        ("async", 0.5, "Async chunk queue (g=0.5)", MODE_COLORS["async_0.5"], "s", "--"),
        ("async", 0.7, "Async chunk queue (g=0.7)", MODE_COLORS["async_0.7"], "^", "-."),
    ]
    target_hz = results[0].control_rate_hz if results else 50.0
    horizon = results[0].chunk_horizon if results else 50

    for mode, g, label, color, marker, ls in series_defs:
        pts = sorted(
            [r for r in results if r.mode == mode and abs(r.trigger_threshold_g - g) < 1e-6],
            key=lambda r: r.inference_latency_ms,
        )
        if not pts:
            continue
        xs = [p.inference_latency_ms for p in pts]
        hzs = [p.effective_hz for p in pts]
        stalls = [p.stall_pct for p in pts]
        stale = [p.mean_staleness_ms for p in pts]
        axes[0].plot(
            xs,
            hzs,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6,
        )
        axes[1].plot(
            xs,
            stalls,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6,
        )
        axes[2].plot(
            xs,
            stale,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6,
        )

        if mode == "async" and abs(g - 0.7) < 1e-6 and pts:
            last = pts[-1]
            axes[0].annotate(
                f"{last.speedup_vs_sync:.2f}x vs sync",
                xy=(last.inference_latency_ms, last.effective_hz),
                xytext=(-92, -3),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#ffffff",
                    "edgecolor": color,
                    "alpha": 0.9,
                },
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0},
            )

    axes[0].axhline(
        target_hz,
        color="#334155",
        linestyle=":",
        linewidth=1.2,
        label=f"Target servo ({target_hz:.0f} Hz)",
    )
    axes[0].set_title("(a) Effective Control Rate")
    axes[0].set_xlabel("Policy Inference Latency (ms / chunk)")
    axes[0].set_ylabel("Effective Control Rate (Hz)")
    axes[0].set_ylim(0, target_hz * 1.15)
    axes[0].legend(loc="lower left", fontsize=7.6)

    axes[1].set_title("(b) Queue-Empty Stall Time")
    axes[1].set_xlabel("Policy Inference Latency (ms / chunk)")
    axes[1].set_ylabel("Stall Ticks (%)")
    axes[1].set_ylim(-2, max(r.stall_pct for r in results) * 1.15)
    axes[1].legend(loc="upper left", fontsize=7.6)

    axes[2].set_title("(c) Mean Observation Staleness")
    axes[2].set_xlabel("Policy Inference Latency (ms / chunk)")
    axes[2].set_ylabel("Mean Action Age (ms)")
    axes[2].set_ylim(0, max(r.mean_staleness_ms for r in results) * 1.15)
    axes[2].legend(loc="upper left", fontsize=7.6)

    fig.suptitle(
        f"Synchronous vs. Asynchronous Action-Chunk Control Loop (H={horizon}, {target_hz:.0f} Hz Target)",
        x=0.06,
        y=0.95,
        ha="left",
        fontsize=12.8,
        fontweight="bold",
        color="#0f172a",
    )
    _add_badge(fig, "MEASURED · CPU SIMULATOR", "#1e40af")
    fig.text(
        0.06,
        0.035,
        "Scope: Deterministic discrete-event simulation of SmolVLA/LeRobot chunk-queue protocol across 200 executed actions. Higher g reduces observation staleness.",
        fontsize=8,
        color="#475569",
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_edge_vram_feasibility_heatmap(
    models: list[ModelSpec],
    hardware_list: list[HardwareSpec],
    out_path: Path,
    precisions: tuple[Precision, ...] = ("fp16", "int8", "int4"),
) -> Path:
    """Plot watermarked analytical memory-feasibility heatmap across edge & cloud devices."""
    _apply_style()
    # Exclude dev_cpu from accelerator heatmap to keep focus on edge/cloud targets.
    targets = [h for h in hardware_list if h.tier != "dev_cpu"]
    rows: list[tuple[ModelSpec, Precision]] = []
    for m in models:
        for p in precisions:
            rows.append((m, p))

    status_code = np.zeros((len(rows), len(targets)), dtype=np.int32)
    text_grid: list[list[str]] = []

    for i, (m, p) in enumerate(rows):
        row_labels: list[str] = []
        for j, hw in enumerate(targets):
            est: EdgeFitEstimate = evaluate_edge_fit(m, hw, p, include_external_encoder=True)
            if est.fit_status == "FIT":
                status_code[i, j] = 2
            elif est.fit_status == "TIGHT":
                status_code[i, j] = 1
            else:
                status_code[i, j] = 0
            row_labels.append(f"{est.fit_status}\n{est.total_required_gb:.1f} GB")
        text_grid.append(row_labels)

    cmap = ListedColormap(["#fecaca", "#fef08a", "#bbf7d0"])  # OOM, TIGHT, FIT
    fig, ax = plt.subplots(figsize=(11.8, 8.6))
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.23, right=0.97)
    ax.imshow(status_code, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    ax.grid(False)

    # Cell borders
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels(
        [f"{hw.display_name}\n(usable ~{hw.usable_memory_gb:.1f} GB)" for hw in targets],
        fontsize=8.3,
        fontweight="bold",
    )
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(
        [f"{m.display_name} · {p.upper()}" for m, p in rows],
        fontsize=8.3,
    )

    for i in range(len(rows)):
        for j in range(len(targets)):
            val = status_code[i, j]
            txt_color = "#7f1d1d" if val == 0 else ("#713f12" if val == 1 else "#14532d")
            ax.text(
                j,
                i,
                text_grid[i][j],
                ha="center",
                va="center",
                fontsize=7.7,
                fontweight="bold",
                color=txt_color,
            )

    # Group separators between models
    for idx in range(len(precisions), len(rows), len(precisions)):
        ax.axhline(idx - 0.5, color="#334155", linewidth=1.3)
    for j in range(1, len(targets)):
        ax.axvline(j - 0.5, color="#cbd5e1", linewidth=0.9)

    legend_handles = [
        Patch(facecolor="#bbf7d0", edgecolor="#14532d", label="FIT (< 80% usable memory)"),
        Patch(facecolor="#fef08a", edgecolor="#713f12", label="TIGHT (80–100% usable memory)"),
        Patch(facecolor="#fecaca", edgecolor="#7f1d1d", label="OOM (> usable memory)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.918),
        ncol=3,
        fontsize=8.5,
    )
    fig.suptitle(
        "VLA Edge & Cloud Memory Feasibility Matrix (Weights + KV + Activations + OS Headroom)",
        x=0.04,
        y=0.968,
        ha="left",
        fontsize=12.6,
        fontweight="bold",
        color="#0f172a",
    )
    _add_badge(fig, "ANALYTICAL ESTIMATE", "#b45309")
    fig.text(
        0.04,
        0.025,
        "Calculated from published param counts (incl. optional T5-Base encoder for Octo) + analytical KV/activation & OS-reserved headroom. Not measured GPU VRAM.",
        fontsize=7.8,
        color="#475569",
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_vla_architecture_comparison(
    models: list[ModelSpec],
    out_path: Path,
) -> Path:
    """Clean 1x3 architectural comparison of published VLA model specs."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.2))
    fig.subplots_adjust(wspace=0.28, top=0.79, bottom=0.22, left=0.07, right=0.97)

    names = [
        m.id.replace("octo-small", "Octo-S")
        .replace("octo-base", "Octo-B")
        .replace("smolvla-base", "SmolVLA")
        .replace("groot-n1.7-3b", "GR00T-N1.7")
        .replace("openvla-7b", "OpenVLA-7B")
        for m in models
    ]
    x = np.arange(len(models))
    family_colors = [FAMILY_COLORS[m.action_head_type] for m in models]

    # (a) Parameter breakdown (log scale stacked bar total + marker for core policy)
    ax = axes[0]
    totals_b = [m.total_params_b for m in models]
    residents_b = [m.resident_params_b for m in models]
    bars = ax.bar(x, totals_b, color=family_colors, width=0.62, alpha=0.92, label="Core VLA policy")
    has_ext = [i for i, m in enumerate(models) if m.external_frozen_encoder_params_b > 0]
    if has_ext:
        ax.scatter(
            has_ext,
            [residents_b[i] for i in has_ext],
            color="#0f172a",
            marker="^",
            s=46,
            zorder=5,
            label="With T5-Base text enc.",
        )
    ax.set_yscale("log")
    for b, p in zip(bars, totals_b, strict=True):
        label = f"{p * 1000:.0f}M" if p < 1.0 else f"{p:.2f}B"
        ax.text(
            b.get_x() + b.get_width() / 2,
            p * 1.28,
            label,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_title("(a) Parameter Scale (Log)")
    ax.set_ylabel("Parameters (Billions)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0, rotation=20, ha="right")
    ax.set_ylim(0.01, 25.0)
    ax.legend(loc="upper left", fontsize=7.6)

    # (b) Action Horizon (chunk size)
    ax = axes[1]
    horizons = [m.action_horizon for m in models]
    bars = ax.bar(x, horizons, color=family_colors, width=0.62, alpha=0.92)
    for b, h, m in zip(bars, horizons, models, strict=True):
        suffix = " (async)" if m.supports_async_chunking else ""
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 1.2,
            f"H={h}{suffix}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    ax.set_title("(b) Action Chunk Horizon (Steps / Pass)")
    ax.set_ylabel("Predicted Future Actions (H)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0, rotation=20, ha="right")
    ax.set_ylim(0, max(horizons) * 1.24)

    # (c) Sequential decode / denoising steps per inference pass
    ax = axes[2]
    steps = [m.default_denoising_steps for m in models]
    bars = ax.bar(x, steps, color=family_colors, width=0.62, alpha=0.92)
    for b, st in zip(bars, steps, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            st + 0.5,
            f"{st} steps",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )
    ax.set_title("(c) Default Action-Head Steps / Pass")
    ax.set_ylabel("Denoising / AR Decode Steps (K)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0, rotation=20, ha="right")
    ax.set_ylim(0, max(steps) * 1.25)

    legend_handles = [
        Patch(facecolor=FAMILY_COLORS["diffusion"], label="DDPM/DDIM Diffusion"),
        Patch(facecolor=FAMILY_COLORS["flow_matching"], label="Flow-Matching / DiT"),
        Patch(facecolor=FAMILY_COLORS["discrete_ar"], label="Discrete 256-bin AR"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.90),
        ncol=3,
        fontsize=8.5,
    )
    fig.suptitle(
        "Published VLA Architecture Comparison: Scale, Chunk Horizon, and Action-Head Steps",
        x=0.07,
        y=0.96,
        ha="left",
        fontsize=12.8,
        fontweight="bold",
        color="#0f172a",
    )
    _add_badge(fig, "PUBLISHED SPECS", "#475569")
    fig.text(
        0.07,
        0.03,
        "Sources: Berkeley Octo, Hugging Face LeRobot SmolVLA, NVIDIA Isaac GR00T-N1.7-3B (gated Cosmos-Reason2-2B backbone), Stanford/Berkeley OpenVLA-7B.",
        fontsize=7.7,
        color="#475569",
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
