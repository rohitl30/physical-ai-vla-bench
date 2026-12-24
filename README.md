# physical-ai-vla-bench

Cross-architecture **Vision-Language-Action (VLA)** benchmarking suite comparing modern robotics foundation models across three evidence tiers:

1. **`measured` (local CPU)** — Pure-NumPy action-head microbenchmarks (Discrete 256-bin AR, DDIM Diffusion, Rectified Flow-Matching) and synchronous vs. asynchronous overlapping action-chunk control-loop execution.
2. **`analytical_estimate`** — Exact parameter, KV-cache, activation, OS-headroom, and memory-bandwidth floor modeling across edge & cloud accelerators (**Jetson Orin Nano 8GB**, **Jetson AGX Orin 64GB**, **Tesla T4 16GB**, **L4 24GB**, **A100 80GB**).
3. **Unrun Colab GPU / LeRobot templates** — Reproducible notebooks in [`notebooks/`](notebooks/) with empty outputs that emit standardized JSONL records compatible with `vla-bench compare`.

> **Evidence Integrity Policy:** This repository contains **zero fabricated GPU, Jetson, or real-robot success numbers**. Every chart and table explicitly labels whether values are `measured` on local CPU, `analytical_estimate` from published specs, or unrun GPU notebook templates.

---

## Verified VLA Model Registry

Published architectural specifications stored in [`configs/models.yaml`](configs/models.yaml) and validated via Pydantic (`src/vla_bench/specs.py`):

| Model | Repo | Core Params | Action Head | Default Steps (`K`) | Horizon (`H`) | Async Chunking | Access / Notes |
| :--- | :--- | ---: | :--- | ---: | ---: | :---: | :--- |
| **Octo-Small** | `rail-berkeley/octo-small-1.5` | 27M | DDPM/DDIM Diffusion | 20 | 4 | No | Open (MIT); optional ~110M T5-Base text encoder (137M resident) |
| **Octo-Base** | `rail-berkeley/octo-base-1.5` | 93M | DDPM/DDIM Diffusion | 20 | 4 | No | Open (MIT); optional ~110M T5-Base text encoder (203M resident) |
| **SmolVLA-Base** | `lerobot/smolvla_base` | 450M | Flow-Matching Expert | 10 | 50 | **Yes** | Open (Apache-2.0); SmolVLM2 (16 LLM layers) + ~100M action expert |
| **GR00T-N1.7-3B** | `nvidia/GR00T-N1.7-3B` | 3.14B | DiT Flow-Matching | 4 | 40 | **Yes** | **Gated** backbone (`nvidia/Cosmos-Reason2-2B` requires HF token) |
| **OpenVLA-7B** | `openvla/openvla-7b` | 7.50B | Discrete 256-bin AR | 7 (per step) | 1 | No | Open (MIT); Prismatic Llama-2 7B + fused SigLIP & DINOv2 |

![Published VLA Architecture Comparison](docs/assets/vla_architecture_comparison.png)

---

## KPIs & What We Measured

| Suite | Evidence Type | Key Metrics |
| :--- | :--- | :--- |
| **Action-Head Microbenchmark** (`action_heads.py`) | `measured` (local CPU, NumPy) | Mean & p95 latency (ms/chunk), effective throughput (Hz), peak traced memory (KB), held-out MSE/MAE, theoretical 256-bin quantization floor ($\Delta^2/12$), discrete 3rd-derivative jerk ratio (`Pred / GT`) |
| **Sync vs. Async Control Loop** (`control_loop.py`) | `measured` (discrete-event sim + live Python `threading` queue check) | Effective robot control rate (Hz), queue-empty stall ticks (%), mean observation staleness (ms), inference overlap utilization (%), wall-clock speedup vs. blocking synchronous execution |
| **Edge & Cloud Feasibility** (`feasibility.py`) | `analytical_estimate` | Weights + KV cache + activation + OS/runtime headroom (GiB), `FIT` / `TIGHT` / `OOM` status, single-read memory-bandwidth latency floor (ms), hardware compatibility flags (e.g., T4 missing native BF16 Tensor Cores, Jetson `bitsandbytes` NF4 vs. TensorRT notes, gated HF backbones) |

---

## Results & Comparative Analysis

### 1. Action-Head Microbenchmark — Measured on Local CPU (`H=16`, 7-DoF, `n_eval=64`)

Executed via `vla-bench run-local` and saved to [`results/local_cpu_bench.jsonl`](results/local_cpu_bench.jsonl).

| Action Head | Reference Models | Steps / Chunk | Mean (ms) | p95 (ms) | Effective Hz | Held-Out MSE | Jerk Ratio (`Pred / GT`) | Peak KB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `discrete_256bin_ar` | OpenVLA-7B | 112 | 11.819 | 14.539 | 84.6 | `1.59e-04` | **1.682x** | 40.1 |
| `ddim_diffusion_k10` | Octo-Small / Base | 10 | 1.688 | 2.427 | 592.5 | `1.55e-04` | 1.220x | 35.1 |
| `ddim_diffusion_k20` | Octo-Small / Base | 20 | 2.965 | 4.101 | 337.2 | `1.56e-04` | 1.221x | 35.1 |
| `ddim_diffusion_k50` | Octo-Small / Base | 50 | 8.620 | 12.514 | 116.0 | `1.56e-04` | 1.221x | 35.1 |
| `flow_matching_k4` | SmolVLA / GR00T-N1.7 | 4 | **0.388** | **0.500** | **2,579.6** | `1.54e-04` | **0.947x** | 34.1 |
| `flow_matching_k10` | SmolVLA / GR00T-N1.7 | 10 | 0.900 | 1.082 | 1,111.5 | `1.54e-04` | **0.947x** | 34.1 |
| `flow_matching_k20` | SmolVLA / GR00T-N1.7 | 20 | 1.840 | 2.330 | 543.4 | `1.54e-04` | **0.947x** | 34.1 |

**Key Observations:**
- Sequential 256-bin autoregressive decoding takes **30.5x longer** than 4-step Flow-Matching (`11.82 ms` vs. `0.39 ms`) and **13.2x longer** than 10-step Flow-Matching on identical horizon chunks, purely from sequential token loops.
- Quantization staircase artifacts raise discrete 256-bin **jerk ratio to `1.682x`** ground truth, compared to `1.220x` for DDIM Diffusion and `0.947x` for smooth rectified Flow-Matching ODE integration.
- All three heads show similar held-out MSE (`~1.54e-4` to `1.59e-4`) because ridge-regression generalization error on `n_train=256` synthetic trajectories exceeds the pure 256-bin uniform quantization floor (`5.13e-6`).

![Action-Head Microbenchmark](docs/assets/action_head_latency_smoothness.png)

### 2. Sync vs. Async Action-Chunk Control Loop (`H=50`, 50 Hz Target, 200 Actions)

| Mode | Threshold `g` | Inference Latency (ms) | Effective Hz | Stall % | Mean Staleness (ms) | Overlap % | Speedup vs. Sync |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sync` | 0.0 | 50.0 | 47.62 | 3.85% | 540.0 | 0.0% | 1.00x |
| `async` | 0.5 | 50.0 | 49.38 | 0.99% | 323.8 | 87.5% | 1.04x |
| `async` | 0.7 | 50.0 | 49.38 | 0.99% | **227.5** | **91.7%** | 1.04x |
| `sync` | 0.0 | 200.0 | 41.67 | 16.67% | 690.0 | 0.0% | 1.00x |
| `async` | 0.5 | 200.0 | 47.62 | 4.76% | 527.5 | 83.3% | 1.14x |
| `async` | 0.7 | 200.0 | 47.62 | 4.76% | **440.0** | **88.9%** | 1.14x |
| `sync` | 0.0 | 400.0 | 35.71 | 28.57% | 890.0 | 0.0% | 1.00x |
| `async` | 0.5 | 400.0 | 45.45 | 9.09% | 815.0 | 80.0% | **1.27x** |
| `async` | 0.7 | 400.0 | 45.45 | 9.09% | **727.5** | **85.7%** | **1.27x** |

- **Live threaded verification (`run_live_threaded_queue_check`):** Running real Python producer/consumer threads (`chunk_horizon=10`, `total_actions=40`, `servo=2 ms`, `inference=12 ms`) dropped wall-clock runtime from **165.07 ms (`sync`, 242.3 Hz, 4 stalls)** to **104.20 ms (`async`, 383.9 Hz, 1 stall)** — a **`1.58x` speedup**.
- **Queue-threshold trade-off:** Raising `g` from `0.5` to `0.7` keeps effective Hz identical when inference completes before queue drain, while slashing **mean observation staleness by 11–37%** (e.g., `380 ms -> 290 ms` at 100 ms latency).

![Sync vs Async Control Loop](docs/assets/sync_vs_async_control_loop.png)

### 3. Edge & Cloud Memory Feasibility (`ANALYTICAL ESTIMATE`)

Full matrix generated by `vla-bench plan`:

![Edge VRAM Feasibility Heatmap](docs/assets/edge_vram_feasibility_heatmap.png)

Highlights (modeling OS/camera/ROS2 reserved memory — e.g., `6.0 GB` usable on Jetson Orin Nano 8GB, `14.5 GB` on T4 16GB):
- **Octo-Small / Octo-Base / SmolVLA-Base** fit comfortably on **every** target including **Jetson Orin Nano 8GB** in FP16 (`0.66–1.25 GB` required).
- **GR00T-N1.7-3B** OOMs in FP16 on Jetson Orin Nano 8GB (`6.43 GB` vs. `6.0 GB` usable), fits in **INT8 (`3.50 GB`)** via TensorRT or **INT4 (`2.22 GB`)**, and fits comfortably in FP16 on AGX Orin 64GB, T4, L4, and A100.
- **OpenVLA-7B** OOMs in FP16 (`14.79 GB`) and INT8 (`7.81 GB`) on Jetson Orin Nano 8GB, and narrowly **OOMs in FP16 on T4 16GB** (`14.79 GB` vs. `14.5 GB` usable) — requiring INT8 (`7.81 GB`) or INT4 (`4.75 GB`) on T4.

---

## Engineering Decisions & Design Trade-offs

- **Pure-NumPy local microbenchmarks over mocked GPU numbers:** Installing CUDA PyTorch wheels and downloading multi-GB checkpoints on a CPU-only Windows machine is slow and unrepresentative of real GPU kernels. Instead, we benchmark the **real mathematical structure** of each action head (sequential 256-bin AR decode vs. cosine-schedule DDIM reverse steps vs. straight-line rectified flow Euler steps) on held-out synthetic 7-DoF trajectories and isolate GPU execution in clean, unrun Colab notebooks.
- **Separating `total_params_b` from `resident_params_b`:** Octo publishes 27M/93M for the core policy transformer, omitting the optional ~110M T5-Base language encoder. Including `external_frozen_encoder_params_b` keeps edge-fit budgeting honest for language-conditioned deployments (and toggleable via `--no-external-encoder`).
- **Explicit hardware compatibility flags over naive VRAM checks:** A model fitting in memory does not guarantee fast or supported execution. `feasibility.py` flags Turing T4's missing native BF16 Tensor Cores, Jetson Orin Nano's `bitsandbytes` aarch64 INT4 build caveats (recommending TensorRT INT8), and `GR00T-N1.7-3B`'s gated `Cosmos-Reason2-2B` backbone.
- **Single-read bandwidth floor as a lower bound, not a latency claim:** `weight_bandwidth_floor_ms` gives an exact roofline bound for one full weight pass; iterative heads, kernel launches, and camera preprocessing always push real wall-clock latency higher.
- **Three-panel sync/async figure:** Adding mean observation staleness exposes why tuning `g` matters even when effective Hz has already saturated near the 50 Hz servo ceiling.

---

## Limitations & Scope for Improvement

1. **No live GPU / Jetson / robot hardware measurements committed yet:** `notebooks/01_smolvla_lerobot_gpu_eval.ipynb` and `notebooks/02_groot_n17_and_openvla_gpu_eval.ipynb` are intentionally unrun templates awaiting Colab L4/A100 or Jetson Orin hardware execution.
2. **Action-head microbenchmarks exclude VLM backbone latency:** Real end-to-end latency on `OpenVLA-7B`, `GR00T-N1.7-3B`, and `SmolVLA-Base` is dominated by vision tokenization (SigLIP/DINOv2/Qwen3-VL) and LLM prefill, not just the action head.
3. **Synthetic trajectories lack multimodality & closed-loop dynamics:** The local NumPy suite measures smoothness/jerk and quantization floors on unimodal pick-and-place curves, not multimodal contact-rich manipulation or real task success rates (e.g., LIBERO / CALVIN / SO-101).
4. **Approximate KV hidden dimensions where unpublished:** Derived constants (e.g., `GR00T-N1.7-3B` `kv_cache_hidden_dim=2048`, `SmolVLA` `kv_cache_hidden_dim=960`) are explicitly annotated in [`configs/models.yaml`](configs/models.yaml) and should be refined once full runtime profiles are captured.
5. **Next milestones:** Run both Colab notebooks on L4/A100, commit measured GPU JSONL files alongside `local_cpu_bench.jsonl`, add a TensorRT FP16/INT8 Jetson Orin Nano benchmark harness, and extend `control_loop.py` with temporal ensembling / action blending weights across overlapping chunks.

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 1. Analytical edge & cloud memory feasibility matrix
vla-bench plan

# 2. Real local CPU action-head + async control-loop microbenchmarks
vla-bench run-local

# 3. Generate all four charts in docs/assets/
vla-bench charts

# 4. Run FastAPI service (GET /health, GET /models, POST /edge-fit, GET /results)
uvicorn vla_bench.api:app --reload

# 5. Lint, format check, and unit tests
ruff check src tests scripts
ruff format --check src tests scripts
pytest -v
```

### Project Layout

```text
physical-ai-vla-bench/
├── configs/                 # Verified models.yaml and hardware.yaml registries
├── src/vla_bench/           # Core library: specs, feasibility, action_heads, control_loop, results, charts, api, cli
├── scripts/                 # generate_notebooks.py (unrun Colab GPU templates)
├── notebooks/               # 01_smolvla_lerobot_gpu_eval.ipynb, 02_groot_n17_and_openvla_gpu_eval.ipynb
├── results/                 # Committed real measured local_cpu_bench.jsonl
├── docs/assets/             # Visually inspected PNG charts (MEASURED / ANALYTICAL ESTIMATE badges)
├── tests/                   # Unit & FastAPI TestClient suite
├── Dockerfile               # Lightweight API container
└── .github/workflows/ci.yml # ruff check + ruff format --check + pytest + vla-bench plan
```

## License

MIT — Copyright (c) 2026 Rohit Luniya.
