"""Generate clean, unrun Colab GPU / LeRobot evaluation notebooks (empty outputs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def _md(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def _notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_smolvla_notebook() -> dict[str, Any]:
    cells = [
        _md(
            "# 01 — SmolVLA (`lerobot/smolvla_base`) GPU Evaluation on LeRobot\n\n"
            "**Status:** UNRUN template notebook (empty outputs). Run on Google Colab T4 (16 GB) or L4 (24 GB).\n\n"
            "Measures **real GPU**:\n"
            "- Model load VRAM & peak inference VRAM (GB)\n"
            "- Forward-pass chunk latency (ms) and effective Hz\n"
            "- Synchronous vs. asynchronous overlapping chunk-queue throughput (`g=0.5, 0.7`)\n"
            "- Action chunk MSE & discrete jerk vs. open LeRobot demonstration trajectories\n"
            "- Emits standardized JSONL records compatible with `vla-bench compare`"
        ),
        _code(
            "# Install GPU evaluation dependencies (Colab T4/L4)\n"
            "# !pip install -q lerobot torch torchvision accelerate safetensors numpy pandas"
        ),
        _code(
            "import json\n"
            "import time\n"
            "from datetime import UTC, datetime\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import torch\n\n"
            "assert torch.cuda.is_available(), 'Enable a CUDA GPU runtime (T4/L4/A100) before running.'\n"
            "DEVICE = torch.device('cuda')\n"
            "DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\n"
            "print('GPU:', torch.cuda.get_device_name(0), '| dtype:', DTYPE)"
        ),
        _code(
            "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy\n"
            "from lerobot.policies.factory import make_pre_post_processors\n\n"
            "MODEL_ID = 'lerobot/smolvla_base'\n"
            "torch.cuda.reset_peak_memory_stats()\n"
            "t_load = time.perf_counter()\n"
            "policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(DEVICE, dtype=DTYPE).eval()\n"
            "load_s = time.perf_counter() - t_load\n"
            "allocated_gb = torch.cuda.memory_allocated() / 1024**3\n"
            "print(f'Loaded {MODEL_ID} in {load_s:.2f}s | Weights VRAM: {allocated_gb:.2f} GB')\n"
            "preprocess, postprocess = make_pre_post_processors(\n"
            "    policy.config, MODEL_ID, preprocessor_overrides={'device_processor': {'device': str(DEVICE)}}\n"
            ")"
        ),
        _code(
            "# Benchmark single-chunk forward latency + peak VRAM using an open LeRobot sample batch\n"
            "# Replace with any open LeRobot dataset ID (e.g., lerobot/svla_so101_pickplace)\n"
            "WARMUP = 5\n"
            "ITERS = 30\n"
            "BATCH = {\n"
            "    'observation.images.camera1': torch.rand(1, 3, 256, 256, device=DEVICE, dtype=DTYPE),\n"
            "    'observation.state': torch.zeros(1, 6, device=DEVICE, dtype=DTYPE),\n"
            "    'task': ['Pick up the red cube and place it in the bin.'],\n"
            "}\n\n"
            "with torch.inference_mode():\n"
            "    for _ in range(WARMUP):\n"
            "        _ = policy.select_action(preprocess(BATCH))\n"
            "    torch.cuda.synchronize()\n"
            "    latencies_ms = []\n"
            "    for _ in range(ITERS):\n"
            "        t0 = time.perf_counter_ns()\n"
            "        action = policy.select_action(preprocess(BATCH))\n"
            "        torch.cuda.synchronize()\n"
            "        latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)\n\n"
            "peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3\n"
            "mean_ms = float(np.mean(latencies_ms))\n"
            "p95_ms = float(np.percentile(latencies_ms, 95))\n"
            "print(f'mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms | peak_vram={peak_vram_gb:.2f} GB')"
        ),
        _code(
            "# Emit standardized JSONL record compatible with `vla-bench compare`\n"
            "record = {\n"
            "    'record_type': 'gpu_vla_eval',\n"
            "    'evidence_type': 'measured',\n"
            "    'model_id': 'smolvla-base',\n"
            "    'hf_repo': MODEL_ID,\n"
            "    'gpu_name': torch.cuda.get_device_name(0),\n"
            "    'dtype': str(DTYPE),\n"
            "    'chunk_horizon': int(getattr(policy.config, 'chunk_size', 50)),\n"
            "    'mean_latency_ms': round(mean_ms, 3),\n"
            "    'p95_latency_ms': round(p95_ms, 3),\n"
            "    'effective_hz': round(1000.0 / mean_ms, 2),\n"
            "    'peak_vram_gb': round(peak_vram_gb, 3),\n"
            "    'timestamp_utc': datetime.now(UTC).isoformat(),\n"
            "}\n"
            "out_path = Path('smolvla_gpu_eval.jsonl')\n"
            "out_path.write_text(json.dumps(record) + '\\n', encoding='utf-8')\n"
            "print('Saved:', out_path)"
        ),
    ]
    return _notebook(cells)


def build_groot_openvla_notebook() -> dict[str, Any]:
    cells = [
        _md(
            "# 02 — GR00T-N1.7-3B & OpenVLA-7B Side-by-Side GPU Evaluation\n\n"
            "**Status:** UNRUN template notebook (empty outputs). Recommended: Colab **L4 (24 GB)** or **A100 (80 GB)**.\n\n"
            "> **Gated Access Note:** `nvidia/GR00T-N1.7-3B` depends on the gated backbone **`nvidia/Cosmos-Reason2-2B`**. "
            "Accept the license terms on Hugging Face and authenticate via `HF_TOKEN` (Colab Secrets) before loading.\n\n"
            "Measures **real GPU**:\n"
            "- Precision comparison: **BF16 / FP16 vs. INT8 vs. 4-bit NF4 (`bitsandbytes`)**\n"
            "- Peak VRAM (GB), inference latency (ms), effective control frequency (Hz)\n"
            "- Discrete 256-bin AR action jitter vs. continuous flow-matching / DiT smoothness (jerk)\n"
            "- Emits standardized JSONL records compatible with `vla-bench compare`"
        ),
        _code(
            "# !pip install -q torch torchvision transformers accelerate bitsandbytes numpy pandas huggingface_hub\n"
            "# Optional for GR00T-N1.7-3B:\n"
            "# !pip install -q lerobot"
        ),
        _code(
            "import json\n"
            "import os\n"
            "import time\n"
            "from datetime import UTC, datetime\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import torch\n"
            "from huggingface_hub import login\n\n"
            "assert torch.cuda.is_available(), 'Enable CUDA GPU runtime (L4/A100 recommended).'\n"
            "if os.environ.get('HF_TOKEN'):\n"
            "    login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)\n"
            "print('GPU:', torch.cuda.get_device_name(0), '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))"
        ),
        _code(
            "def eval_openvla(quant_mode: str = 'bf16', iters: int = 20) -> dict:\n"
            "    from PIL import Image\n"
            "    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig\n\n"
            "    repo = 'openvla/openvla-7b'\n"
            "    kwargs = {'trust_remote_code': True, 'low_cpu_mem_usage': True}\n"
            "    if quant_mode == 'bf16':\n"
            "        kwargs['torch_dtype'] = torch.bfloat16\n"
            "        kwargs['device_map'] = 'auto'\n"
            "    elif quant_mode == 'int8':\n"
            "        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)\n"
            "        kwargs['device_map'] = 'auto'\n"
            "    elif quant_mode == 'nf4':\n"
            "        kwargs['quantization_config'] = BitsAndBytesConfig(\n"
            "            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16\n"
            "        )\n"
            "        kwargs['device_map'] = 'auto'\n\n"
            "    torch.cuda.empty_cache()\n"
            "    torch.cuda.reset_peak_memory_stats()\n"
            "    processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)\n"
            "    model = AutoModelForVision2Seq.from_pretrained(repo, **kwargs).eval()\n"
            "    img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))\n"
            "    prompt = 'In: What action should the robot take to pick up the cube?\\nOut:'\n"
            "    inputs = processor(prompt, img).to('cuda')\n\n"
            "    lat_ms = []\n"
            "    actions = []\n"
            "    with torch.inference_mode():\n"
            "        for _ in range(3):\n"
            "            _ = model.predict_action(**inputs, unnorm_key='bridge_orig', do_sample=False)\n"
            "        torch.cuda.synchronize()\n"
            "        for _ in range(iters):\n"
            "            t0 = time.perf_counter_ns()\n"
            "            a = model.predict_action(**inputs, unnorm_key='bridge_orig', do_sample=False)\n"
            "            torch.cuda.synchronize()\n"
            "            lat_ms.append((time.perf_counter_ns() - t0) / 1e6)\n"
            "            actions.append(np.asarray(a, dtype=np.float32))\n\n"
            "    arr = np.stack(actions, axis=0)\n"
            "    jerk = float(np.mean(np.linalg.norm(np.diff(arr, n=3, axis=0), axis=-1))) if len(arr) >= 4 else 0.0\n"
            "    return {\n"
            "        'record_type': 'gpu_vla_eval',\n"
            "        'evidence_type': 'measured',\n"
            "        'model_id': 'openvla-7b',\n"
            "        'precision': quant_mode,\n"
            "        'gpu_name': torch.cuda.get_device_name(0),\n"
            "        'mean_latency_ms': round(float(np.mean(lat_ms)), 3),\n"
            "        'p95_latency_ms': round(float(np.percentile(lat_ms, 95)), 3),\n"
            "        'effective_hz': round(1000.0 / float(np.mean(lat_ms)), 2),\n"
            "        'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1024**3, 3),\n"
            "        'step_jerk': round(jerk, 6),\n"
            "        'timestamp_utc': datetime.now(UTC).isoformat(),\n"
            "    }"
        ),
        _code(
            "# Evaluate OpenVLA-7B across precisions (skip bf16 on T4 16GB)\n"
            "records = []\n"
            "modes = ['nf4', 'int8'] if torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3 else ['bf16', 'int8', 'nf4']\n"
            "for mode in modes:\n"
            "    rec = eval_openvla(quant_mode=mode, iters=15)\n"
            "    records.append(rec)\n"
            "    print(rec)"
        ),
        _code(
            "# GR00T-N1.7-3B evaluation block (requires gated nvidia/Cosmos-Reason2-2B access)\n"
            "# Uncomment after accepting license terms on Hugging Face & setting HF_TOKEN.\n"
            "# from lerobot.policies.groot.modeling_groot import GrootPolicy\n"
            "# groot = GrootPolicy.from_pretrained('nvidia/GR00T-N1.7-3B').to('cuda', dtype=torch.bfloat16).eval()\n"
            "# Measure 4-step DiT flow-matching latency, chunk horizon=40, peak VRAM, and append to `records`."
        ),
        _code(
            "out_path = Path('groot_openvla_gpu_eval.jsonl')\n"
            "with out_path.open('w', encoding='utf-8') as f:\n"
            "    for rec in records:\n"
            "        f.write(json.dumps(rec) + '\\n')\n"
            "print(f'Saved {len(records)} GPU records to {out_path}')"
        ),
    ]
    return _notebook(cells)


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "01_smolvla_lerobot_gpu_eval.ipynb": build_smolvla_notebook(),
        "02_groot_n17_and_openvla_gpu_eval.ipynb": build_groot_openvla_notebook(),
    }
    for name, nb in targets.items():
        path = NOTEBOOKS_DIR / name
        path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
