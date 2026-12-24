"""FastAPI service exposing VLA specs, analytical edge-fit checks, and measured results."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vla_bench import __version__
from vla_bench.feasibility import EdgeFitEstimate, evaluate_edge_fit
from vla_bench.results import DEFAULT_RESULTS_DIR, load_all_results, summarize_by_kind
from vla_bench.specs import Precision, load_hardware, load_models

app = FastAPI(
    title="Physical AI VLA Benchmark API",
    version=__version__,
    description=(
        "Exposes verified VLA model specs, analytical edge memory feasibility estimates, "
        "and measured local CPU benchmark results."
    ),
)


class EdgeFitRequest(BaseModel):
    model_id: str
    hardware_id: str
    precision: Precision = "fp16"
    batch_size: int = Field(default=1, ge=1, le=64)
    include_external_encoder: bool = True


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "physical-ai-vla-bench", "version": __version__}


@app.get("/models")
def list_models() -> dict[str, object]:
    registry = load_models()
    hw_registry = load_hardware()
    return {
        "models": [m.model_dump() for m in registry.models],
        "hardware": [h.model_dump() for h in hw_registry.hardware],
    }


@app.post("/edge-fit", response_model=EdgeFitEstimate)
def compute_edge_fit(req: EdgeFitRequest) -> EdgeFitEstimate:
    models = load_models()
    hardware = load_hardware()
    try:
        model = models.get(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        hw = hardware.get(req.hardware_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return evaluate_edge_fit(
        model=model,
        hardware=hw,
        precision=req.precision,
        batch_size=req.batch_size,
        include_external_encoder=req.include_external_encoder,
    )


@app.get("/results")
def get_results(record_type: str | None = None) -> dict[str, object]:
    records = load_all_results(DEFAULT_RESULTS_DIR)
    if record_type:
        records = [r for r in records if r.get("record_type") == record_type]
    grouped = summarize_by_kind(records)
    return {
        "count": len(records),
        "groups": list(grouped.keys()),
        "records": records,
    }
