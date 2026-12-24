from pathlib import Path

from vla_bench.results import load_all_results, read_jsonl, summarize_by_kind, write_jsonl


def test_jsonl_roundtrip_and_grouping(tmp_path: Path) -> None:
    records = [
        {"record_type": "action_head_bench", "head_id": "flow_matching_k4", "mean_latency_ms": 1.2},
        {"record_type": "control_loop_sim", "mode": "async", "effective_hz": 45.0},
    ]
    path = write_jsonl(tmp_path / "run_01.jsonl", records)
    loaded = read_jsonl(path)
    assert loaded == records

    agg = load_all_results(tmp_path)
    assert len(agg) == 2
    assert agg[0]["source_file"] == "run_01.jsonl"

    grouped = summarize_by_kind(agg)
    assert set(grouped.keys()) == {"action_head_bench", "control_loop_sim"}
