import pytest

from vla_bench.specs import load_hardware, load_models


def test_models_registry_contains_expected_vlas() -> None:
    reg = load_models()
    ids = {m.id for m in reg.models}
    assert {"octo-small", "octo-base", "smolvla-base", "groot-n1.7-3b", "openvla-7b"} <= ids

    groot = reg.get("groot-n1.7-3b")
    assert groot.gated is True
    assert groot.gated_note is not None
    assert "Cosmos-Reason2-2B" in groot.gated_note
    assert groot.action_head_type == "flow_matching"

    smolvla = reg.get("smolvla-base")
    assert smolvla.supports_async_chunking is True
    assert smolvla.action_horizon == 50
    assert abs(smolvla.total_params_b - 0.45) < 1e-6

    octo_small = reg.get("octo-small")
    assert octo_small.resident_params_b > octo_small.total_params_b
    assert abs(octo_small.total_params_b - 0.027) < 1e-6

    openvla = reg.get("openvla-7b")
    assert openvla.action_head_type == "discrete_ar"
    assert openvla.action_horizon == 1


def test_hardware_registry_contains_expected_targets() -> None:
    reg = load_hardware()
    ids = {h.id for h in reg.hardware}
    assert {
        "local_cpu",
        "jetson_orin_nano_8gb",
        "jetson_agx_orin_64gb",
        "nvidia_t4_16gb",
        "nvidia_l4_24gb",
        "nvidia_a100_80gb",
    } <= ids

    t4 = reg.get("nvidia_t4_16gb")
    assert t4.supports_bf16_tensor_core is False
    assert t4.usable_memory_gb < t4.memory_gb


def test_unknown_registry_ids_raise_key_error() -> None:
    with pytest.raises(KeyError):
        load_models().get("nonexistent-vla")
    with pytest.raises(KeyError):
        load_hardware().get("nonexistent-gpu")
