# SPDX-License-Identifier: Apache-2.0
"""Thinker TP factory configuration with CFG safeguards."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang_omni import platforms
from sglang_omni.models.llada2_uni import stages
from sglang_omni.models.llada2_uni.cfg_attention_backend import CFG_ATTENTION_BACKEND


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("algorithm", ["LowConfidence", "LowConfidenceCFG"])
def test_thinker_factory_preserves_tp_and_cfg_configuration(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, tp_rank: int, algorithm: str
) -> None:
    server_args = SimpleNamespace(dllm_algorithm=algorithm, mem_fraction_static=0.5)
    build_args = Mock(return_value=server_args)
    create_scheduler = Mock()
    monkeypatch.setattr(stages, "build_sglang_server_args", build_args)
    monkeypatch.setattr(stages, "create_dllm_thinker_scheduler", create_scheduler)
    monkeypatch.setattr(stages, "register_llada2_uni_cfg", Mock())
    override_args = Mock()
    monkeypatch.setattr(stages, "override_server_args", override_args)
    monkeypatch.setattr(stages, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(device_type="cuda")
    )

    scheduler = stages.create_sglang_dllm_thinker_executor_from_config(
        "model",
        device="cuda",
        gpu_id=tp_rank + 2,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=29500,
        dllm_algorithm=algorithm,
        server_args_overrides={"tp_size": 8, "mem_fraction_static": 0.5},
    )

    assert scheduler is create_scheduler.return_value
    create_scheduler.assert_called_once_with(
        server_args,
        tp_rank + 2,
        tp_rank=tp_rank,
        nccl_port=29500,
        enable_serial_offload=False,
    )
    settings = build_args.call_args.kwargs
    assert settings["tp_size"] == tp_size
    assert settings["disable_cuda_graph"] is True
    assert settings["mem_fraction_static"] == 0.5
    assert settings["dllm_algorithm"] == algorithm
    if algorithm == "LowConfidenceCFG":
        assert settings["attention_backend"] == CFG_ATTENTION_BACKEND
        assert settings["dllm_fdfo"] is False
        override_args.assert_called_once_with(
            server_args,
            "sglang_omni.llada2_uni.cfg_attention",
            attention_backend=CFG_ATTENTION_BACKEND,
        )
    else:
        assert settings["attention_backend"] == "flashinfer"


@pytest.mark.parametrize(
    ("max_seq_len", "override_value", "expected_context_length"),
    [(8192, 4096, 4096), (8192, None, 8192)],
    ids=["replaces-max-seq-len", "null-keeps-max-seq-len"],
)
def test_thinker_factory_accepts_engine_context_length_override(
    monkeypatch: pytest.MonkeyPatch,
    max_seq_len: int,
    override_value: int | None,
    expected_context_length: int,
) -> None:
    captured_context: list[int | None] = []
    captured_overrides: list[dict[str, object]] = []
    server_args = SimpleNamespace(
        dllm_algorithm="LowConfidence", mem_fraction_static=0.5
    )

    def record_server_args(
        model_path: str, context_length: int | None, **overrides: object
    ) -> SimpleNamespace:
        captured_context.append(context_length)
        captured_overrides.append(dict(overrides))
        return server_args

    monkeypatch.setattr(stages, "build_sglang_server_args", record_server_args)
    monkeypatch.setattr(stages, "create_dllm_thinker_scheduler", Mock())
    monkeypatch.setattr(stages, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(device_type="cuda")
    )

    stages.create_sglang_dllm_thinker_executor_from_config(
        "model",
        device="cuda",
        gpu_id=0,
        max_seq_len=max_seq_len,
        server_args_overrides={"context_length": override_value},
    )

    assert captured_context == [expected_context_length]
    assert "context_length" not in captured_overrides[0]
