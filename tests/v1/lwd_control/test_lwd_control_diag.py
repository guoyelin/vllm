# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LwdControlDiag 测试:开关语义、旁路载荷提取、spec 观测累计。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag


def test_switches_strict_one_and_live_read(monkeypatch):
    """开关严格 == "1",按调用现读(进程内改 env 即时生效)。"""
    monkeypatch.delenv("VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_LWD_DISABLE_DOWN", raising=False)
    assert LwdControlDiag.token_passthrough_enabled() is False
    assert LwdControlDiag.disable_down_enabled() is False
    # 非 "1" 一律 False
    monkeypatch.setenv("VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE", "true")
    assert LwdControlDiag.token_passthrough_enabled() is False
    # 现读语义 + OR 关系
    monkeypatch.setenv("VLLM_ASCEND_LWD_DISABLE_DOWN", "1")
    assert LwdControlDiag.disable_down_enabled() is True
    assert LwdControlDiag.token_passthrough_enabled() is True
    monkeypatch.setenv("VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE", "1")
    assert LwdControlDiag.token_passthrough_enabled() is True


def _outputs(rows: dict[str, list[int]], finished=()):
    """伪 engine_core_outputs:{0: EngineCoreOutputs(outputs, finished)}。"""
    outputs = [
        SimpleNamespace(request_id=rid, new_token_ids=toks, finish_reason=None)
        for rid, toks in rows.items()
    ]
    return {0: SimpleNamespace(outputs=outputs, finished_requests=list(finished))}


def test_bypass_token_payload_aligned_rows():
    """SKIP_SAMPLE 载荷:按 c2e 行集对齐,缺席行补空。"""
    outputs = _outputs({"a": [1, 2], "b": [3]})
    payload = LwdControlDiag.bypass_token_payload(["a", "zzz"], outputs)
    assert payload == [[1, 2], []]


def test_direct_down_rows_pads_finished():
    """Direct DOWN includes token rows and finish-only rows; empty steps emit none."""
    outputs = _outputs({"a": [7]}, finished=["b"])
    rows = LwdControlDiag.direct_down_rows(outputs)
    assert rows == {"a": [7], "b": []}
    assert LwdControlDiag.direct_down_rows(_outputs({})) == {}


def test_spec_observation_accumulates_native_formula():
    """Spec 观测按原生口径累计:draft += len(spec_ids),
    accepted += len(generated) - 1;未知/已终结请求跳过。"""
    diag = LwdControlDiag()
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [1, 2, 3], "gone": [9], "fin": [9]}
    )
    model_output = SimpleNamespace(
        sampled_token_ids=[[0, 4, 5, 6]],
        req_id_to_index={"a": 0},
    )
    requests = {
        "a": SimpleNamespace(is_finished=lambda: False),
        "fin": SimpleNamespace(is_finished=lambda: True),
    }
    diag.observe_spec_acceptance(scheduler_output, model_output, requests)
    # a: draft 3, accepted = len([0,4,5,6]) - 1 = 3;gone 未知/fin 已终结不计
    assert diag._spec_draft_tokens == 3
    assert diag._spec_accepted == 3
    # 无 spec token 的步:零开销返回
    diag.observe_spec_acceptance(
        SimpleNamespace(scheduled_spec_decode_tokens={}), model_output, requests
    )
    assert diag._spec_draft_tokens == 3


def test_bypass_unembed_rows_uses_structural_token_contract():
    """Zero-hidden UNEMBED token rows bypass without an environment switch."""
    try:
        from vllm.v1.core.sched.output import (
            LwdBatch,
            LwdBatchType,
            LwdUnembedBatch,
        )
    except Exception:  # pragma: no cover - py<3.10 lightweight environment
        pytest.skip("sched.output is unavailable (requires Python>=3.10)")

    batch = LwdBatch(
        batch_type=LwdBatchType.LWD_UNEMBED,
        seqno=-1,
        batch_meta=LwdUnembedBatch(
            req_ids=["mtp", "finish"],
            num_accept_tokens=[3, 0],
            recv_num_elements=0,
            token_ids=[[1, 2, 3], []],
        ),
    )
    assert LwdControlDiag.bypass_unembed_rows(batch) == (
        ["mtp", "finish"],
        [[1, 2, 3], []],
    )
    assert LwdControlDiag.bypass_unembed_rows(None) is None

    batch.batch_meta.recv_num_elements = 8
    assert LwdControlDiag.bypass_unembed_rows(batch) is None
    batch.batch_meta.recv_num_elements = 0
    batch.batch_meta.token_ids = []
    assert LwdControlDiag.bypass_unembed_rows(batch) is None

    batch.batch_meta.token_ids = [[1]]
    with pytest.raises(ValueError, match="one row per req_id: 1 rows != 2 requests"):
        LwdControlDiag.bypass_unembed_rows(batch)
