# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Edge executor boundary adapter for LWD output contracts.

  1. A normal ``None`` result becomes an empty output for native harvesting.
  2. Token-ID DOWN and DISABLE_DOWN batches bypass worker execution;
     BypassFuture carries the C2E token rows through normal delivery.
  3. Every other attribute and call delegates to the wrapped executor.

Stub/future classes stay nested so callers depend only on this proxy.
"""

from __future__ import annotations

from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag


class LwdEdgeExecutorProxy:
    """executor 边界代理(边引擎装配期包裹 model_executor)。"""

    class StubModelOutput:
        """Minimal output shape shared by empty and token-passthrough rows."""

        __slots__ = ("req_ids", "sampled_token_ids")

        def __init__(self, req_ids, sampled_token_ids) -> None:
            self.req_ids = req_ids
            self.sampled_token_ids = sampled_token_ids

    class NoneSafeFuture:
        """future 适配:仅当底层正常完成且结果为 None 时替换为空占位;
        异常原样穿透,不吞执行失败。"""

        __slots__ = ("_fut",)

        def __init__(self, fut) -> None:
            self._fut = fut

        def result(self, timeout=None):
            result = self._fut.result(timeout)
            return (
                result
                if result is not None
                else LwdEdgeExecutorProxy.EMPTY_MODEL_OUTPUT
            )

        def __getattr__(self, name):
            return getattr(self._fut, name)

    class BypassFuture:
        """Completed future carrying token rows without worker execution."""

        __slots__ = ("_value",)

        def __init__(self, value) -> None:
            self._value = value

        def result(self, timeout=None):
            return self._value

    # 空占位(无输出批的 None 兜底);类级单例,收割路径按值判空即可
    EMPTY_MODEL_OUTPUT = StubModelOutput((), ())

    def __init__(self, inner) -> None:
        self._inner = inner

    def execute_model(self, scheduler_output, *args, **kwargs):
        bypass = LwdControlDiag.bypass_unembed_rows(
            getattr(scheduler_output, "lwd_batch", None)
        )
        if bypass is not None:
            req_ids, sampled = bypass
            return self.BypassFuture(self.StubModelOutput(req_ids, sampled))
        return self.NoneSafeFuture(
            self._inner.execute_model(scheduler_output, *args, **kwargs)
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)
