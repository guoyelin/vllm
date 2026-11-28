# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic wakeup-mode tests with an external fake UCX link."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

import pytest

from vllm.v1.lwd_comm.data_comm import ucx_link
from vllm.v1.lwd_comm.data_comm.ucx_channel import LwdUcxChannel, LwdUcxConfig
from vllm.v1.lwd_comm.data_comm.ucx_ucp import (
    _UCP_FEATURE_TAG,
    _UCP_FEATURE_WAKEUP,
    _UCS_OK,
)


class _FakeLink:
    def __init__(self, session: int = 1, *, immediate_send: bool = True) -> None:
        self.adopted = threading.Event()
        self.wait_entered = threading.Event()
        self.closed = threading.Event()
        self.wait_gate: threading.Event | None = None
        self.wait_error: RuntimeError | None = None
        self.wait_error_when = lambda: False
        self.complete_on_progress = False
        self.peer_session = session
        self.peer_max_msg = 1 << 20
        self.peer_n_slots = 0
        self.peer_put_thresh = 0
        self.signal_count = 0
        self.progress_calls = 0
        self.close_thread: int | None = None
        self.sent_tags: list[int] = []
        self._wake = threading.Event()
        self._immediate_send = immediate_send
        self._next_request = 1
        self._sends: deque[tuple[int, Any]] = deque()

    def send_nb(self, addr: int, length: int, tag: int, cb: Any) -> int:
        self.sent_tags.append(tag)
        if self._immediate_send:
            return 0
        request = self._next_request
        self._next_request += 1
        self._sends.append((request, cb))
        return request

    def request_free(self, request: int) -> None:
        pass

    def progress(self) -> int:
        self.progress_calls += 1
        if self.complete_on_progress and self._sends:
            request, cb = self._sends.popleft()
            cb(request, _UCS_OK, None)
            return 1
        return 0

    def wait(self) -> None:
        self.wait_entered.set()
        try:
            if self.wait_error is not None and self.wait_error_when():
                raise self.wait_error
            if self.wait_gate is not None:
                assert self.wait_gate.wait(timeout=2.0)
            if not self._wake.wait(timeout=2.0):
                raise TimeoutError("fake UCX wait was not signalled")
            self._wake.clear()
        finally:
            self.wait_entered.clear()

    def signal(self) -> None:
        self.signal_count += 1
        self._wake.set()

    def close(self) -> None:
        self.close_thread = threading.get_ident()
        self.closed.set()


def _channel() -> LwdUcxChannel:
    return LwdUcxChannel(
        LwdUcxConfig(
            block_mb=1,
            n_blocks=2,
            pool_staging=True,
            progress_mode="wakeup",
        ),
        name="wakeup-test",
    )


def _adopt(channel: LwdUcxChannel, link: _FakeLink) -> None:
    channel._submit_link(link)  # type: ignore[arg-type]
    assert link.adopted.wait(timeout=2.0)
    assert channel.wait_ready(timeout=2.0)


def test_pre_first_link_task_waits_then_completes() -> None:
    channel = _channel()
    link = _FakeLink()
    try:
        op = channel.send_bytes(7, b"abc")
        assert not op.done()

        _adopt(channel, link)

        assert op.wait(timeout=2.0).size == 3
    finally:
        channel.close()


def test_queue_submission_signals_waiting_worker() -> None:
    channel = _channel()
    link = _FakeLink()
    try:
        _adopt(channel, link)
        assert link.wait_entered.wait(timeout=2.0)

        op = channel.send_bytes(7, b"abc")

        assert op.wait(timeout=2.0).size == 3
        assert link.signal_count == 1
    finally:
        channel.close()


def test_signal_before_actual_wait_is_not_lost() -> None:
    channel = _channel()
    link = _FakeLink()
    link.wait_gate = threading.Event()
    try:
        _adopt(channel, link)
        assert link.wait_entered.wait(timeout=2.0)

        op = channel.send_bytes(7, b"abc")
        assert link.signal_count == 1
        assert not op.done()
        link.wait_gate.set()

        assert op.wait(timeout=2.0).size == 3
    finally:
        link.wait_gate.set()
        channel.close()


def test_completion_is_drained_before_next_wait() -> None:
    channel = _channel()
    link = _FakeLink(immediate_send=False)
    link.complete_on_progress = True
    try:
        _adopt(channel, link)
        assert link.wait_entered.wait(timeout=2.0)
        progress_before = link.progress_calls

        op = channel.send_bytes(7, b"abc")
        assert op.wait(timeout=2.0).size == 3
        assert link.wait_entered.wait(timeout=2.0)

        assert link.progress_calls - progress_before == 2
    finally:
        channel.close()


def test_close_wakes_wait_and_io_thread_closes_worker() -> None:
    channel = _channel()
    link = _FakeLink()
    _adopt(channel, link)
    assert link.wait_entered.wait(timeout=2.0)
    io_thread = channel._thread

    channel.close()

    assert link.closed.is_set()
    assert link.close_thread == io_thread.ident
    assert not io_thread.is_alive()
    assert link.signal_count == 1


def test_close_rejects_late_link_and_survives_signal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = _channel()
    late = _FakeLink(session=2)
    signal_attempted = threading.Event()

    def fail_signal() -> None:
        signal_attempted.set()
        raise RuntimeError("signal boom")

    def submit_after_close_starts() -> None:
        assert signal_attempted.wait(timeout=2.0)
        channel._submit_link(late)  # type: ignore[arg-type]

    monkeypatch.setattr(channel, "_signal_io", fail_signal)
    producer = threading.Thread(target=submit_after_close_starts)
    channel._sup_thread = producer
    producer.start()

    channel.close()

    assert late.closed.is_set()
    assert late.adopted.is_set()
    assert late.close_thread == producer.ident
    assert not producer.is_alive()
    assert channel._linkq.empty()
    assert not channel._thread.is_alive()

    channel.close()


def test_reconnect_submission_wakes_and_adopts_new_worker() -> None:
    channel = _channel()
    first = _FakeLink(session=1)
    second = _FakeLink(session=2)
    try:
        _adopt(channel, first)
        assert first.wait_entered.wait(timeout=2.0)

        _adopt(channel, second)

        assert first.closed.is_set()
        assert first.close_thread == channel._thread.ident
        assert second.wait_entered.wait(timeout=2.0)
        op = channel.send_bytes(9, b"new")
        assert op.wait(timeout=2.0).size == 3
        assert second.sent_tags == [9]
    finally:
        channel.close()


def test_wait_error_fails_pending_operation_and_stops_channel() -> None:
    channel = _channel()
    link = _FakeLink(immediate_send=False)
    link.wait_error = RuntimeError("wait boom")
    link.wait_error_when = lambda: bool(channel._send_reqs)
    try:
        _adopt(channel, link)
        assert link.wait_entered.wait(timeout=2.0)

        op = channel.send_bytes(7, b"abc")
        with pytest.raises(RuntimeError, match="wait boom"):
            op.wait(timeout=2.0)

        assert link.closed.wait(timeout=2.0)
        assert channel.broken
        assert not channel._thread.is_alive()
    finally:
        channel.close()


class _FakeUcp:
    def __init__(self) -> None:
        self.features: list[int] = []

    def ucp_config_read(self, env: Any, filename: Any, config: Any) -> int:
        config._obj.value = 1
        return _UCS_OK

    def ucp_config_release(self, config: Any) -> None:
        pass

    def ucp_init_version(
        self, major: int, minor: int, params: Any, config: Any, context: Any
    ) -> int:
        self.features.append(params._obj.features)
        context._obj.value = 11
        return _UCS_OK

    def ucp_worker_create(self, context: Any, params: Any, worker: Any) -> int:
        worker._obj.value = 22
        return _UCS_OK

    def ucp_worker_destroy(self, worker: Any) -> None:
        pass

    def ucp_cleanup(self, context: Any) -> None:
        pass


class _LinkOwner:
    def __init__(self, progress_mode: str) -> None:
        self._progress_mode = progress_mode
        self._put_thresh = 0
        self._uct_config: dict[str, str] = {}


@pytest.mark.parametrize(
    ("progress_mode", "expected_features"),
    [
        ("poll", _UCP_FEATURE_TAG),
        ("wakeup", _UCP_FEATURE_TAG | _UCP_FEATURE_WAKEUP),
    ],
)
def test_wakeup_feature_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, progress_mode: str, expected_features: int
) -> None:
    ucp = _FakeUcp()
    monkeypatch.setattr(ucx_link, "_require_ucp", lambda: ucp)

    link = ucx_link._UcxLink(_LinkOwner(progress_mode))
    try:
        assert ucp.features == [expected_features]
    finally:
        link.close()
