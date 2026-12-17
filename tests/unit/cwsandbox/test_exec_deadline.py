# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Execution budgets are enforced by the StreamExec transport deadline."""

import asyncio
import time
from contextlib import suppress
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from google.rpc import error_details_pb2, status_pb2

from cwsandbox import Sandbox, SandboxStreamInterruptedError
from cwsandbox._proto import sandbox_pb2
from cwsandbox._sandbox import _exec_stream_error, _PreparedDataPlaneCall, _translate_rpc_error
from cwsandbox.exceptions import SandboxError, SandboxTimeoutError


class DeadlineCall:
    """A transport double that honors the supplied deadline."""

    def __init__(
        self,
        timeout,
        *,
        duration=0.1,
        output=False,
        unavailable=False,
        expired_status=grpc.StatusCode.DEADLINE_EXCEEDED,
    ):
        self.deadline = time.monotonic() + timeout if timeout is not None else None
        self.duration = duration
        self.output = output
        self.unavailable = unavailable
        self.expired_status = expired_status
        self.cancel = MagicMock()

    async def responses(self):
        if self.output:
            yield sandbox_pb2.ExecStreamResponse(
                output=sandbox_pb2.ExecStreamOutput(
                    stream=sandbox_pb2.ExecStreamOutput.STREAM_STDOUT, data=b"started\n"
                )
            )
        remaining = max(0, self.deadline - time.monotonic()) if self.deadline else None
        try:
            await asyncio.wait_for(asyncio.sleep(self.duration), timeout=remaining)
        except TimeoutError:
            raise grpc.aio.AioRpcError(self.expired_status, (), (), "deadline exceeded") from None
        if self.unavailable:
            raise grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, (), (), "try again")
        yield sandbox_pb2.ExecStreamResponse(exit=sandbox_pb2.ExecStreamExit(exit_code=0))

    def __aiter__(self):
        return self.responses()


def sandbox_with_transport(
    *,
    duration=0.1,
    output=False,
    unavailable=False,
    expired_status=grpc.StatusCode.DEADLINE_EXCEEDED,
):
    sandbox = Sandbox()
    sandbox._sandbox_id = "test-sandbox"
    calls = []

    def stream(**kwargs):
        call = DeadlineCall(
            kwargs["timeout"],
            duration=duration,
            output=output,
            unavailable=unavailable,
            expired_status=expired_status,
        )
        calls.append(call)
        return call

    prepared = MagicMock(
        spec=_PreparedDataPlaneCall, metadata=(), is_direct=unavailable, stub=MagicMock()
    )
    prepared.stub.StreamExec.side_effect = stream
    prepared.release = AsyncMock()
    prepared.discard = AsyncMock()
    sandbox._prepare_streaming_call = AsyncMock(return_value=prepared)
    return sandbox, prepared, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("output", [False, True])
# grpcio can report a deadline that fires while a stdin frame is being sent as a
# local INTERNAL ("Internal error from Core") instead of DEADLINE_EXCEEDED.
@pytest.mark.parametrize(
    "expired_status", [grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.INTERNAL]
)
async def test_exec_deadline_expires_before_command_finishes(binary, output, expired_status):
    sandbox, prepared, calls = sandbox_with_transport(output=output, expired_status=expired_status)
    stdout, stderr = asyncio.Queue(), asyncio.Queue()
    with pytest.raises(SandboxTimeoutError):
        if binary:
            await sandbox._exec_streaming_binary_async(
                ["sleep", "1"], timeout_seconds=0.02, operation="Execute command"
            )
        else:
            await sandbox._exec_streaming_async(
                ["sleep", "1"], stdout, stderr, timeout_seconds=0.02
            )
    assert 0 < prepared.stub.StreamExec.call_args.kwargs["timeout"] <= 0.02
    calls[0].cancel.assert_called_once()
    if not binary:
        if output:
            assert stdout.get_nowait() == "started\n"
        assert stdout.get_nowait() is None
        assert stderr.get_nowait() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("binary", [False, True])
async def test_internal_error_before_deadline_is_not_a_timeout(binary):
    sandbox, prepared, _ = sandbox_with_transport()
    internal = grpc.aio.AioRpcError(grpc.StatusCode.INTERNAL, (), (), "Internal error from Core")

    class InternalCall(DeadlineCall):
        async def responses(self):
            raise internal
            yield

    prepared.stub.StreamExec.side_effect = lambda **kw: InternalCall(kw["timeout"])
    with pytest.raises(SandboxError) as excinfo:
        if binary:
            await sandbox._exec_streaming_binary_async(
                ["true"], timeout_seconds=10, operation="Execute command"
            )
        else:
            await sandbox._exec_streaming_async(
                ["true"], asyncio.Queue(), asyncio.Queue(), timeout_seconds=10
            )
    assert not isinstance(excinfo.value, SandboxTimeoutError)
    assert isinstance(excinfo.value, SandboxStreamInterruptedError)
    assert excinfo.value.__cause__ is internal
    assert "Internal error from Core" in str(excinfo.value)
    prepared.stub.StreamExec.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "details", ["ping timeout", "keepalive watchdog timeout", "Socket closed", "runner unavailable"]
)
async def test_direct_exec_lost_first_reply_never_replays_submitted_command(details):
    sandbox, prepared, _ = sandbox_with_transport(unavailable=True)
    received = []
    trailers = ()
    delay = None
    if details == "runner unavailable":
        status = status_pb2.Status(code=grpc.StatusCode.UNAVAILABLE.value[0], message=details)
        hint = error_details_pb2.RetryInfo()
        delay = timedelta(seconds=3)
        hint.retry_delay.FromTimedelta(delay)
        status.details.add().Pack(hint)
        trailers = (("grpc-status-details-bin", status.SerializeToString()),)

    def stream(*, request_iterator, timeout, **kwargs):
        class LostReply(DeadlineCall):
            async def responses(self):
                received.append((await anext(request_iterator)).init.command[0])
                raise grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, (), trailers, details)
                yield

        return LostReply(timeout)

    prepared.stub.StreamExec.side_effect = stream
    with pytest.raises(SandboxStreamInterruptedError) as error:
        await sandbox._exec_streaming_async(
            ["charge"], asyncio.Queue(), asyncio.Queue(), timeout_seconds=260
        )
    assert isinstance(error.value.__cause__, grpc.aio.AioRpcError)
    assert received == ["charge"]
    assert error.value.retry_delay == delay


@pytest.mark.parametrize("code", ["RUNNER_DRAINING", "RUNNER_UNAVAILABLE", "STREAM_INTERRUPTED"])
def test_interruption_retains_stream_reason(code):
    err = _exec_stream_error("stopping", code)
    assert isinstance(err, SandboxStreamInterruptedError)
    assert err.reason == code


def test_unrelated_internal_errors_keep_their_class():
    internal = grpc.aio.AioRpcError(grpc.StatusCode.INTERNAL, (), (), "Internal error from Core")
    assert type(_translate_rpc_error(internal)) is SandboxError
    server = grpc.aio.AioRpcError(grpc.StatusCode.INTERNAL, (), (), "server error")
    assert type(_translate_rpc_error(server, exec_stream=True)) is SandboxError


@pytest.mark.asyncio
async def test_initial_readiness_wait_does_not_consume_exec_budget():
    sandbox, prepared, _ = sandbox_with_transport(duration=0)

    async def prepare():
        await asyncio.sleep(0.03)
        return prepared

    sandbox._prepare_streaming_call.side_effect = prepare
    result = await sandbox._exec_streaming_async(
        ["true"], asyncio.Queue(), asyncio.Queue(), timeout_seconds=0.02
    )
    assert result.returncode == 0
    assert 0.01 < prepared.stub.StreamExec.call_args.kwargs["timeout"] <= 0.02


@pytest.mark.asyncio
async def test_reconnect_cannot_reset_execution_budget():
    sandbox, prepared, calls = sandbox_with_transport(duration=0.01, unavailable=True)
    attempts = 0

    async def prepare():
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            await asyncio.sleep(0.1)
        return prepared

    sandbox._prepare_streaming_call.side_effect = prepare
    stdout, stderr = asyncio.Queue(), asyncio.Queue()
    with pytest.raises(SandboxTimeoutError, match="reconnecting"):
        await sandbox._exec_streaming_async(["true"], stdout, stderr, timeout_seconds=0.04)
    assert attempts == 2
    assert len(calls) == 1
    assert stdout.get_nowait() is None
    assert stderr.get_nowait() is None


@pytest.mark.asyncio
async def test_retry_uses_remaining_execution_budget():
    sandbox, prepared, calls = sandbox_with_transport(duration=0.01, unavailable=True)
    attempts = 0

    async def prepare():
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            await asyncio.sleep(0.01)
            prepared.stub.StreamExec.side_effect = lambda **kw: DeadlineCall(
                kw["timeout"], duration=0
            )
        return prepared

    sandbox._prepare_streaming_call.side_effect = prepare
    result = await sandbox._exec_streaming_async(
        ["true"], asyncio.Queue(), asyncio.Queue(), timeout_seconds=1
    )
    assert result.returncode == 0
    assert len(calls) == 1
    assert prepared.stub.StreamExec.call_count == 2
    first, second = prepared.stub.StreamExec.call_args_list
    assert 0 < second.kwargs["timeout"] < first.kwargs["timeout"] <= 1


@pytest.mark.asyncio
async def test_cancelled_exec_cancels_transport_and_closes_streams():
    sandbox, _, calls = sandbox_with_transport(duration=10)
    stdout, stderr = asyncio.Queue(), asyncio.Queue()
    task = asyncio.create_task(
        sandbox._exec_streaming_async(["sleep", "10"], stdout, stderr, timeout_seconds=20)
    )
    while not calls:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    calls[0].cancel.assert_called_once()
    assert stdout.get_nowait() is None
    assert stderr.get_nowait() is None


@pytest.mark.asyncio
async def test_binary_preparation_is_bounded_by_deadline():
    sandbox, prepared, _ = sandbox_with_transport()
    cancelled = asyncio.Event()

    async def prepare():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    sandbox._prepare_streaming_call.side_effect = prepare
    with pytest.raises(SandboxTimeoutError):
        await asyncio.wait_for(
            sandbox._exec_streaming_binary_async(
                ["true"], timeout_seconds=0.02, operation="Read file"
            ),
            timeout=1,
        )
    assert cancelled.is_set()
    prepared.stub.StreamExec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_reconnect", [False, True])
async def test_binary_retry_preserves_deadline(slow_reconnect):
    sandbox, prepared, calls = sandbox_with_transport(duration=0.01, unavailable=True)
    attempts = 0

    async def prepare():
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            await asyncio.sleep(1 if slow_reconnect else 0.01)
            prepared.stub.StreamExec.side_effect = lambda **kw: DeadlineCall(
                kw["timeout"], duration=0
            )
        return prepared

    sandbox._prepare_streaming_call.side_effect = prepare
    with patch("cwsandbox._sandbox._is_runner_shard_retiring_error", return_value=True):
        operation = sandbox._exec_streaming_binary_async(
            ["true"], timeout_seconds=0.2, operation="Read file"
        )
        if slow_reconnect:
            with pytest.raises(SandboxTimeoutError, match="connecting"):
                await asyncio.wait_for(operation, timeout=2)
        else:
            assert (await operation)[0] == 0
            first, second = prepared.stub.StreamExec.call_args_list
            assert 0 < second.kwargs["timeout"] < first.kwargs["timeout"] <= 0.2
    assert attempts == 2
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_exec", [False, True])
async def test_exec_cleans_up_pending_stdin_read(cancel_exec):
    sandbox, prepared, _ = sandbox_with_transport()
    stdin = asyncio.Queue()
    baseline = asyncio.all_tasks()
    sender = None

    class StdinCall(DeadlineCall):
        async def responses(self):
            yield sandbox_pb2.ExecStreamResponse(ready=sandbox_pb2.ExecStreamReady())
            async for response in super().responses():
                yield response

    async def consume_requests(iterator):
        async for _ in iterator:
            pass

    def stream(**kwargs):
        nonlocal sender
        sender = asyncio.create_task(consume_requests(kwargs["request_iterator"]))
        call = StdinCall(kwargs["timeout"], duration=10)
        call.cancel.side_effect = sender.cancel
        return call

    prepared.stub.StreamExec.side_effect = stream
    task = asyncio.create_task(
        sandbox._exec_streaming_async(
            ["cat"],
            asyncio.Queue(),
            asyncio.Queue(),
            stdin_queue=stdin,
            timeout_seconds=1 if cancel_exec else 0.05,
        )
    )
    try:
        if cancel_exec:

            async def wait_for_stdin():
                while not stdin._getters:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_stdin(), timeout=1)
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel_exec else SandboxTimeoutError):
            await asyncio.wait_for(task, timeout=2)
        assert sender is not None
        with suppress(asyncio.CancelledError):
            await sender
        assert not stdin._getters
        assert not (asyncio.all_tasks() - baseline)
    finally:
        remaining = asyncio.all_tasks() - baseline
        for pending in remaining:
            pending.cancel()
        await asyncio.gather(*remaining, return_exceptions=True)
