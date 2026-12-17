# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Exercise the v1 data operations through the Gateway with no direct route required."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest

from cwsandbox import DataPlaneMode, Sandbox, SandboxDefaults
from cwsandbox.exceptions import SandboxExecutionError, SandboxFileError, SandboxTimeoutError
from tests.integration.conftest import retry_on_disconnect

pytestmark = retry_on_disconnect


@pytest.fixture
def gateway_sandbox(sandbox_defaults: SandboxDefaults) -> SandboxDefaults:
    return sandbox_defaults.with_overrides(data_plane_mode=DataPlaneMode.GATEWAY)


async def test_streaming_files_sync_and_async_sources(gateway_sandbox: SandboxDefaults) -> None:
    """A binary payload crosses frame boundaries and a shorter rewrite truncates the file."""
    path = "/tmp/stream.bin"
    parts = [b"\x00\xff", bytes(range(256)) * 8193, b"\x00end"]

    async def chunks() -> AsyncIterator[bytes]:
        for part in parts:
            yield part

    async with Sandbox.run(defaults=gateway_sandbox) as sandbox:
        await sandbox.write_file_streaming(path, chunks(), timeout_seconds=30)
        data = [chunk async for chunk in sandbox.read_file_streaming(path, timeout_seconds=30)]
        assert b"".join(data) == b"".join(parts)

        await sandbox.write_file_streaming(path, iter([b"new", b"\x00"]), timeout_seconds=30)
        assert await sandbox.read_file(path) == b"new\x00"
        await sandbox.write_file_streaming(path, b"", timeout_seconds=30)
        assert await sandbox.read_file(path) == b""
        with pytest.raises(SandboxFileError):
            async for _ in sandbox.read_file_streaming("/tmp/no-such-file", timeout_seconds=10):
                pass


@pytest.mark.skipif(
    os.environ.get("CWSANDBOX_TEST_LONG_EXEC") != "1",
    reason="Set CWSANDBOX_TEST_LONG_EXEC=1 for the long-lived stream checks",
)
@pytest.mark.parametrize("mode", ["quiet", "active"])
def test_long_gateway_exec(gateway_sandbox: SandboxDefaults, mode: str) -> None:
    """Compare a silent stream spanning three ping intervals with periodic output.

    Run each case in its own pytest process when comparing network paths.
    Shared HTTP/2 connections let an active stream mask a quiet stream.
    """
    script = """
import sys, time
for _ in range(20):
    if sys.argv[1] == "active":
        print("tick", flush=True)
    time.sleep(10)
print("done")
"""
    defaults = gateway_sandbox.with_overrides(max_lifetime_seconds=360)
    with Sandbox.run(defaults=defaults) as sandbox:
        sandbox.wait()
        print(f"{datetime.now(UTC).isoformat()} start {mode} sandbox={sandbox.sandbox_id}")
        try:
            result = sandbox.exec(["python", "-c", script, mode], timeout_seconds=260).result(
                timeout=280
            )
        finally:
            print(f"{datetime.now(UTC).isoformat()} end {mode} sandbox={sandbox.sandbox_id}")
        assert result.returncode == 0
        assert result.stdout == ("tick\n" * 20 if mode == "active" else "") + "done\n"


def test_exec_decodes_split_utf8_on_both_streams(gateway_sandbox: SandboxDefaults) -> None:
    """A scalar split across writes survives streaming, on stdout and stderr independently."""
    script = """
import os, time
streams = [(1, '🌐'.encode()), (2, '€'.encode())]
for fd, symbol in streams:
    os.write(fd, b'prefix ' + symbol[:2])
time.sleep(0.2)
for fd, symbol in streams:
    os.write(fd, symbol[2:] + b' suffix\\n')
"""
    with Sandbox.run(defaults=gateway_sandbox) as sandbox:
        process = sandbox.exec(["python", "-c", script], timeout_seconds=15)
        out = "".join(process.stdout)
        err = "".join(process.stderr)
        result = process.result()
        assert result.returncode == 0
        assert out == "prefix 🌐 suffix\n"
        assert err == "prefix € suffix\n"
        assert result.stdout == out
        assert result.stderr == err


async def test_exec_deadline_rejects_late_writes_and_leaves_sandbox_usable(
    gateway_sandbox: SandboxDefaults,
) -> None:
    async with Sandbox.run(defaults=gateway_sandbox) as sandbox:
        await sandbox
        process = sandbox.exec(
            ["sh", "-c", "printf x && exec sleep 30"], stdin=True, timeout_seconds=3
        )
        # A timeout waiting for stdin readiness must not satisfy the deadline check.
        assert await asyncio.wait_for(anext(process.stdout), timeout=8) == "x"
        with pytest.raises(SandboxTimeoutError):
            await asyncio.wait_for(process, timeout=12)
        assert process.stdin is not None
        with pytest.raises(SandboxExecutionError):
            await process.stdin.write(b"too late")
        assert (await sandbox.exec(["printf", "alive"])).stdout == "alive"
        assert sandbox.exec_stats["exec_count"] == 2
        assert sandbox.exec_stats["exec_failures"] == 1
        assert sandbox.exec_stats["exec_completed_ok"] == 1


def test_shell_tty_stdin_output_and_exit(gateway_sandbox: SandboxDefaults) -> None:
    """Drive a real terminal. The transformed output cannot come from terminal echo."""
    with Sandbox.run(defaults=gateway_sandbox) as sandbox:
        sandbox.wait()
        terminal = sandbox.shell(
            ["sh", "-c", 'test -t 0 && test -t 1 && read -r word && printf "tty:%s\\n" "$word"'],
            width=90,
            height=24,
        )
        terminal.stdin.writeline("roundtrip").result(timeout=10)
        assert terminal.result(timeout=20).returncode == 0
        assert b"tty:roundtrip" in b"".join(terminal.output)
