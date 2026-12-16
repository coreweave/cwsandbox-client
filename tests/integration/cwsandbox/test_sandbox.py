# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Integration tests for cwsandbox._sandbox module.

These tests require a running CWSandbox backend.
Set CWSANDBOX_BASE_URL and CWSANDBOX_API_KEY environment variables before running.
"""

import asyncio
import os
import threading
import time
import uuid
from unittest.mock import patch

import httpx
import pytest
from grpc.aio import UnaryStreamCall

from cwsandbox import (
    DataPlaneMode,
    Endpoint,
    EndpointAuth,
    EndpointKind,
    NetworkOptions,
    PlacementMode,
    ResourceOptions,
    Sandbox,
    SandboxDefaults,
    ScratchVolumeOptions,
    Service,
    ServiceVisibility,
    Session,
    list_runners,
)
from cwsandbox._error_info import (
    CWSANDBOX_HTTPS_SHARE_TOKEN_NOT_SUPPORTED,
    CWSANDBOX_TLS_PASSTHROUGH_ENDPOINTS_NOT_SUPPORTED,
)
from cwsandbox._loop_manager import _LoopManager
from cwsandbox._proto import sandbox_pb2 as streaming_pb2
from cwsandbox._proto import sandbox_pb2_grpc as streaming_pb2_grpc
from cwsandbox._sandbox import SandboxStatus
from cwsandbox.exceptions import SandboxError, SandboxResourceExhaustedError
from tests.integration.conftest import retry_on_disconnect
from tests.integration.cwsandbox.conftest import _SESSION_TAG

pytestmark = retry_on_disconnect


def test_sandbox_lifecycle(sandbox_defaults: SandboxDefaults) -> None:
    """Test basic sandbox lifecycle: create, exec, stop."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        assert sandbox.sandbox_id is not None

        result = sandbox.exec(["echo", "hello"]).result()

        assert result.returncode == 0
        assert result.stdout.strip() == "hello"


def test_direct_data_plane(sandbox_defaults: SandboxDefaults) -> None:
    """Opt-in end-to-end coverage for strict direct mTLS data operations."""
    if os.environ.get("CWSANDBOX_TEST_DIRECT_DATA_PLANE") != "1":
        pytest.skip("set CWSANDBOX_TEST_DIRECT_DATA_PLANE=1 to require direct connectivity")

    defaults = sandbox_defaults.with_overrides(data_plane_mode=DataPlaneMode.DIRECT)
    with Sandbox.run(
        "/bin/sh",
        "-c",
        'echo "direct-log"; trap "exit 0" TERM INT; sleep infinity & wait',
        defaults=defaults,
    ) as sandbox:
        sandbox.wait()

        result = sandbox.exec(["printf", "%s", "direct-exec"]).result()
        assert result.stdout == "direct-exec"

        sandbox.write_file("/tmp/direct-data-plane", b"direct-file").result()
        assert sandbox.read_file("/tmp/direct-data-plane").result() == b"direct-file"

        payload = bytes(range(256)) * 4096
        sandbox.write_file("/tmp/direct-data-plane-stream", payload).result()
        assert b"".join(sandbox.read_file_streaming("/tmp/direct-data-plane-stream")) == payload

        assert any("direct-log" in line for line in sandbox.stream_logs())


def test_wait_until_complete_latency_guard(sandbox_defaults: SandboxDefaults) -> None:
    """Guard against gross regressions in poll-loop latency.

    Starts a fast-completing sandbox (``echo hello``) and asserts that
    ``wait_until_complete`` returns within a generous ceiling. This is a
    regression guard, not a tight SLA - the ceiling is wide enough to absorb
    sandbox startup variance plus the new poll defaults (retry budget /
    per-RPC timeout) without flaking, but tight enough to catch, for example,
    accidentally waiting out the full 30s retry budget on every call.
    """
    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults)
    try:
        start = time.perf_counter()
        sandbox.wait_until_complete().result()
        elapsed = time.perf_counter() - start
        assert elapsed < 60.0, f"wait_until_complete took {elapsed:.1f}s (ceiling 60s)"
    finally:
        sandbox.stop(missing_ok=True).result()


def test_sandbox_run_factory(sandbox_defaults: SandboxDefaults) -> None:
    """Test Sandbox.run factory method returns sandbox with ID and reaches running state."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        assert sandbox.sandbox_id is not None
        sandbox.wait()
        assert sandbox.status == "running"


def test_sandbox_run_factory_no_defaults(
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test Sandbox.run factory method without defaults - exercises default config path."""
    run_kwargs: dict[str, object] = {"tags": [_SESSION_TAG]}
    if configured_runner_ids is not None:
        run_kwargs["runner_ids"] = list(configured_runner_ids)
    sandbox = Sandbox.run("echo", "hello", "world", **run_kwargs)

    try:
        assert sandbox.sandbox_id is not None
    finally:
        sandbox.stop().result()


def test_sandbox_no_defaults_max_lifetime_only(
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test sandbox creation with only max_lifetime_seconds configured."""
    defaults = SandboxDefaults(max_lifetime_seconds=60)
    run_kwargs: dict[str, object] = {"tags": [_SESSION_TAG]}
    if configured_runner_ids is not None:
        run_kwargs["runner_ids"] = list(configured_runner_ids)
    sandbox = Sandbox.run("echo", "hello", "world", defaults=defaults, **run_kwargs)

    try:
        assert sandbox.sandbox_id is not None
    finally:
        sandbox.stop().result()


def test_sandbox_no_defaults_tags_only(
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test sandbox creation with only tags configured."""
    defaults = SandboxDefaults(tags=("isolation-test", _SESSION_TAG))
    run_kwargs: dict[str, object] = {}
    if configured_runner_ids is not None:
        run_kwargs["runner_ids"] = list(configured_runner_ids)
    sandbox = Sandbox.run("echo", "hello", "world", defaults=defaults, **run_kwargs)

    try:
        sandbox.wait()
        assert sandbox.sandbox_id is not None
        if configured_runner_ids is not None:
            assert sandbox.runner_id in configured_runner_ids
    finally:
        sandbox.stop().result()


def test_sandbox_no_defaults_sleep_command(
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test sandbox creation with sleep infinity command and no defaults."""
    run_kwargs: dict[str, object] = {"tags": [_SESSION_TAG]}
    if configured_runner_ids is not None:
        run_kwargs["runner_ids"] = list(configured_runner_ids)
    sandbox = Sandbox.run("sleep", "infinity", **run_kwargs)

    try:
        assert sandbox.sandbox_id is not None
    finally:
        sandbox.stop().result()


def test_sandbox_file_operations(sandbox_defaults: SandboxDefaults) -> None:
    """Test sandbox file read/write operations."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        test_content = b"Hello, World!"
        filepath = f"/tmp/test_file_{uuid.uuid4().hex}.txt"

        sandbox.write_file(filepath, test_content).result()

        content = sandbox.read_file(filepath).result()
        assert content == test_content


def test_sandbox_batch_file_operations(sandbox_defaults: SandboxDefaults) -> None:
    """Test write_files / read_files / read_text round-trip and failure."""
    from cwsandbox.exceptions import SandboxFileError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        base = f"/tmp/batch_{uuid.uuid4().hex}"
        files: dict[str, bytes | str] = {f"{base}_{i}.txt": f"file {i}\n" for i in range(20)}
        files[f"{base}_bin"] = bytes(range(256))

        sandbox.write_files(files).result()

        paths = list(files)
        contents = sandbox.read_files(paths).result()
        assert list(contents) == paths
        for path, expected in files.items():
            assert contents[path] == (expected.encode() if isinstance(expected, str) else expected)

        assert sandbox.read_text(f"{base}_3.txt").result() == "file 3\n"

        missing = f"{base}_missing.txt"
        with pytest.raises(SandboxFileError) as exc_info:
            sandbox.read_files([paths[0], missing, paths[1]]).result()
        assert exc_info.value.filepath == missing


def test_sandbox_large_file_operations(sandbox_defaults: SandboxDefaults) -> None:
    """Test file operations above grpcio's historical 4 MiB default."""
    defaults = sandbox_defaults.with_overrides(max_lifetime_seconds=150)
    with Sandbox.run(defaults=defaults) as sandbox:
        payload = bytes(i % 251 for i in range(5 * 1024 * 1024))
        filepath = f"/tmp/test_large_file_{uuid.uuid4().hex}.bin"

        sandbox.write_file(filepath, payload).result()
        content = sandbox.read_file(filepath).result()

        assert content == payload


def test_sandbox_large_file_exec_fallback(sandbox_defaults: SandboxDefaults) -> None:
    """Round-trip a large binary payload through the exec-streaming fallback.

    Forces both write and read down the fallback path so the test exercises
    end-to-end streaming transfer of realistic file bytes, not just the
    fallback's request shape.
    """

    async def force_read_message_size_error(
        self: Sandbox,
        filepath: str,
        timeout: float,
        *,
        container: str | None = None,
    ) -> bytes:
        raise SandboxResourceExhaustedError(
            "Read file resource exhausted: CLIENT: Received message larger than max"
        )

    # Exec-stream fallback buffers the payload in-guest; the shared 256Mi
    # fixture OOMs (exit 137) on a 20 MiB round-trip. Lifetime matches the
    # other large-file test so the transfer is not cut off at 60s.
    defaults = sandbox_defaults.with_overrides(
        max_lifetime_seconds=150,
        resources={"cpu": "1", "memory": "2Gi"},
    )
    with Sandbox.run(defaults=defaults) as sandbox:
        payload = bytes(i % 256 for i in range(20 * 1024 * 1024))
        filepath = f"/tmp/test_fallback_file_{uuid.uuid4().hex}.bin"

        with patch("cwsandbox._sandbox.DEFAULT_FILE_OPERATION_CAP_BYTES", 1):
            sandbox.write_file(filepath, payload).result()

        with patch.object(Sandbox, "_read_file_unary_async", force_read_message_size_error):
            content = sandbox.read_file(filepath).result()

        assert content == payload


def test_sandbox_with_defaults(
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test sandbox creation with SandboxDefaults."""
    defaults = SandboxDefaults(
        max_lifetime_seconds=60,
        tags=("test-integration",),
        resources={"cpu": "500m", "memory": "256Mi"},
    )
    run_kwargs: dict[str, object] = {}
    if configured_runner_ids is not None:
        run_kwargs["runner_ids"] = list(configured_runner_ids)

    with Sandbox.run("sleep", "infinity", defaults=defaults, **run_kwargs) as sandbox:
        assert sandbox.sandbox_id is not None

        result = sandbox.exec(["python", "--version"]).result()
        assert result.returncode == 0
        assert "Python 3.11" in result.stdout


def test_sandbox_burstable_qos_resources(
    sandbox_defaults: SandboxDefaults,
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test sandbox creation with distinct requests and limits (Burstable QoS).

    Uses ResourceOptions with requests < limits to exercise the overcommit path,
    which maps to separate resource_requests and resource_limits proto fields.
    Inherits the runner pin via ``sandbox_defaults.with_overrides(...)`` so the
    bespoke resources do not drop the pin.
    """
    defaults = sandbox_defaults.with_overrides(
        resources=ResourceOptions(
            requests={"cpu": "500m", "memory": "512Mi"},
            limits={"cpu": "1", "memory": "1Gi"},
        ),
    )

    with Sandbox.run("sleep", "infinity", defaults=defaults) as sandbox:
        sandbox.wait()
        assert sandbox.sandbox_id is not None
        assert sandbox.status == "running"
        if configured_runner_ids is not None:
            assert sandbox.runner_id in configured_runner_ids

        assert sandbox.resource_requests is not None
        assert sandbox.resource_limits is not None
        assert sandbox.resource_requests["cpu"] == "500m"
        assert sandbox.resource_requests["memory"] == "512Mi"
        assert sandbox.resource_limits["cpu"] == "1"
        assert sandbox.resource_limits["memory"] == "1Gi"

        result = sandbox.exec(["echo", "burstable"]).result()
        assert result.returncode == 0
        assert result.stdout.strip() == "burstable"


def test_sandbox_python_exec(sandbox_defaults: SandboxDefaults) -> None:
    """Test executing Python code in sandbox."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        result = sandbox.exec(["python", "-c", "print(2 + 2)"]).result()

        assert result.returncode == 0
        assert result.stdout.strip() == "4"


def test_sandbox_exec_check_raises_on_failure(sandbox_defaults: SandboxDefaults) -> None:
    """Test exec(check=True) raises SandboxExecutionError on non-zero exit."""
    from cwsandbox.exceptions import SandboxExecutionError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        with pytest.raises(SandboxExecutionError) as exc_info:
            sandbox.exec(["sh", "-c", "exit 42"], check=True).result()

        assert exc_info.value.exec_result is not None
        assert exc_info.value.exec_result.returncode == 42


def test_sandbox_exec_captures_stderr(sandbox_defaults: SandboxDefaults) -> None:
    """Test stderr is properly captured from commands."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        result = sandbox.exec(["sh", "-c", "echo error_output >&2"]).result()

        assert "error_output" in result.stderr


def test_sandbox_exec_check_false_returns_result(sandbox_defaults: SandboxDefaults) -> None:
    """Test exec(check=False) returns result even on non-zero exit."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        result = sandbox.exec(["sh", "-c", "exit 1"]).result()

        assert result.returncode == 1


def test_sandbox_read_nonexistent_file(sandbox_defaults: SandboxDefaults) -> None:
    """Test read_file raises SandboxFileError for missing files."""
    from cwsandbox.exceptions import SandboxFileError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        with pytest.raises(SandboxFileError) as exc_info:
            sandbox.read_file("/nonexistent/path/to/file.txt").result()

        assert exc_info.value.filepath == "/nonexistent/path/to/file.txt"


def test_sandbox_file_error_surfaces_aip193_details(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test SandboxFileError carries AIP-193 reason and metadata from backend.

    The backend classifies file-op failures with CWSANDBOX_* reason codes and
    attaches google.rpc.ErrorInfo details. The SDK maps those reasons to
    specific exception types and exposes reason/metadata/retry_delay attributes.
    """
    from datetime import timedelta

    from cwsandbox.exceptions import SandboxFileError

    with Sandbox.run(defaults=sandbox_defaults) as sandbox:
        with pytest.raises(SandboxFileError) as exc_info:
            sandbox.read_file("/nonexistent/path/to/file.txt").result()

        error = exc_info.value
        assert error.reason == "CWSANDBOX_FILE_NOT_FOUND"
        assert error.metadata.get("filepath") == "/nonexistent/path/to/file.txt"
        # retry_delay is absent for file errors today, but guard the shape so
        # a future backend change that starts emitting RetryInfo surfaces
        # parser regressions through the integration path too.
        assert error.retry_delay is None or isinstance(error.retry_delay, timedelta)


def test_sandbox_file_operations_binary(sandbox_defaults: SandboxDefaults) -> None:
    """Test reading/writing binary content (non-UTF8)."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        binary_content = bytes(range(256))
        filepath = f"/tmp/binary_test_{uuid.uuid4().hex}.bin"

        sandbox.write_file(filepath, binary_content).result()
        content = sandbox.read_file(filepath).result()

        assert content == binary_content


# Streaming exec tests (regression coverage for queue-decoupled pattern fix)


def test_sandbox_exec_streaming_basic(sandbox_defaults: SandboxDefaults) -> None:
    """Test basic streaming exec with sync iteration."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["echo", "hello"])  # stream=True default
        lines = list(process.stdout)
        result = process.result()

        assert lines == ["hello\n"]
        assert result.returncode == 0
        assert result.stdout == "hello\n"


def test_sandbox_exec_streaming_stderr(sandbox_defaults: SandboxDefaults) -> None:
    """Test streaming exec captures both stdout and stderr."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Command producing both stdout and stderr
        process = sandbox.exec(["sh", "-c", "echo stdout_line && echo stderr_line >&2"])

        stdout_lines = list(process.stdout)
        stderr_lines = list(process.stderr)
        result = process.result()

        assert stdout_lines == ["stdout_line\n"]
        assert stderr_lines == ["stderr_line\n"]
        assert result.returncode == 0
        assert result.stdout == "stdout_line\n"
        assert result.stderr == "stderr_line\n"


def test_sandbox_exec_streaming_returncode_lifecycle(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test returncode and poll() lifecycle during streaming."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh", "-c", "echo line1; echo line2"])

        # Before iteration completes, returncode should be None
        assert process.returncode is None

        # Iterate through stdout (output may arrive in chunks, not line-by-line)
        chunks = list(process.stdout)
        combined = "".join(chunks)
        assert "line1" in combined
        assert "line2" in combined

        # After result(), returncode should be populated
        result = process.result()
        assert process.returncode == 0
        assert result.returncode == 0


def test_sandbox_exec_streaming_poll_wait(sandbox_defaults: SandboxDefaults) -> None:
    """Test poll() and wait() methods on streaming process."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["echo", "test"])

        # Consume the stream first to let process complete
        _ = list(process.stdout)

        # After stream consumption, wait should return exit code
        exit_code = process.wait(timeout=5.0)
        assert exit_code == 0

        # poll() should also return exit code after completion
        assert process.poll() == 0


def test_sandbox_exec_streaming_large_output(sandbox_defaults: SandboxDefaults) -> None:
    """Test streaming exec with large output.

    Generates 2000 lines to validate streaming handles large outputs correctly.
    Critical regression test for commit 2ef1acb queue-decoupled pattern fix.

    Note: Streaming delivers data in chunks (not individual lines). The test
    validates all content arrives correctly by checking the combined output.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(
            ["python", "-c", "for i in range(2000): print(f'line_{i}')"],
            timeout_seconds=30.0,
        )

        chunks = list(process.stdout)
        result = process.result()

        # Combine all chunks and split by newlines to count actual lines
        combined = "".join(chunks)
        lines = [line for line in combined.split("\n") if line]

        assert len(lines) == 2000, f"Expected 2000 lines, got {len(lines)}"
        assert lines[0] == "line_0"
        assert lines[-1] == "line_1999"
        assert result.returncode == 0


def test_sandbox_exec_streaming_live_iteration(sandbox_defaults: SandboxDefaults) -> None:
    """Test lines arrive incrementally while command is running (proves true streaming).

    Uses slow-producing command and records timestamps for each line to verify
    that lines arrive spread out over time (streaming) vs all at once (buffered).
    """
    import time

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Command takes ~2 seconds total (10 lines x 0.2s sleep)
        process = sandbox.exec(
            ["bash", "-c", "for i in {1..10}; do echo line$i; sleep 0.2; done"],
            timeout_seconds=30.0,
        )

        line_times: list[float] = []
        lines: list[str] = []
        for line in process.stdout:
            line_times.append(time.time())
            lines.append(line)

        result = process.result()

        # Verify we got all lines
        assert len(lines) == 10
        assert lines[0] == "line1\n"
        assert lines[-1] == "line10\n"
        assert result.returncode == 0

        # Streaming proof: lines should arrive spread out over time, not all at once.
        # If buffered, all 10 lines would arrive within milliseconds of each other.
        # If streaming, lines arrive ~0.2s apart as the command produces them.
        # We check that the time spread from first to last line is significant.
        first_to_last_spread = line_times[-1] - line_times[0]

        # Command produces lines over ~2s (10 x 0.2s). With streaming, spread should
        # be at least 1s. With buffering, spread would be nearly 0.
        assert first_to_last_spread > 1.0, (
            f"Lines arrived over only {first_to_last_spread:.2f}s spread - "
            "expected incremental delivery proving true streaming"
        )


def test_sandbox_exec_streaming_check_raises(sandbox_defaults: SandboxDefaults) -> None:
    """Test check=True raises SandboxExecutionError after stream completes."""
    from cwsandbox.exceptions import SandboxExecutionError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(
            ["sh", "-c", "echo 'output before exit' && exit 42"],
            check=True,
        )

        # Consume the stream - should complete without error
        _ = list(process.stdout)

        # Error should be raised when getting result with check=True
        with pytest.raises(SandboxExecutionError) as exc_info:
            process.result()

        # Verify exception contains captured output
        assert exc_info.value.exec_result is not None
        assert exc_info.value.exec_result.returncode == 42
        assert "output before exit" in exc_info.value.exec_result.stdout
        assert exc_info.value.exec_result.command == [
            "sh",
            "-c",
            "echo 'output before exit' && exit 42",
        ]


def test_sandbox_environment_variables(sandbox_defaults: SandboxDefaults) -> None:
    """Test environment variables are passed into the sandbox."""
    defaults = sandbox_defaults.with_overrides(
        tags=sandbox_defaults.merge_tags(["env-vars"]),
        environment_variables={
            "PROJECT_ID": "test-project-123",
            "LOG_LEVEL": "info",
        },
    )

    with Session(defaults) as session:
        # Test 1: Environment variables in sandbox exec
        with session.sandbox(
            command="sleep",
            args=["infinity"],
            environment_variables={
                "MODEL_NAME": "resnet50",
                "LOG_LEVEL": "debug",  # Override session default
            },
        ) as sandbox:
            result = sandbox.exec(
                [
                    "python",
                    "-c",
                    "import os; "
                    "print(os.environ.get('PROJECT_ID')); "
                    "print(os.environ.get('LOG_LEVEL')); "
                    "print(os.environ.get('MODEL_NAME')); ",
                ]
            ).result()

            assert result.returncode == 0
            lines = result.stdout.strip().split("\n")
            # Session defaults are inherited
            assert lines[0] == "test-project-123"
            # Session default is overridden
            assert lines[1] == "debug"
            # Task-specific environment variables are added
            assert lines[2] == "resnet50"


def _required_runtime_class(sandbox_defaults: SandboxDefaults) -> str:
    """Runtime class the live fleet is required to admit.

    ``CWSANDBOX_TEST_RUNTIME_CLASS`` wins. Otherwise an unpinned create's
    named ``effective_runtime_class`` is the pin. Empty echo fails the
    environment; the node-default sentinel skips explicit pin coverage.
    """
    pinned = os.environ.get("CWSANDBOX_TEST_RUNTIME_CLASS", "").strip()
    if pinned:
        return pinned
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        sandbox.wait()
        admitted = sandbox.effective_runtime_class
    assert admitted, (
        "Fleet did not echo an effective_runtime_class; "
        "set CWSANDBOX_TEST_RUNTIME_CLASS to a policy-admitted class"
    )
    if admitted == "<node-default>":
        pytest.skip(
            "fleet uses the node-default runtime; set CWSANDBOX_TEST_RUNTIME_CLASS "
            "to exercise an explicit runtime class"
        )
    return admitted


def test_sandbox_working_dir(sandbox_defaults: SandboxDefaults) -> None:
    """Create-time working_dir is the process cwd."""
    with Sandbox.run(
        "sleep",
        "infinity",
        defaults=sandbox_defaults,
        working_dir="/tmp",
    ) as sandbox:
        sandbox.wait()
        result = sandbox.exec(["pwd"]).result()
        assert result.returncode == 0
        assert result.stdout.strip() == "/tmp"


def test_sandbox_scratch_volume(sandbox_defaults: SandboxDefaults) -> None:
    """Scratch EmptyDir is mounted and writable."""
    with Sandbox.run(
        "sleep",
        "infinity",
        defaults=sandbox_defaults,
        volumes=[
            ScratchVolumeOptions(name="scratch", mount_path="/data", size="1Gi"),
        ],
    ) as sandbox:
        sandbox.wait()
        written = sandbox.exec(
            ["sh", "-c", "printf 'scratch-ok' > /data/probe && cat /data/probe"]
        ).result()
        assert written.returncode == 0
        assert written.stdout.strip() == "scratch-ok"
        assert sandbox.read_file("/data/probe").result() == b"scratch-ok"


def test_sandbox_runtime_class(sandbox_defaults: SandboxDefaults) -> None:
    """Create-time runtime_class is echoed as effective_runtime_class."""
    runtime_class = _required_runtime_class(sandbox_defaults)
    with Sandbox.run(
        "sleep",
        "infinity",
        defaults=sandbox_defaults,
        runtime_class=runtime_class,
    ) as sandbox:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING
        assert sandbox.effective_runtime_class == runtime_class


def test_function_environment_variables(sandbox_defaults: SandboxDefaults) -> None:
    """Test environment variables are passed into the function."""
    defaults = sandbox_defaults.with_overrides(
        tags=sandbox_defaults.merge_tags(["env-vars"]),
        environment_variables={
            "PROJECT_ID": "test-project-123",
            "LOG_LEVEL": "info",
        },
    )
    with Session(defaults) as session:
        additional_environment_variables = {
            "MODEL_VERSION": "v2.0",
            "LOG_LEVEL": "debug",
        }

        @session.function(environment_variables=additional_environment_variables)
        def process_request(task_id: int) -> dict:
            import os

            return {
                "task_id": task_id,
                "project": os.environ.get("PROJECT_ID"),
                "version": os.environ.get("MODEL_VERSION"),
                "log_level": os.environ.get("LOG_LEVEL"),
            }

        # Test 1: Function inherits session defaults and adds/overrides env vars
        result = process_request.remote(42).result()

        assert result == {
            "task_id": 42,
            "project": "test-project-123",  # From session defaults
            "version": "v2.0",  # From function decorator
            "log_level": "debug",  # Overridden by function decorator
        }

        # Test 2: Verify that mutations to the environment variables are reflected
        # in subsequent function calls
        additional_environment_variables["MODEL_VERSION"] = "v3.0"

        result = process_request.remote(43).result()

        assert result == {
            "task_id": 43,
            "project": "test-project-123",
            "version": "v3.0",  # Mutated value
            "log_level": "debug",
        }


# Async context manager tests


@pytest.mark.asyncio
async def test_sandbox_async_context_manager(sandbox_defaults: SandboxDefaults) -> None:
    """Test async context manager for Sandbox.

    Verifies that 'async with Sandbox.run(...)' properly:
    1. Creates and starts the sandbox
    2. Allows await on exec() and file operations
    3. Properly cleans up (stops sandbox) on exit

    This is a regression test for event loop routing bugs where __aexit__
    directly awaited _stop_async() instead of routing through _LoopManager.
    """
    async with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        assert sandbox.sandbox_id is not None

        # Use await pattern (not .result())
        result = await sandbox.exec(["echo", "async context manager"])
        assert result.returncode == 0
        assert result.stdout.strip() == "async context manager"

        # Verify file operations also work with await
        await sandbox.write_file("/tmp/async_test.txt", b"async content")
        content = await sandbox.read_file("/tmp/async_test.txt")
        assert content == b"async content"

    # After exiting, sandbox should be stopped
    # (sandbox._is_done should be True, but we can't easily verify this externally)


# Infrastructure placement tests


def test_sandbox_pinned_to_runner(
    sandbox_defaults: SandboxDefaults,
    discovered_runner_id: str,
) -> None:
    """Pinning a CKS sandbox to a runner lands on that runner exactly."""
    with Sandbox.run(
        runner_ids=[discovered_runner_id],
        placement_mode=PlacementMode.CKS,
        defaults=sandbox_defaults,
    ) as sandbox:
        sandbox.wait()
        assert sandbox.status == "running"
        assert sandbox.runner_id == discovered_runner_id


def test_sandbox_serverless_placement(
    sandbox_defaults: SandboxDefaults,
    configured_runner_ids: tuple[str, ...] | None,
) -> None:
    """Test explicit serverless placement without a runner pin.

    This intentionally skips during runner-targeted rollouts because serverless
    placement cannot honor a CKS runner allowlist.
    """
    if configured_runner_ids is not None:
        pytest.skip(
            "Opt-out test exercises serverless placement; skipped under runner-pin rollouts"
        )

    with Sandbox.run(
        placement_mode=PlacementMode.SERVERLESS,
        runner_ids=[],
        defaults=sandbox_defaults,
    ) as sandbox:
        sandbox.wait()
        assert sandbox.sandbox_id is not None
        assert sandbox.status == "running"


# Typed network and service tests


def test_sandbox_with_network_options(sandbox_defaults: SandboxDefaults) -> None:
    """Test sandbox creation with v1 NetworkOptions policy flags."""
    network = NetworkOptions(deny_ingress=False, deny_egress=False)

    with Sandbox.run(
        "sleep",
        "infinity",
        defaults=sandbox_defaults,
        network=network,
    ) as sandbox:
        sandbox.wait()
        assert sandbox.status == "running"


def _wait_for_service_urls(sandbox: Sandbox, *, timeout: float = 60.0) -> None:
    """Poll until status.services report at least one URL, or fail.

    Service URLs are not available at create time — they appear once the
    sandbox is RUNNING and the control plane has published them. Skipping
    when empty would hide a permanent SDK/backend contract break.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sandbox.get_status()
        if sandbox.service_urls:
            return
        time.sleep(0.5)
    raise AssertionError(
        f"sandbox {sandbox.sandbox_id} reached RUNNING but service_urls stayed empty "
        f"after {timeout:.0f}s (exposed_ports={sandbox.exposed_ports!r})"
    )


def _require_service_visibility(visibility: ServiceVisibility) -> None:
    """Skip when no runner advertises the typed visibility under test.

    Keeps PUBLIC/PRIVATE create/connectivity assertions strict when the org
    has capable runners; avoids false failures on custom-only fleets.
    """
    runners = list_runners(service_visibility=visibility.value)
    if not runners:
        pytest.skip(
            f"No runner supports service visibility {visibility.value!r}; "
            "skipping visibility-specific create/connectivity check"
        )


def test_sandbox_public_service(sandbox_defaults: SandboxDefaults) -> None:
    """Public service create must report URLs via get_status / service_urls."""
    _require_service_visibility(ServiceVisibility.PUBLIC)
    service = Service(port=8080, name="http", visibility=ServiceVisibility.PUBLIC)

    with Sandbox.run(
        defaults=sandbox_defaults,
        services=[service],
    ) as sandbox:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING
        _wait_for_service_urls(sandbox)
        assert sandbox.service_urls[0][0] == 8080
        assert sandbox.exposed_ports is not None
        assert (8080, "http") in sandbox.exposed_ports


def test_sandbox_rejects_mixed_public_private_services(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """v1 rejects PRIVATE+PUBLIC on one sandbox (NOT_IMPLEMENTED)."""
    services = [
        Service(port=8080, name="http", visibility=ServiceVisibility.PUBLIC),
        Service(port=9090, name="metrics", visibility=ServiceVisibility.PRIVATE),
    ]

    with pytest.raises(SandboxError) as exc_info:
        Sandbox.run(defaults=sandbox_defaults, services=services)

    assert exc_info.value.reason == "CWSANDBOX_NOT_IMPLEMENTED"


def test_sandbox_multiple_private_services(sandbox_defaults: SandboxDefaults) -> None:
    """Multiple services sharing one PRIVATE visibility are accepted."""
    _require_service_visibility(ServiceVisibility.PRIVATE)
    services = [
        Service(port=8080, name="http", visibility=ServiceVisibility.PRIVATE),
        Service(port=9090, name="metrics", visibility=ServiceVisibility.PRIVATE),
    ]

    with Sandbox.run(
        defaults=sandbox_defaults,
        services=services,
    ) as sandbox:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING
        assert sandbox.exposed_ports is not None
        ports = {p for p, _ in sandbox.exposed_ports}
        assert ports >= {8080, 9090}


def test_sandbox_public_service_connectivity(sandbox_defaults: SandboxDefaults) -> None:
    """Exposed PUBLIC service URL must be reachable and populated on Get."""
    _require_service_visibility(ServiceVisibility.PUBLIC)
    service = Service(port=8080, name="http", visibility=ServiceVisibility.PUBLIC)

    with Sandbox.run(
        "python",
        "-m",
        "http.server",
        "8080",
        defaults=sandbox_defaults,
        services=[service],
    ) as sandbox:
        sandbox.wait()
        _wait_for_service_urls(sandbox)
        service_url = sandbox.service_urls[0][2]
        assert service_url.startswith("http")

        # from_id must also surface URLs (not only the create-handle cache).
        reattached = Sandbox.from_id(sandbox.sandbox_id).result()
        reattached.get_status()
        assert reattached.service_urls, "from_id/get_status must refresh service_urls"
        assert reattached.service_urls[0][2] == service_url

        time.sleep(2)
        response = httpx.get(service_url, timeout=120.0)
        assert response.status_code == 200


_TLS_PASSTHROUGH_SCRIPT = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import ssl, subprocess
subprocess.check_call([
    "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
    "-keyout", "/tmp/tls.key", "-out", "/tmp/tls.crt",
    "-days", "1", "-subj", "/CN=tls-probe",
])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"product-tls-ok"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
server = HTTPServer(("0.0.0.0", 8443), H)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain("/tmp/tls.crt", "/tmp/tls.key")
server.socket = ctx.wrap_socket(server.socket, server_side=True)
server.serve_forever()
"""


def test_sandbox_tls_passthrough(sandbox_defaults: SandboxDefaults) -> None:
    """Create TLS passthrough must retain address after wait and serve via SNI."""
    defaults = sandbox_defaults.with_overrides(max_lifetime_seconds=300)
    service = Service(
        port=8443,
        name="tls",
        visibility=ServiceVisibility.PUBLIC,
        endpoint=Endpoint(kind=EndpointKind.TLS_PASSTHROUGH),
    )
    try:
        with Sandbox.run(
            "python3",
            "-c",
            _TLS_PASSTHROUGH_SCRIPT,
            defaults=defaults,
            container_image="python:3.9",
            services=[service],
        ) as sandbox:
            assert sandbox.service_addresses, "Create must fill service_addresses"
            tls = sandbox.service_addresses[0]
            assert tls.port == 8443
            assert tls.name == "tls"
            assert tls.kind == EndpointKind.TLS_PASSTHROUGH
            assert ":" in tls.address
            sandbox.wait()
            sandbox.get_status()
            assert sandbox.service_addresses == (tls,)
            assert all(entry[0] != 8443 for entry in sandbox.service_urls)

            host, advertised_port = tls.address.rsplit(":", 1)
            url = (
                f"https://{host}/"
                if advertised_port == "443"
                else f"https://{host}:{advertised_port}/"
            )
            deadline = time.monotonic() + 60.0
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                try:
                    response = httpx.get(url, timeout=10.0, verify=False)
                    if response.status_code == 200 and response.text == "product-tls-ok":
                        return
                    last_error = AssertionError(f"{response.status_code} {response.text!r}")
                except (httpx.HTTPError, OSError) as exc:
                    last_error = exc
                time.sleep(2)
            raise AssertionError(f"TLS GET {url} did not return product-tls-ok: {last_error}")
    except SandboxError as exc:
        if exc.reason == CWSANDBOX_TLS_PASSTHROUGH_ENDPOINTS_NOT_SUPPORTED:
            pytest.skip(f"no runner advertises TLS passthrough: {exc}")
        raise


def test_sandbox_https_share_token(sandbox_defaults: SandboxDefaults) -> None:
    """Share-token HTTPS is create-only; header/query work; bare GET is 401."""
    _require_service_visibility(ServiceVisibility.PUBLIC)
    service = Service(
        port=8000,
        name="http",
        visibility=ServiceVisibility.PUBLIC,
        endpoint=Endpoint(kind=EndpointKind.HTTPS, auth=EndpointAuth.SHARE_TOKEN),
    )
    sandbox: Sandbox | None = None
    try:
        try:
            sandbox = Sandbox.run(
                "python",
                "-m",
                "http.server",
                "8000",
                defaults=sandbox_defaults,
                services=[service],
            )
        except SandboxError as exc:
            if exc.reason == CWSANDBOX_HTTPS_SHARE_TOKEN_NOT_SUPPORTED:
                pytest.skip(f"no runner advertises HTTPS share-token auth: {exc}")
            raise

        if sandbox.endpoint_share_token is None:
            sandbox.start().result()
        if sandbox.endpoint_share_token is None:
            pytest.fail("same-request share-token recovery exhausted")
        token = sandbox.endpoint_share_token
        sandbox.wait()
        sandbox.get_status()
        assert sandbox.endpoint_share_token is token
        _wait_for_service_urls(sandbox)
        url = sandbox.service_urls[0][2]

        reattached = Sandbox.from_id(sandbox.sandbox_id).result()
        reattached.get_status()
        assert reattached.endpoint_share_token is None

        header_status: int | None = None
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            try:
                header_status = httpx.get(
                    url,
                    headers=token.as_headers(),
                    timeout=10.0,
                ).status_code
                if header_status == 200:
                    break
            except httpx.HTTPError:
                header_status = None
            time.sleep(2)
        assert header_status == 200

        query_status: int | None = None
        try:
            query_status = httpx.get(
                url,
                params={"share_token": token.get_secret_value()},
                timeout=10.0,
            ).status_code
        except httpx.HTTPError:
            query_status = None
        assert query_status == 200

        denied = httpx.get(url, timeout=10.0)
        assert denied.status_code == 401
    finally:
        if sandbox is not None:
            sandbox.stop(missing_ok=True).result()


def test_stop_missing_ok_absent_sandbox(sandbox_defaults: SandboxDefaults) -> None:
    """stop(missing_ok=True) must succeed when Delete already removed the row."""
    sandbox = Sandbox.run("sleep", "infinity", defaults=sandbox_defaults)
    try:
        sandbox.wait()
        sandbox_id = sandbox.sandbox_id
        assert sandbox_id is not None
        Sandbox.delete(sandbox_id).result()
        # Local handle may still look non-terminal; missing_ok must not raise
        # SandboxTerminalStateUnavailableError after allow_missing OK.
        sandbox.stop(missing_ok=True).result()
    finally:
        sandbox.stop(missing_ok=True).result()


# Stdin streaming tests


def test_sandbox_exec_stdin_basic(sandbox_defaults: SandboxDefaults) -> None:
    """Test basic stdin streaming with sh script execution.

    Uses sh to execute commands from stdin, which is a reliable pattern.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        # Send a simple script that echoes and exits
        script = 'echo "hello world"\nexit 0\n'
        process.stdin.write(script.encode()).result()
        process.stdin.close().result()

        result = process.result()
        assert "hello world" in result.stdout
        assert result.returncode == 0


def test_sandbox_exec_stdin_multiple_writes(sandbox_defaults: SandboxDefaults) -> None:
    """Test multiple stdin writes before closing.

    Uses sh with a script that echoes each received line.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        # Send a script that reads and counts lines
        script = """
echo "line1"
echo "line2"
echo "line3"
exit 0
"""
        # Send as multiple writes to test that pattern
        lines = script.split("\n")
        for line in lines:
            process.stdin.write((line + "\n").encode()).result()
        process.stdin.close().result()

        result = process.result()
        assert "line1" in result.stdout
        assert "line2" in result.stdout
        assert "line3" in result.stdout
        assert result.returncode == 0


def test_sandbox_exec_stdin_writeline(sandbox_defaults: SandboxDefaults) -> None:
    """Test writeline convenience method.

    Uses sh to execute commands sent via writeline.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        process.stdin.writeline('echo "first"').result()
        process.stdin.writeline('echo "second"').result()
        process.stdin.writeline("exit 0").result()
        process.stdin.close().result()

        result = process.result()
        assert "first" in result.stdout
        assert "second" in result.stdout
        assert result.returncode == 0


def test_sandbox_exec_stdin_large_input(sandbox_defaults: SandboxDefaults) -> None:
    """Test large stdin input that triggers chunking (>64KB).

    The implementation uses 64KB chunks for stdin writes. This test verifies
    that data larger than a single chunk is correctly transmitted.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Create 200KB of data to exceed the 64KB chunk size
        large_data = b"x" * (200 * 1024)

        process = sandbox.exec(["wc", "-c"], stdin=True, timeout_seconds=60.0)
        assert process.stdin is not None

        process.stdin.write(large_data).result()
        process.stdin.close().result()

        result = process.result()
        # wc -c outputs byte count
        byte_count = int(result.stdout.strip())
        assert byte_count == len(large_data)
        assert result.returncode == 0


def test_sandbox_exec_stdin_python_interactive(sandbox_defaults: SandboxDefaults) -> None:
    """Test Python script execution via stdin.

    Uses sh to pipe a Python script, which is a reliable pattern.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        # Send a shell script that runs Python
        script = """
python -u -c "result = 2 + 3; print(f'answer={result}')"
exit 0
"""
        process.stdin.write(script.encode()).result()
        process.stdin.close().result()

        result = process.result()
        assert "answer=5" in result.stdout
        assert result.returncode == 0


def test_sandbox_exec_stdin_shell_interaction(sandbox_defaults: SandboxDefaults) -> None:
    """Test basic shell interaction pattern via stdin.

    Uses a single multi-command echo to avoid timing issues with separate writes.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Use sh -c with a script to avoid timing issues
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        # Send all commands as a single script to avoid race conditions
        script = """
echo "hello"
echo "world"
exit 0
"""
        process.stdin.write(script.encode()).result()
        process.stdin.close().result()

        result = process.result()
        assert "hello" in result.stdout
        assert "world" in result.stdout
        assert result.returncode == 0


def test_sandbox_exec_stdin_close_idempotent(sandbox_defaults: SandboxDefaults) -> None:
    """Test that close() is idempotent.

    Verifies calling close() multiple times doesn't raise errors and the
    stream reports closed status correctly.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        assert not process.stdin.closed

        # Write script and close
        process.stdin.write(b'echo "test"\nexit 0\n').result()
        process.stdin.close().result()
        assert process.stdin.closed

        # Second close should succeed without error
        process.stdin.close().result()
        assert process.stdin.closed

        # Third close should also succeed
        process.stdin.close().result()
        assert process.stdin.closed

        # Process should complete
        result = process.result()
        assert result.returncode == 0
        assert "test" in result.stdout


def test_sandbox_exec_stdin_write_after_close_raises(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test that writing after close raises SandboxExecutionError."""
    from cwsandbox.exceptions import SandboxExecutionError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        process.stdin.write(b'echo "test"\nexit 0\n').result()
        process.stdin.close().result()

        with pytest.raises(SandboxExecutionError) as exc_info:
            process.stdin.write(b"should fail\n").result()

        assert "closed" in str(exc_info.value).lower()


def test_sandbox_exec_stdin_disabled_by_default(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test stdin is None when stdin=False (default)."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["echo", "hello"])
        assert process.stdin is None

        result = process.result()
        assert result.stdout.strip() == "hello"
        assert result.returncode == 0


def test_sandbox_exec_stdin_false_explicit(sandbox_defaults: SandboxDefaults) -> None:
    """Test explicit stdin=False works correctly."""
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["echo", "hello"], stdin=False)
        assert process.stdin is None

        result = process.result()
        assert result.stdout.strip() == "hello"
        assert result.returncode == 0


def test_sandbox_exec_stdin_eof_command(sandbox_defaults: SandboxDefaults) -> None:
    """Test that EOF (close) properly terminates stdin-reading commands.

    Uses sort which blocks until EOF is received, verifying that close()
    properly signals end-of-input.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sort"], stdin=True, timeout_seconds=60.0)
        assert process.stdin is not None

        # Send data as single block for reliability
        data = "\n".join([f"line {i}" for i in range(10)]) + "\n"
        process.stdin.write(data.encode()).result()
        process.stdin.close().result()

        result = process.result()
        lines = result.stdout.strip().split("\n")
        # sort should output all 10 lines in sorted order
        assert len(lines) == 10
        # Lines should be sorted alphabetically (line 0, line 1, line 2...)
        assert lines[0] == "line 0"
        assert lines[9] == "line 9"
        assert result.returncode == 0


def test_sandbox_exec_stdin_binary_data(sandbox_defaults: SandboxDefaults) -> None:
    """Test binary data transmission via stdin.

    Uses Python to read and report byte count, avoiding timing issues by
    having Python read all stdin before outputting.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Create binary data with various byte values including high-ASCII
        # Avoid null bytes which can cause issues with some programs
        binary_data = bytes([i % 255 + 1 for i in range(1000)])  # 1000 bytes

        # Use Python to read all stdin and report byte count
        process = sandbox.exec(
            ["python", "-c", "import sys; data = sys.stdin.buffer.read(); print(len(data))"],
            stdin=True,
            timeout_seconds=60.0,
        )
        assert process.stdin is not None

        process.stdin.write(binary_data).result()
        process.stdin.close().result()

        result = process.result()
        assert result.returncode == 0

        byte_count = int(result.stdout.strip())
        assert byte_count == len(binary_data)


def test_sandbox_exec_stdin_with_streaming_output(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test stdin and stdout streaming together.

    Sends input and consumes output in streaming fashion using sort command
    which waits for EOF before producing output.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Use sort which waits for all input before producing output
        process = sandbox.exec(["sort"], stdin=True, timeout_seconds=60.0)
        assert process.stdin is not None

        process.stdin.write(b"banana\napple\ncherry\n").result()
        process.stdin.close().result()

        # Consume stdout via streaming
        lines = list(process.stdout)
        result = process.result()

        # sort produces output with lines in alphabetical order
        combined = "".join(lines)
        sorted_lines = combined.strip().split("\n")
        assert sorted_lines == ["apple", "banana", "cherry"]
        assert result.returncode == 0


def test_sandbox_exec_stdin_cat_roundtrip(sandbox_defaults: SandboxDefaults) -> None:
    """Test stdin roundtrip with cat command as shown in the bead example.

    This is the canonical test case: write input to cat, close stdin, verify
    output matches input exactly.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["cat"], stdin=True, timeout_seconds=60.0)
        assert process.stdin is not None

        process.stdin.write(b"hello world").result()
        process.stdin.close().result()

        result = process.result()
        assert result.stdout.strip() == "hello world"
        assert result.returncode == 0


def test_sandbox_exec_stdin_cat_multiple_lines(sandbox_defaults: SandboxDefaults) -> None:
    """Test cat with multiple lines of input.

    Verifies that newlines and multiple writes are handled correctly.
    """
    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["cat"], stdin=True, timeout_seconds=60.0)
        assert process.stdin is not None

        process.stdin.write(b"line one\n").result()
        process.stdin.write(b"line two\n").result()
        process.stdin.write(b"line three\n").result()
        process.stdin.close().result()

        result = process.result()
        lines = result.stdout.strip().split("\n")
        assert lines == ["line one", "line two", "line three"]
        assert result.returncode == 0


def test_sandbox_exec_stdin_write_to_exited_process(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test behavior when writing to stdin after the process has exited.

    The process exits immediately (exit 0), then we attempt to write to stdin.
    This is different from write-after-close: here the process terminates
    before we close stdin.
    """
    from cwsandbox.exceptions import SandboxExecutionError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        # Process exits immediately without reading stdin
        process = sandbox.exec(["sh", "-c", "exit 0"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        # Wait for process to complete
        result = process.result()
        assert result.returncode == 0

        # Now try to write - process is already gone
        # This should raise or handle gracefully
        with pytest.raises(SandboxExecutionError):
            process.stdin.write(b"too late\n").result()


def test_sandbox_exec_stdin_timeout(sandbox_defaults: SandboxDefaults) -> None:
    """A timeout on the caller's wait leaves the command and its stdin usable."""
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        sandbox.wait()
        # Keep the command deadline well beyond the local wait. The independent
        # command-deadline case is covered in test_data_plane.py.
        process = sandbox.exec(["cat"], stdin=True, timeout_seconds=30)
        assert process.stdin is not None
        with pytest.raises(FuturesTimeoutError):
            process.result(timeout=0.1)

        process.stdin.writeline("after timeout").result(timeout=10)
        process.stdin.close().result(timeout=10)
        result = process.result(timeout=15)
        assert result.returncode == 0
        assert result.stdout == "after timeout\n"


async def test_sandbox_exec_stdin_async(sandbox_defaults: SandboxDefaults) -> None:
    """Test stdin streaming via the async (await) API.

    Verifies that write(), writeline(), and close() all work as awaitables,
    and that the Process result can be awaited directly.
    """
    async with Sandbox.run("sleep", "infinity", defaults=sandbox_defaults) as sandbox:
        process = sandbox.exec(["sh"], stdin=True, timeout_seconds=30.0)
        assert process.stdin is not None

        await process.stdin.writeline('echo "from-async"')
        await process.stdin.writeline("exit 0")
        await process.stdin.close()

        result = await process
        assert "from-async" in result.stdout
        assert result.returncode == 0


# List and Get endpoint tests


def test_sandbox_list_excludes_stopped_by_default(sandbox_defaults: SandboxDefaults) -> None:
    """Test that default list() excludes terminal (stopped) sandboxes.

    Creates a sandbox, stops it, then verifies it does not appear in the
    default list results. The backend now filters out terminal sandboxes
    from the default list response.
    """
    unique_tag = f"e2e-list-stopped-{uuid.uuid4().hex[:8]}"

    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults, tags=[unique_tag])
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None

    # Wait for sandbox to complete (echo exits immediately)
    sandbox.wait_until_complete(timeout=60.0).result()

    # Default list should exclude the stopped sandbox.
    # Poll until the status propagates (may take a few seconds).
    for _ in range(15):
        sandboxes = Sandbox.list(tags=[unique_tag]).result()
        ids = [sb.sandbox_id for sb in sandboxes]
        if sandbox_id not in ids:
            break
        time.sleep(2)
    else:
        pytest.fail(f"Stopped sandbox {sandbox_id} still appears in default list after 30s")


def test_sandbox_list_show_terminated(sandbox_defaults: SandboxDefaults) -> None:
    """Test that list(show_terminated=True) includes terminal sandboxes.

    Creates a sandbox, stops it, then verifies it appears when
    show_terminated=True is set.
    """
    unique_tag = f"e2e-include-stopped-{uuid.uuid4().hex[:8]}"

    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults, tags=[unique_tag])
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None

    # Wait for sandbox to reach terminal state
    sandbox.wait_until_complete(timeout=60.0).result()

    # With show_terminated=True, the sandbox should appear.
    # The status may not yet reflect the final terminal state, so we only
    # assert the sandbox is returned — not a specific status.
    found = False
    for _ in range(15):
        sandboxes = Sandbox.list(tags=[unique_tag], show_terminated=True).result()
        for sb in sandboxes:
            if sb.sandbox_id == sandbox_id:
                found = True
                break
        if found:
            break
        time.sleep(1)

    assert found, f"Stopped sandbox {sandbox_id} not found with show_terminated=True"


def test_sandbox_list_terminal_status_filter(sandbox_defaults: SandboxDefaults) -> None:
    """Test that listing with a terminal status filter returns stopped sandboxes.

    A terminal status filter automatically widens the search,
    even without show_terminated=True.
    """
    unique_tag = f"e2e-status-filter-{uuid.uuid4().hex[:8]}"

    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults, tags=[unique_tag])
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None

    # Wait for terminal state
    sandbox.wait_until_complete(timeout=60.0).result()

    # Filtering by a terminal status should return the sandbox
    found = False
    for _ in range(15):
        sandboxes = Sandbox.list(tags=[unique_tag], status="completed").result()
        for sb in sandboxes:
            if sb.sandbox_id == sandbox_id:
                assert sb.status == "completed"
                found = True
                break
        if found:
            break
        time.sleep(1)

    assert found, f"Sandbox {sandbox_id} not found with status='completed' filter"


def test_sandbox_list_page_walks_pages(sandbox_defaults: SandboxDefaults) -> None:
    """Test that list_page(page_size=1) returns one sandbox per page.

    Creates three sandboxes with a unique tag, then follows
    next_page_token until it is None.
    """
    unique_tag = f"e2e-list-page-{uuid.uuid4().hex[:8]}"
    sandboxes = [Sandbox.run(defaults=sandbox_defaults, tags=[unique_tag]) for _ in range(3)]
    try:
        created_ids = {sb.sandbox_id for sb in sandboxes}
        assert None not in created_ids

        pages: list[list[str]] = []
        for _ in range(15):
            pages = []
            token: str | None = None
            while True:
                page = Sandbox.list_page(
                    tags=[unique_tag], show_terminated=True, page_size=1, page_token=token
                ).result()
                pages.append([sb.sandbox_id for sb in page.sandboxes if sb.sandbox_id])
                token = page.next_page_token
                if token is None:
                    break
                assert len(pages) <= 10, "too many pages"
            if {sid for ids in pages for sid in ids} == created_ids:
                break
            time.sleep(1)

        assert [len(ids) for ids in pages] == [1, 1, 1]
        assert {ids[0] for ids in pages} == created_ids
    finally:
        for sb in sandboxes:
            sb.stop(missing_ok=True).result()


def test_sandbox_from_id_returns_stopped(sandbox_defaults: SandboxDefaults) -> None:
    """Test that from_id() returns stopped sandboxes.

    Previously, Get on a stopped sandbox returned NOT_FOUND. Now the
    backend returns the historical record with terminal status.
    """
    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults)
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None

    # Wait for sandbox to reach terminal state
    sandbox.wait_until_complete(timeout=60.0).result()

    # Wait for the stopped status to propagate.
    time.sleep(5)

    # from_id should still return the sandbox after it has stopped.
    # The backend may return UNSPECIFIED for the stopped sandbox's status.
    recovered = Sandbox.from_id(sandbox_id).result()
    assert recovered.sandbox_id == sandbox_id
    assert recovered.status in ("completed", "terminated", "failed", "unspecified")


def test_stop_reaches_terminal_through_terminating(sandbox_defaults: SandboxDefaults) -> None:
    """Test that stop() polls through TERMINATING to a real terminal state.

    Validates the full stop lifecycle: stop RPC -> TERMINATING drain ->
    COMPLETED or FAILED. If the backend doesn't support TERMINATING yet,
    the sandbox still reaches a terminal state (TERMINATED on old backends).
    """
    sandbox = Sandbox.run("sleep", "infinity", defaults=sandbox_defaults)
    sandbox.wait()
    assert sandbox.status == SandboxStatus.RUNNING

    sandbox.stop().result()

    assert sandbox.status in (
        SandboxStatus.COMPLETED,
        SandboxStatus.FAILED,
        SandboxStatus.TERMINATED,
    )


def test_stop_raise_on_termination_with_stop_owned(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Test that wait_until_complete(raise_on_termination=True) raises after stop().

    The _stop_owned flag should cause SandboxTerminatedError even when the
    backend's final status is COMPLETED (not TERMINATED).
    """
    from cwsandbox.exceptions import SandboxTerminatedError

    sandbox = Sandbox.run("sleep", "infinity", defaults=sandbox_defaults)
    sandbox.wait()

    sandbox.stop()

    with pytest.raises(SandboxTerminatedError):
        sandbox.wait_until_complete(raise_on_termination=True).result()


def test_natural_exit_no_raise_on_termination(sandbox_defaults: SandboxDefaults) -> None:
    """Test that a naturally exiting sandbox does not raise with raise_on_termination=True.

    A sandbox whose command exits on its own (not via stop()) should NOT raise
    SandboxTerminatedError, even if polling observes TERMINATING during drain.
    """
    sandbox = Sandbox.run("echo", "hello", defaults=sandbox_defaults)

    sandbox.wait_until_complete(raise_on_termination=True, timeout=60.0).result()

    assert sandbox.status in (
        SandboxStatus.COMPLETED,
        SandboxStatus.FAILED,
        SandboxStatus.TERMINATED,
    )


def test_default_command_produces_no_logs(sandbox_defaults: SandboxDefaults) -> None:
    """The default keep-alive command is silent on stdout/stderr while running.

    The docs advertise that the default produces no log output. A regression
    here usually means the shell is emitting job-control chatter (e.g.
    "[1] 5 terminated"), which would surprise users tailing logs and break
    the advertised contract. Post-stop logs are not checked: the backend
    may reap completed sandboxes before the follow-up stream_logs call can
    reach them, which is orthogonal to the log-silence contract.
    """
    sandbox = Sandbox.run(defaults=sandbox_defaults)
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        reader = sandbox.stream_logs(tail_lines=10)
        try:
            lines = list(reader)
        finally:
            reader.close()
        assert lines == [], f"default command produced log output: {lines!r}"
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass


def test_concurrent_stop_and_wait_until_complete(sandbox_defaults: SandboxDefaults) -> None:
    """Both stop() and wait_until_complete() share the same _complete_task.

    This exercises the shared shielded-task semantics end-to-end: an
    in-flight wait_until_complete and a concurrent stop must both resolve
    to the same terminal state without either observing a duplicate poll
    or a divergent outcome. The retry wrapper and post-stop NOT_FOUND
    race handler both sit inside that shared task, so a regression in
    either would surface here as a hang, an exception in one waiter but
    not the other, or a state mismatch.

    Note: the forced-deletion NOT_FOUND path (aviato#798 test plan)
    remains manual-verification until the backend offers deterministic
    NOT_FOUND injection. Unit tests in
    tests/unit/cwsandbox/test_sandbox_polling.py exercise it directly.
    """
    sandbox = Sandbox.run("sleep", "infinity", defaults=sandbox_defaults)
    sandbox.wait()
    assert sandbox.status == SandboxStatus.RUNNING

    wait_ref = sandbox.wait_until_complete(timeout=60.0, raise_on_termination=False)
    stop_ref = sandbox.stop()

    wait_ref.result()
    stop_ref.result()

    assert sandbox.status in (
        SandboxStatus.COMPLETED,
        SandboxStatus.FAILED,
        SandboxStatus.TERMINATED,
    )


# --------------------------------------------------------------------------
# Log-stream resume e2e
# --------------------------------------------------------------------------
#
# These tests cover the wire-additive log session ID / offset fields the
# server emits on every LogEntry, the in-band SESSION_NOT_FOUND
# reject contract on a resume init with an unknown session_id, the
# SDK's transparent auto-reconnect on a transient transport disconnect,
# and resuming a new stream from a caller-saved LogCursor.
#
# The wire protocol is unconditional on supporting servers; the reattach
# behavior is rolled out separately, so the auto-reconnect tests must
# tolerate the registry-miss path (SESSION_NOT_FOUND in-band → SDK falls
# back to a fresh init). The saved-cursor test cannot: a stream started
# from a caller cursor raises SandboxLogResumeError on session loss
# instead of re-initing.
#
# Most tests use a noisy sandbox that emits a deterministic counter to
# stdout so we can assert on byte-level ordering and gaps; the
# saved-cursor test runs its own shell counter.

_LOG_PRODUCER = (
    "import sys, time\n"
    "for i in range(1000):\n"
    "    sys.stdout.write(f'line-{i:04d}\\n')\n"
    "    sys.stdout.flush()\n"
    "    time.sleep(0.05)\n"
)


def _noisy_sandbox(defaults: SandboxDefaults) -> Sandbox:
    """Start a sandbox that prints a counter line every 50ms to stdout.

    The output is line-oriented and ordered, so a downstream test can
    assert on monotonicity and detect gaps or duplicates introduced by
    a reconnect.
    """
    return Sandbox.run("python", "-c", _LOG_PRODUCER, defaults=defaults)


async def _open_log_stream(
    sandbox: Sandbox,
    *,
    follow: bool,
    resume_session_id: str = "",
    resume_offset: int = 0,
) -> UnaryStreamCall[streaming_pb2.StreamLogsRequest, streaming_pb2.LogEntry]:
    """Open a raw StreamLogs RPC against the sandbox.

    Used by the e2e tests below to bypass the SDK's auto-resume machinery
    and exercise the wire protocol directly.
    """
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None

    channel = await sandbox._get_or_create_streaming_channel()
    stub = streaming_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
    request = streaming_pb2.StreamLogsRequest(
        sandbox_id=sandbox_id,
        follow=follow,
        resume_log_session_id=resume_session_id,
        resume_log_offset=resume_offset,
    )
    return stub.StreamLogs(
        request,
        metadata=sandbox._auth_metadata,
    )


def test_log_stream_frames_carry_session_id_and_offset(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Each LogEntry must include a log session ID and cumulative offset.

    Mirrors the contract validated by aviato's
    TestStreamingLogData_CarriesSessionIDAndCumulativeOffset: session_id is
    stable across frames, offset advances by exactly the chunk byte length.

    Skips when the server has not deployed the wire-additive fields yet
    (session_id is empty), which is the expected state in environments
    that pre-date the streaming-resume protocol.
    """
    sandbox = _noisy_sandbox(sandbox_defaults)
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        loop_mgr = _LoopManager.get()

        async def collect_frames() -> list[streaming_pb2.LogEntry]:
            call = await _open_log_stream(sandbox, follow=True)
            frames: list[streaming_pb2.LogEntry] = []
            try:
                async for entry in call:
                    if entry.data:
                        frames.append(entry)
                        if len(frames) >= 3:
                            break
                    if entry.HasField("error"):
                        break
            finally:
                call.cancel()
            return frames

        future = loop_mgr.run_async(asyncio.wait_for(collect_frames(), timeout=30.0))
        frames = future.result(timeout=35.0)

        assert len(frames) >= 3, "noisy sandbox should produce >=3 log frames in 30s"

        if not frames[0].log_session_id:
            pytest.skip(
                "server does not advertise log_session_id on LogEntry;"
                " streaming-resume wire protocol not deployed in this env"
            )

        first_session = frames[0].log_session_id
        last_offset = 0
        for frame in frames:
            assert frame.log_session_id == first_session, (
                f"session_id must be stable across frames: saw {frame.log_session_id!r}"
                f" after {first_session!r}"
            )
            assert frame.next_log_offset > last_offset, (
                "offset must advance strictly monotonically: "
                f"{frame.next_log_offset} <= {last_offset}"
            )
            # offset is cumulative bytes *after* this chunk, so the advance
            # equals chunk byte length exactly.
            assert frame.next_log_offset - last_offset == len(frame.data), (
                f"offset advance ({frame.next_log_offset - last_offset}) must equal"
                f" chunk size ({len(frame.data)})"
            )
            last_offset = frame.next_log_offset
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass


def test_log_resume_with_unknown_session_id_returns_in_band_reject(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """A resume init with an unknown session_id receives an in-band reject.

    Mirrors aviato's TestResumeWithUnknownSessionID_ReturnsInBandSessionNotFound
    for the logs path. The reject travels as a LogStreamError frame, not
    an RPC error, so the SDK can fall back to a fresh init without
    treating the response as a hard transport failure.

    Skips when the server doesn't acknowledge the resume protocol at all
    (no session_id on data frames in a control call).
    """
    sandbox = _noisy_sandbox(sandbox_defaults)
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        loop_mgr = _LoopManager.get()

        async def probe_resume_reject() -> tuple[bool, streaming_pb2.LogEntry | None]:
            # First open a normal stream to confirm the server speaks the
            # resume wire protocol — if it doesn't, the resume init below
            # would just be ignored and the test would assert on a normal
            # log frame, which is not the contract we're testing.
            probe_call = await _open_log_stream(sandbox, follow=True)
            wire_supported = False
            try:
                async for entry in probe_call:
                    if entry.data:
                        wire_supported = bool(entry.log_session_id)
                        break
            finally:
                probe_call.cancel()

            if not wire_supported:
                return False, None

            # Now send a resume init with a fabricated session_id. The
            # server must reply with an in-band LogStreamError carrying
            # code SESSION_NOT_FOUND.
            reject_call = await _open_log_stream(
                sandbox,
                follow=True,
                resume_session_id="this-session-does-not-exist",
                resume_offset=0,
            )
            first: streaming_pb2.LogEntry | None = None
            try:
                async for entry in reject_call:
                    first = entry
                    break
            finally:
                reject_call.cancel()
            return True, first

        future = loop_mgr.run_async(asyncio.wait_for(probe_resume_reject(), timeout=30.0))
        wire_supported, first = future.result(timeout=35.0)

        if not wire_supported:
            pytest.skip(
                "server does not advertise log_session_id on LogEntry;"
                " resume-reject contract is not exercised in this env"
            )

        assert first is not None, (
            "server must respond to a resume init, not silently close the stream"
        )
        assert first.HasField("error"), (
            f"first frame on an unknown resume_session_id must be a LogStreamError; got {first}"
        )
        assert first.error.code == "SESSION_NOT_FOUND", (
            f"unknown resume_session_id must produce SESSION_NOT_FOUND, got"
            f" {first.error.code!r}: {first.error.message!r}"
        )
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass


@pytest.mark.flaky(reruns=0)  # The disconnect is part of the test.
def test_stream_logs_reconnects_with_timestamps(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """timestamps=True must still resume after a forced disconnect.

    Resume requests must not re-send timestamps (backend rejects that shape).
    """
    sandbox = _noisy_sandbox(sandbox_defaults)
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        reader = sandbox.stream_logs(follow=True, timestamps=True)
        first_batch: list[int] = []
        try:
            for line in reader:
                # Timestamp prefix is ISO-8601 then a space; counter is after.
                payload = line.split(" ", 1)[-1] if " " in line else line
                stripped = payload.strip()
                if stripped.startswith("line-"):
                    first_batch.append(int(stripped.split("-", 1)[1]))
                if len(first_batch) >= 5:
                    break

            assert len(first_batch) >= 5

            loop_mgr = _LoopManager.get()

            async def reset_channel() -> None:
                if sandbox._streaming_channel is not None:
                    await sandbox._streaming_channel.close(grace=None)
                    sandbox._streaming_channel = None

            loop_mgr.run_sync(reset_channel())

            new_line_threshold = first_batch[-1] + 5
            second_batch: list[int] = []
            start = time.monotonic()
            for line in reader:
                payload = line.split(" ", 1)[-1] if " " in line else line
                stripped = payload.strip()
                if stripped.startswith("line-"):
                    n = int(stripped.split("-", 1)[1])
                    if n >= new_line_threshold:
                        second_batch.append(n)
                if len(second_batch) >= 3:
                    break
                if time.monotonic() - start > 30.0:
                    break

            assert len(second_batch) >= 3, (
                f"timestamps=True stream must resume after disconnect; "
                f"first={first_batch}, second={second_batch}"
            )
        finally:
            reader.close()
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass


def test_stream_logs_resumes_from_saved_cursor(sandbox_defaults: SandboxDefaults) -> None:
    """A cursor saved from one reader resumes in a new reader with no gap or repeat."""
    sandbox = Sandbox.run(
        "sh",
        "-c",
        "i=0; while true; do echo line-$i; i=$((i+1)); sleep 0.2; done",
        defaults=sandbox_defaults,
    )
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        # close() from a timer unblocks a stalled read; a monotonic check in
        # the loop body would only run after a line arrives.
        reader = sandbox.stream_logs(follow=True)
        seen: list[int] = []
        timer = threading.Timer(30.0, reader.close)
        timer.start()
        try:
            for line in reader:
                seen.append(int(line.strip().split("-", 1)[1]))
                if len(seen) >= 10:
                    break
            cursor = reader.cursor
        finally:
            timer.cancel()
            reader.close()

        assert len(seen) >= 10, f"follow stream should yield 10 lines in 30s; got {seen}"
        assert seen == list(range(seen[0], seen[0] + 10))
        if cursor is None:
            pytest.skip(
                "server does not advertise log_session_id on LogEntry;"
                " streaming-resume wire protocol not deployed in this env"
            )

        time.sleep(2.0)

        resumed = sandbox.stream_logs(follow=True, resume=cursor)
        after: list[int] = []
        timer = threading.Timer(30.0, resumed.close)
        timer.start()
        try:
            for line in resumed:
                after.append(int(line.strip().split("-", 1)[1]))
                if len(after) >= 5:
                    break
        finally:
            timer.cancel()
            resumed.close()

        assert after == list(range(seen[-1] + 1, seen[-1] + 6)), (
            f"resume must continue at line-{seen[-1] + 1}; first={seen}, resumed={after}"
        )
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass


@pytest.mark.flaky(reruns=0)  # The disconnect is part of the test.
def test_stream_logs_reconnects_after_transient_disconnect(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """stream_logs(follow=True) keeps yielding lines across a forced disconnect.

    The SDK captures session_id + offset on each frame and, on a transient
    transport error, transparently re-inits with resume_session_id. This
    test forces a transport disconnect mid-stream and asserts that the
    reader survives and continues to deliver counter lines past the
    point of the disconnect, with counter values strictly newer than
    anything that could have been buffered before the disconnect.

    Note: the deterministic state-machine behavior (which transport
    errors trigger resume, which in-band codes trigger fresh init,
    budget exhaustion) is covered by TestStreamLogsResumeStateMachine
    in tests/unit/cwsandbox/test_sandbox.py — those tests drive the
    full state machine against a programmable stub without needing a
    real backend. This integration test is the end-to-end smoke check
    that the resume loop survives a real gRPC disconnect.

    On environments where resume is not yet rolled out, the SDK falls
    back to a fresh init on the in-band SESSION_NOT_FOUND reject; the
    reader still recovers and continues to deliver new lines, so the
    test passes in either rollout state.
    """
    sandbox = _noisy_sandbox(sandbox_defaults)
    try:
        sandbox.wait()
        assert sandbox.status == SandboxStatus.RUNNING

        reader = sandbox.stream_logs(follow=True)

        # Read a handful of lines so the SDK has captured a session_id
        # and offset. Pause briefly between reads so the producer cannot
        # buffer an unbounded amount of pre-disconnect data into the
        # reader's queue — otherwise the post-disconnect assertion
        # could be satisfied purely by buffered items.
        first_batch: list[int] = []
        try:
            for line in reader:
                stripped = line.strip()
                if stripped.startswith("line-"):
                    first_batch.append(int(stripped.split("-", 1)[1]))
                if len(first_batch) >= 5:
                    break

            assert len(first_batch) >= 5, (
                f"sandbox should emit at least 5 counter lines; got {first_batch}"
            )

            # Force a transient transport disconnect by closing the
            # cached streaming channel. The SDK's _stream_logs_async
            # loop will see an AioRpcError on the in-flight call and
            # either resume via resume_session_id or fall back to a
            # fresh init on SESSION_NOT_FOUND.
            loop_mgr = _LoopManager.get()

            async def reset_channel() -> None:
                if sandbox._streaming_channel is not None:
                    await sandbox._streaming_channel.close(grace=None)
                    sandbox._streaming_channel = None

            loop_mgr.run_sync(reset_channel())

            # Counter values past this point must be strictly newer
            # than anything that could have been buffered before the
            # disconnect. _noisy_sandbox emits roughly one line per 50ms,
            # so within the 30s post-disconnect deadline we expect to
            # observe counters well past the pre-disconnect maximum;
            # require at least PRE_DISCONNECT + 5 so the assertion
            # cannot be satisfied by stale buffered items even if the
            # reader was paused with several seconds of backlog.
            new_line_threshold = first_batch[-1] + 5

            second_batch: list[int] = []
            start = time.monotonic()
            for line in reader:
                stripped = line.strip()
                if stripped.startswith("line-"):
                    n = int(stripped.split("-", 1)[1])
                    if n >= new_line_threshold:
                        second_batch.append(n)
                if len(second_batch) >= 3:
                    break
                if time.monotonic() - start > 30.0:
                    break

            assert len(second_batch) >= 3, (
                f"SDK must deliver counter lines >= {new_line_threshold}"
                f" within 30s after the forced disconnect; got"
                f" first_batch={first_batch}, second_batch={second_batch}"
            )

            for batch in (first_batch, second_batch):
                for i in range(1, len(batch)):
                    assert batch[i] > batch[i - 1], (
                        f"counter must be monotonic within a batch: {batch}"
                    )
        finally:
            reader.close()
    finally:
        try:
            sandbox.stop(missing_ok=True).result()
        except SandboxError:
            pass
