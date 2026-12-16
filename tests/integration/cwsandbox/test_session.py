# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Integration tests for cwsandbox._session module.

These tests require a running CWSandbox backend.
Set CWSANDBOX_BASE_URL and CWSANDBOX_API_KEY environment variables before running.
"""

from datetime import timedelta
from uuid import uuid4

import pytest

from cwsandbox import Sandbox, SandboxDefaults, results, wait
from tests.integration.conftest import retry_on_disconnect

pytestmark = retry_on_disconnect

GLOBAL_CONSTANT = 42


def test_session_create_sandbox(sandbox_defaults: SandboxDefaults) -> None:
    """Test creating sandbox via session."""
    with Sandbox.session(sandbox_defaults) as session:
        sandbox = session.sandbox(command="sleep", args=["infinity"])

        # sandbox_id is assigned on first operation (deferred-start)
        result = sandbox.exec(["echo", "from session"]).result()
        assert result.returncode == 0
        assert sandbox.sandbox_id is not None


def test_session_sandbox_accepts_request_timeout_seconds(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """session.sandbox must accept request_timeout_seconds (1.x migration path)."""
    with Sandbox.session(sandbox_defaults) as session:
        sandbox = session.sandbox(
            command="sleep",
            args=["infinity"],
            request_timeout_seconds=120.0,
        )
        result = sandbox.exec(["echo", "timeout-ok"]).result()
        assert result.returncode == 0
        assert sandbox._request_timeout_seconds == 120.0


def test_session_multiple_sandboxes(sandbox_defaults: SandboxDefaults) -> None:
    """Test session managing multiple sandboxes."""
    with Sandbox.session(sandbox_defaults) as session:
        sb1 = session.sandbox(command="sleep", args=["infinity"])
        sb2 = session.sandbox(command="sleep", args=["infinity"])

        r1 = sb1.exec(["echo", "sandbox-1"]).result()
        r2 = sb2.exec(["echo", "sandbox-2"]).result()

        assert r1.stdout.strip() == "sandbox-1"
        assert r2.stdout.strip() == "sandbox-2"


def test_session_function_json(sandbox_defaults: SandboxDefaults) -> None:
    """Test session function execution with JSON serialization."""
    with Sandbox.session(sandbox_defaults) as session:

        @session.function()
        def create_dict(key: str, value: int) -> dict[str, int]:
            return {key: value}

        result = create_dict.remote("test", 42).result()

        assert result == {"test": 42}


def test_session_function_with_closure(sandbox_defaults: SandboxDefaults) -> None:
    """Test session function with closure variables."""
    multiplier = 10

    with Sandbox.session(sandbox_defaults) as session:

        @session.function()
        def multiply(x: int) -> int:
            return x * multiplier

        result = multiply.remote(5).result()

        assert result == 50


def test_session_function_raises_exception(sandbox_defaults: SandboxDefaults) -> None:
    """Test that exceptions from sandbox functions are properly propagated."""
    from cwsandbox.exceptions import SandboxExecutionError

    with Sandbox.session(sandbox_defaults) as session:

        @session.function()
        def raises_value_error() -> None:
            raise ValueError("test error message")

        with pytest.raises(SandboxExecutionError) as exc_info:
            raises_value_error.remote().result()

        assert exc_info.value.exec_result is not None
        assert exc_info.value.exec_result.returncode != 0


def test_session_function_with_global_variables(sandbox_defaults: SandboxDefaults) -> None:
    """Test function execution with module-level global variables."""
    with Sandbox.session(sandbox_defaults) as session:

        @session.function()
        def use_global() -> int:
            return GLOBAL_CONSTANT * 2

        result = use_global.remote().result()

        assert result == 84


def test_session_sandbox_after_close_raises(sandbox_defaults: SandboxDefaults) -> None:
    """Test creating sandbox after session.close() raises SandboxError."""
    from cwsandbox.exceptions import SandboxError

    session = Sandbox.session(sandbox_defaults)

    session.close().result()

    with pytest.raises(SandboxError) as exc_info:
        session.sandbox()

    assert "closed" in str(exc_info.value).lower()


def test_session_close_stops_orphaned_sandboxes(sandbox_defaults: SandboxDefaults) -> None:
    """Test session.close() stops sandboxes that weren't manually stopped."""
    with Sandbox.session(sandbox_defaults) as session:
        sandbox = session.sandbox(command="sleep", args=["infinity"])
        sandbox.wait()  # trigger auto-start so sandbox has an ID to stop

        assert sandbox.sandbox_id is not None
        assert session.sandbox_count == 1
        # Intentionally NOT calling __aexit__ - sandbox is orphaned

    # Session close should have stopped the orphaned sandbox
    assert session.sandbox_count == 0


# Async context manager tests


@pytest.mark.asyncio
async def test_session_async_context_manager(sandbox_defaults: SandboxDefaults) -> None:
    """Test async context manager for Session.

    Verifies that 'async with Session(...)' properly:
    1. Creates and manages sandboxes
    2. Allows await on exec() and file operations
    3. Properly cleans up (stops all sandboxes) on exit

    This is a regression test for event loop routing bugs where __aexit__
    directly awaited async operations instead of routing through _LoopManager.
    """
    from cwsandbox import Session

    async with Session(sandbox_defaults) as session:
        # Create sandbox through session
        sandbox = session.sandbox(command="sleep", args=["infinity"])

        # Use await pattern (not .result()) - first exec triggers auto-start
        result = await sandbox.exec(["echo", "async session"])
        assert result.returncode == 0
        assert result.stdout.strip() == "async session"
        assert sandbox.sandbox_id is not None

        # Verify session.list() works with await
        sandboxes = await session.list()
        assert len(sandboxes) >= 1

    # After exiting, all session sandboxes should be cleaned up
    assert session.sandbox_count == 0


# List show_terminated tests


def test_session_list_show_terminated(sandbox_defaults: SandboxDefaults) -> None:
    """Test session.list(show_terminated=True) returns terminal sandboxes.

    Creates a sandbox via session, lets it complete, then verifies that
    session.list(show_terminated=True) returns it while the default
    session.list() excludes it.
    """
    import time
    import uuid

    unique_tag = f"e2e-session-stopped-{uuid.uuid4().hex[:8]}"
    defaults = sandbox_defaults.with_overrides(tags=sandbox_defaults.merge_tags([unique_tag]))

    with Sandbox.session(defaults) as session:
        sandbox = session.sandbox(command="echo", args=["hello"])
        sandbox.wait_until_complete(timeout=60.0).result()
        sandbox_id = sandbox.sandbox_id
        assert sandbox_id is not None

    # Session is closed, sandbox is stopped. Wait for the status to propagate.
    time.sleep(5)

    # Use a fresh session to list with the same tags
    with Sandbox.session(defaults) as session:
        # Default list should exclude the stopped sandbox (eventually)
        for _ in range(15):
            active = session.list().result()
            ids = [sb.sandbox_id for sb in active]
            if sandbox_id not in ids:
                break
            time.sleep(2)

        # show_terminated should include it.
        # The status may not yet reflect the final terminal state, so we only
        # assert the sandbox is returned — not a specific status.
        found = False
        for _ in range(15):
            all_sandboxes = session.list(show_terminated=True).result()
            for sb in all_sandboxes:
                if sb.sandbox_id == sandbox_id:
                    found = True
                    break
            if found:
                break
            time.sleep(1)

        assert found, f"Stopped sandbox {sandbox_id} not found with show_terminated=True"


def test_session_list_terminal_status_filter(sandbox_defaults: SandboxDefaults) -> None:
    """Test that session.list with a terminal status filter returns stopped sandboxes.

    A terminal status filter automatically widens the search,
    even without show_terminated=True.

    The sandbox is created outside the session context manager to avoid
    session.close() calling stop(), which would change the status from
    COMPLETED to TERMINATED.
    """
    import time
    import uuid

    unique_tag = f"e2e-session-status-filter-{uuid.uuid4().hex[:8]}"
    defaults = sandbox_defaults.with_overrides(tags=sandbox_defaults.merge_tags([unique_tag]))

    # Create sandbox directly (not via session) so it reaches COMPLETED
    # without being stopped by session cleanup.
    sandbox = Sandbox.run("echo", "hello", defaults=defaults, tags=[unique_tag])
    sandbox_id = sandbox.sandbox_id
    assert sandbox_id is not None
    sandbox.wait_until_complete(timeout=60.0).result()

    # Use session.list() with terminal status filter to find it
    with Sandbox.session(defaults) as session:
        found = False
        for _ in range(15):
            sandboxes = session.list(status="completed").result()
            for sb in sandboxes:
                if sb.sandbox_id == sandbox_id:
                    assert sb.status == "completed"
                    found = True
                    break
            if found:
                break
            time.sleep(1)

        assert found, f"Sandbox {sandbox_id} not found with status='completed' filter via session"


def test_reconnect_then_adopt(sandbox_defaults: SandboxDefaults) -> None:
    """Only adoption transfers cleanup responsibility to the session."""
    tag = f"adopt-{uuid4().hex[:12]}"
    with Sandbox.run(defaults=sandbox_defaults, tags=[tag]) as source:
        source.wait()
        assert source.sandbox_id
        with Sandbox.session(sandbox_defaults) as session:
            reconnected = session.from_id(source.sandbox_id, adopt=False).result()
            assert session.sandbox_count == 0
            assert reconnected.created_at is not None
            assert reconnected.created_at.utcoffset() == timedelta(0)
            listed = Sandbox.list(tags=[tag]).result()
            assert [item.sandbox_id for item in listed] == [source.sandbox_id]
            assert listed[0].created_at == reconnected.created_at
            for handle in (reconnected, listed[0]):
                assert tag in handle.tags
                assert set(sandbox_defaults.tags) <= set(handle.tags)
            session.adopt(reconnected)
            assert session.sandbox_count == 1
            assert reconnected.exec(["printf", "adopted"]).result().stdout == "adopted"
        assert not Sandbox.list(tags=[tag]).result()


def test_remote_map_preserves_input_order(sandbox_defaults: SandboxDefaults) -> None:
    with Sandbox.session(sandbox_defaults) as session:

        @session.function()
        def add(left: int, right: int) -> int:
            return left + right

        refs = add.map([(4, 5), (1, 2)])
        done, pending = wait(refs, timeout=90)
        assert len(done) == len(refs)
        assert not pending
        assert results(refs) == [9, 3]
