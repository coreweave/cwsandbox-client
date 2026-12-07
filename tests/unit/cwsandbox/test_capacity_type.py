# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Create-time capacity selection and response verification."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest

from cwsandbox import CapacityType, Sandbox, SandboxDefaults, Session
from cwsandbox._proto import sandbox_pb2
from cwsandbox.exceptions import SandboxError


def _response(
    *,
    requested: int = sandbox_pb2.CAPACITY_TYPE_UNSPECIFIED,
    applied: int = sandbox_pb2.CAPACITY_TYPE_UNSPECIFIED,
) -> sandbox_pb2.Sandbox:
    return sandbox_pb2.Sandbox(
        sandbox_id="capacity-test",
        spec=sandbox_pb2.SandboxSpec(capacity_type=requested),
        status=sandbox_pb2.SandboxStatus(effective_capacity_type=applied),
    )


def _stub(response: sandbox_pb2.Sandbox) -> MagicMock:
    stub = MagicMock()
    stub.CreateSandbox = AsyncMock(return_value=response)
    stub.CreateSandboxFromTemplate = AsyncMock(return_value=response)
    stub.DeleteSandbox = AsyncMock()
    return stub


def _client(stub: MagicMock) -> Any:
    async def ensure_client(sandbox: Sandbox) -> None:
        sandbox._stub = stub

    return patch.object(Sandbox, "_ensure_client", ensure_client)


def test_preemptible_create_confirms_applied_capacity(mock_api_key: str) -> None:
    stub = _stub(_response(applied=sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE))
    with _client(stub):
        sandbox = Sandbox.run(capacity_type=CapacityType.PREEMPTIBLE)

    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == (
        sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE
    )
    assert sandbox.sandbox_id == "capacity-test"
    stub.DeleteSandbox.assert_not_called()


def test_older_gateway_create_is_deleted_and_raises(mock_api_key: str) -> None:
    # An older gateway ignores the new request field and omits the status echo.
    stub = _stub(_response())
    with _client(stub), pytest.raises(SandboxError, match="applied capacity type"):
        Sandbox.run(capacity_type="preemptible")

    request = stub.DeleteSandbox.call_args.args[0]
    assert request.sandbox_id == "capacity-test"
    assert request.allow_missing
    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == (
        sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE
    )


@pytest.mark.parametrize(
    ("requested", "applied"),
    [
        (CapacityType.PREEMPTIBLE, sandbox_pb2.CAPACITY_TYPE_ON_DEMAND),
        (CapacityType.ON_DEMAND, sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE),
        (CapacityType.ON_DEMAND, sandbox_pb2.CAPACITY_TYPE_UNSPECIFIED),
    ],
)
def test_wrong_applied_capacity_is_deleted(
    mock_api_key: str, requested: CapacityType, applied: int
) -> None:
    stub = _stub(_response(applied=applied))
    with _client(stub), pytest.raises(SandboxError, match="applied capacity type"):
        Sandbox.run(capacity_type=requested)

    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == (
        sandbox_pb2.CapacityType.Value(f"CAPACITY_TYPE_{requested.name}")
    )
    assert stub.DeleteSandbox.call_args.args[0].sandbox_id == "capacity-test"


def test_cleanup_failure_preserves_capacity_error(mock_api_key: str) -> None:
    stub = _stub(_response(applied=sandbox_pb2.CAPACITY_TYPE_ON_DEMAND))
    cleanup_error = grpc.RpcError("cleanup failed")
    stub.DeleteSandbox.side_effect = cleanup_error

    with _client(stub), pytest.raises(SandboxError, match="applied capacity type") as exc:
        Sandbox.run(capacity_type=CapacityType.PREEMPTIBLE)

    stub.DeleteSandbox.assert_awaited_once()
    assert exc.value.__cause__ is cleanup_error
    assert "Failed to delete sandbox capacity-test" in exc.value.__notes__


def test_template_preemptible_echo_is_checked(mock_api_key: str) -> None:
    stub = _stub(_response(requested=sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE))
    with _client(stub), pytest.raises(SandboxError, match="applied capacity type"):
        Sandbox.run_from_template("template-id")

    stub.DeleteSandbox.assert_awaited_once()


def test_defaults_and_template_override(mock_api_key: str) -> None:
    stub = _stub(_response(applied=sandbox_pb2.CAPACITY_TYPE_ON_DEMAND))
    with _client(stub):
        sandbox = Sandbox.run_from_template(
            "template-id",
            defaults=SandboxDefaults(capacity_type=CapacityType.PREEMPTIBLE),
            capacity_type=CapacityType.ON_DEMAND,
        )

    assert stub.CreateSandboxFromTemplate.call_args.args[0].overrides.capacity_type == (
        sandbox_pb2.CAPACITY_TYPE_ON_DEMAND
    )
    assert sandbox.sandbox_id == "capacity-test"


def test_direct_create_uses_capacity_default(mock_api_key: str) -> None:
    stub = _stub(_response(applied=sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE))
    with _client(stub):
        Sandbox.run(defaults=SandboxDefaults(capacity_type="preemptible"))

    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == (
        sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE
    )


@pytest.mark.parametrize(
    ("default", "explicit", "expected"),
    [
        (None, CapacityType.PREEMPTIBLE, sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE),
        (CapacityType.PREEMPTIBLE, None, sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE),
        (CapacityType.PREEMPTIBLE, CapacityType.ON_DEMAND, sandbox_pb2.CAPACITY_TYPE_ON_DEMAND),
    ],
)
def test_session_sandbox_forwards_capacity(
    mock_api_key: str,
    default: CapacityType | None,
    explicit: CapacityType | None,
    expected: int,
) -> None:
    stub = _stub(_response(applied=expected))
    session = Session(SandboxDefaults(capacity_type=default))
    with _client(stub):
        sandbox = session.sandbox(capacity_type=explicit)
        sandbox.start().result()

    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [None, CapacityType.ON_DEMAND])
async def test_session_function_rejects_wrong_capacity_before_execution(
    mock_api_key: str, explicit: CapacityType | None
) -> None:
    default = CapacityType.PREEMPTIBLE
    requested = explicit or default
    applied = (
        sandbox_pb2.CAPACITY_TYPE_PREEMPTIBLE
        if requested is CapacityType.ON_DEMAND
        else sandbox_pb2.CAPACITY_TYPE_ON_DEMAND
    )
    stub = _stub(_response(applied=applied))
    session = Session(SandboxDefaults(capacity_type=default))

    @session.function(capacity_type=explicit)
    def compute() -> int:
        return 1

    with (
        _client(stub),
        patch.object(Sandbox, "write_file") as write_file,
        patch.object(Sandbox, "exec") as exec_command,
        pytest.raises(SandboxError, match="applied capacity type"),
    ):
        await compute._execute_async()

    assert stub.CreateSandbox.call_args.args[0].sandbox.spec.capacity_type == (
        sandbox_pb2.CapacityType.Value(f"CAPACITY_TYPE_{requested.name}")
    )
    stub.DeleteSandbox.assert_awaited_once()
    write_file.assert_not_called()
    exec_command.assert_not_called()


def test_invalid_capacity_is_rejected_before_create() -> None:
    with pytest.raises(ValueError, match="invalid-capacity"):
        Sandbox(capacity_type="invalid-capacity")
