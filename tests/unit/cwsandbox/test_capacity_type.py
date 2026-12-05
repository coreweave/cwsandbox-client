# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Create-time capacity selection and response verification."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cwsandbox import CapacityType, Sandbox, SandboxDefaults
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


def test_invalid_capacity_is_rejected_before_create() -> None:
    with pytest.raises(ValueError, match="invalid-capacity"):
        Sandbox(capacity_type="invalid-capacity")
