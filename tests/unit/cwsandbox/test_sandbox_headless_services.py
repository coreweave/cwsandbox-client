# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Unit tests for headless_services: create mapping, template overrides, read-back."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cwsandbox import Sandbox, SandboxDefaults, SandboxStatus, Session
from cwsandbox._proto import sandbox_pb2
from cwsandbox._sandbox import _Terminal

_ID = "headless-id"


def _response(
    *, headless_services: bool = False, state: int = sandbox_pb2.STATE_PENDING
) -> sandbox_pb2.Sandbox:
    return sandbox_pb2.Sandbox(
        sandbox_id=_ID,
        spec=sandbox_pb2.SandboxSpec(headless_services=headless_services),
        status=sandbox_pb2.SandboxStatus(state=state),
    )


def _stub(response: sandbox_pb2.Sandbox) -> MagicMock:
    stub = MagicMock()
    stub.CreateSandbox = AsyncMock(return_value=response)
    stub.CreateSandboxFromTemplate = AsyncMock(return_value=response)
    return stub


def _with_stub(stub: MagicMock) -> Any:
    async def ensure_client(sandbox: Sandbox) -> None:
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = stub

    return patch.object(Sandbox, "_ensure_client", ensure_client)


def _finish(sandbox: Sandbox) -> None:
    sandbox._state = _Terminal(sandbox_id=_ID, status=SandboxStatus.COMPLETED)


def _sent_spec(stub: MagicMock) -> sandbox_pb2.SandboxSpec:
    return stub.CreateSandbox.call_args.args[0].sandbox.spec


def _spec_sets_field(spec: sandbox_pb2.SandboxSpec) -> bool:
    return any(field.name == "headless_services" for field, _ in spec.ListFields())


class TestCreateRequest:
    def test_unset_sends_nothing(self) -> None:
        stub = _stub(_response())
        with _with_stub(stub):
            sandbox = Sandbox.run()
        assert not _spec_sets_field(_sent_spec(stub))
        _finish(sandbox)

    def test_true_is_sent(self) -> None:
        stub = _stub(_response(headless_services=True))
        with _with_stub(stub):
            sandbox = Sandbox.run(headless_services=True)
        assert _sent_spec(stub).headless_services is True
        _finish(sandbox)

    def test_false_matches_the_default(self) -> None:
        stub = _stub(_response())
        with _with_stub(stub):
            sandbox = Sandbox.run(headless_services=False)
        spec = _sent_spec(stub)
        assert spec.headless_services is False
        assert not _spec_sets_field(spec)
        _finish(sandbox)

    def test_defaults_apply_and_explicit_value_wins(self) -> None:
        defaults = SandboxDefaults(headless_services=True)
        stub = _stub(_response(headless_services=True))
        with _with_stub(stub):
            inherited = Sandbox.run(defaults=defaults)
        assert _sent_spec(stub).headless_services is True
        _finish(inherited)

        stub = _stub(_response())
        with _with_stub(stub):
            overridden = Sandbox.run(defaults=defaults, headless_services=False)
        assert _sent_spec(stub).headless_services is False
        _finish(overridden)

    def test_defaults_from_dict(self) -> None:
        assert SandboxDefaults.from_dict({"headless_services": True}).headless_services is True

    def test_session_sandbox_forwards(self) -> None:
        stub = _stub(_response(headless_services=True))
        sandbox = Session().sandbox(headless_services=True)
        with _with_stub(stub):
            sandbox.start().result()
        assert _sent_spec(stub).headless_services is True
        _finish(sandbox)

    def test_session_function_forwards(self) -> None:
        @Session().function(headless_services=True)
        def compute() -> None:
            return None

        assert compute._headless_services is True

    def test_run_from_file_rejects(self) -> None:
        with pytest.raises(
            TypeError,
            match=r"CreateSandboxFromFile does not accept headless_services; use Sandbox\.run\(\)",
        ):
            Sandbox.run_from_file(
                b"services:\n  main:\n    image: python:3.11\n",
                primary_service="main",
                headless_services=True,
            )


class TestTemplateOverrides:
    @pytest.mark.parametrize("value", [True, False])
    def test_explicit_value_is_present(self, value: bool) -> None:
        stub = _stub(_response(headless_services=value))
        with _with_stub(stub):
            sandbox = Sandbox.run_from_template("tmpl-id", headless_services=value)
        overrides = stub.CreateSandboxFromTemplate.call_args.args[0].overrides
        assert overrides.HasField("headless_services")
        assert overrides.headless_services is value
        assert not overrides.containers
        _finish(sandbox)

    def test_unset_keeps_template_value(self) -> None:
        stub = _stub(_response(headless_services=True))
        with _with_stub(stub):
            sandbox = Sandbox.run_from_template(
                "tmpl-id", defaults=SandboxDefaults(headless_services=True)
            )
        overrides = stub.CreateSandboxFromTemplate.call_args.args[0].overrides
        assert not overrides.HasField("headless_services")
        assert sandbox.headless_services is True
        _finish(sandbox)


class TestReadBack:
    @pytest.mark.parametrize("value", [None, True, False])
    def test_requested_value_before_create(self, value: bool | None) -> None:
        assert Sandbox(headless_services=value).headless_services is value

    def test_create_response_is_echoed(self) -> None:
        stub = _stub(_response(headless_services=True))
        with _with_stub(stub):
            sandbox = Sandbox.run(headless_services=True)
        assert sandbox.headless_services is True
        _finish(sandbox)

    def test_response_overrides_requested_value(self) -> None:
        stub = _stub(_response(headless_services=False))
        with _with_stub(stub):
            sandbox = Sandbox.run(headless_services=True)
        assert sandbox.headless_services is False
        _finish(sandbox)

    @pytest.mark.asyncio
    async def test_list_and_from_id_read_back(self, mock_api_key: str) -> None:
        stub = MagicMock()
        stub.ListSandboxes = AsyncMock(
            return_value=sandbox_pb2.ListSandboxesResponse(
                sandboxes=[_response(headless_services=True, state=sandbox_pb2.STATE_RUNNING)]
            )
        )
        stub.GetSandbox = AsyncMock(
            return_value=_response(headless_services=True, state=sandbox_pb2.STATE_RUNNING)
        )
        channel = MagicMock()
        channel.close = AsyncMock()
        with (
            patch("cwsandbox._sandbox.parse_grpc_target", return_value=("test:443", True)),
            patch("cwsandbox._sandbox.create_channel", return_value=channel),
            patch("cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub", return_value=stub),
        ):
            listed = await Sandbox.list()
            fetched = await Sandbox.from_id(_ID)
        assert [sb.headless_services for sb in listed] == [True]
        assert fetched.headless_services is True
