# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Unit tests for Sandbox.purge: request mapping, validation, and results."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from google.protobuf import duration_pb2
from google.rpc import error_details_pb2, status_pb2

from cwsandbox import PurgeResult, Sandbox, SandboxUnavailableError
from cwsandbox._proto import sandbox_pb2

_METADATA = (("authorization", "Bearer test-api-key"),)


class _UnavailableWithRetryInfo(grpc.RpcError):
    """UNAVAILABLE carrying a RetryInfo hint, which delete() would retry."""

    def code(self) -> grpc.StatusCode:
        return grpc.StatusCode.UNAVAILABLE

    def details(self) -> str:
        return "runner unavailable"

    def trailing_metadata(self) -> tuple[tuple[str, bytes], ...]:
        status = status_pb2.Status(code=grpc.StatusCode.UNAVAILABLE.value[0], message="boom")
        status.details.add().Pack(
            error_details_pb2.RetryInfo(retry_delay=duration_pb2.Duration(nanos=1_000_000))
        )
        return (("grpc-status-details-bin", status.SerializeToString()),)


@pytest.fixture
def stub(mock_api_key: str) -> Iterator[MagicMock]:
    channel = MagicMock()
    channel.close = AsyncMock()
    mock_stub = MagicMock()
    mock_stub.PurgeSandboxes = AsyncMock(return_value=sandbox_pb2.PurgeSandboxesResponse())
    with (
        patch("cwsandbox._sandbox.resolve_auth_metadata", return_value=_METADATA),
        patch("cwsandbox._sandbox.parse_grpc_target", return_value=("test:443", True)),
        patch("cwsandbox._sandbox.create_channel", return_value=channel),
        patch("cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub", return_value=mock_stub),
    ):
        yield mock_stub


def _sent(stub: MagicMock) -> tuple[sandbox_pb2.PurgeSandboxesRequest, dict[str, Any]]:
    stub.PurgeSandboxes.assert_awaited_once()
    args, kwargs = stub.PurgeSandboxes.call_args
    return args[0], kwargs


class TestSandboxPurgeRequest:
    @pytest.mark.asyncio
    async def test_tags_and_dry_run_are_sent(self, stub: MagicMock) -> None:
        await Sandbox.purge(["team-a", "run-1"], dry_run=True, timeout_seconds=12.5)

        request, kwargs = _sent(stub)
        assert list(request.tags) == ["team-a", "run-1"]
        assert request.dry_run is True
        assert request.purge_all is False
        assert kwargs == {"timeout": 12.5, "metadata": _METADATA}

    @pytest.mark.asyncio
    async def test_tags_tuple_is_accepted(self, stub: MagicMock) -> None:
        await Sandbox.purge(("team-a",))

        request, _ = _sent(stub)
        assert list(request.tags) == ["team-a"]
        assert request.dry_run is False

    @pytest.mark.asyncio
    async def test_purge_all_sends_no_tags(self, stub: MagicMock) -> None:
        await Sandbox.purge(purge_all=True, dry_run=True)

        request, _ = _sent(stub)
        assert request.purge_all is True
        assert request.dry_run is True
        assert list(request.tags) == []

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param({"tags": ["team-a"]}, id="tags"),
            pytest.param({"purge_all": True}, id="purge_all"),
            pytest.param({"tags": ["team-a"], "dry_run": True}, id="dry_run"),
        ],
    )
    @pytest.mark.asyncio
    async def test_request_id_is_never_sent(self, stub: MagicMock, call: dict[str, Any]) -> None:
        await Sandbox.purge(**call)

        request, _ = _sent(stub)
        assert "request_id" not in {field.name for field, _ in request.ListFields()}


class TestSandboxPurgeValidation:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({}, "needs non-empty tags", id="neither"),
            pytest.param({"tags": []}, "needs non-empty tags", id="empty-list"),
            pytest.param({"tags": ()}, "needs non-empty tags", id="empty-tuple"),
            pytest.param({"tags": ["a"], "purge_all": True}, "not both", id="both"),
            pytest.param({"dry_run": True}, "needs non-empty tags", id="dry-run-only"),
        ],
    )
    def test_rejects_neither_or_both_selectors(
        self, stub: MagicMock, kwargs: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            Sandbox.purge(**kwargs)

        stub.PurgeSandboxes.assert_not_called()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"tags": "team-a"}, "bare string", id="bare-string-tags"),
            pytest.param({"tags": ["a", 1]}, "only strings", id="non-string-tag"),
            pytest.param({"purge_all": 1}, "purge_all must be a bool", id="truthy-purge-all"),
            pytest.param(
                {"tags": ["a"], "purge_all": "false"},
                "purge_all must be a bool",
                id="str-purge-all",
            ),
            pytest.param({"tags": ["a"], "dry_run": None}, "dry_run must be a bool", id="none"),
        ],
    )
    def test_rejects_wrong_types(self, stub: MagicMock, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(TypeError, match=match):
            Sandbox.purge(**kwargs)

        stub.PurgeSandboxes.assert_not_called()


class TestSandboxPurgeResult:
    @pytest.mark.asyncio
    async def test_maps_response(self, stub: MagicMock) -> None:
        stub.PurgeSandboxes.return_value = sandbox_pb2.PurgeSandboxesResponse(
            purge_count=3,
            failed_sandbox_ids=["sb-1", "sb-2"],
            retryable_failed_sandbox_ids=["sb-2"],
        )

        result = await Sandbox.purge(["team-a"])

        assert result == PurgeResult(
            purge_count=3,
            failed_sandbox_ids=("sb-1", "sb-2"),
            retryable_failed_sandbox_ids=("sb-2",),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.purge_count = 0  # type: ignore[misc]

    def test_sync_result_of_empty_response(self, stub: MagicMock) -> None:
        result = Sandbox.purge(["team-a"], dry_run=True).result()

        assert result == PurgeResult(purge_count=0)
        assert result.failed_sandbox_ids == ()
        assert result.retryable_failed_sandbox_ids == ()

    @pytest.mark.asyncio
    async def test_hinted_unavailable_is_not_retried(self, stub: MagicMock) -> None:
        stub.PurgeSandboxes.side_effect = _UnavailableWithRetryInfo()

        with pytest.raises(SandboxUnavailableError):
            await Sandbox.purge(["team-a"])

        assert stub.PurgeSandboxes.await_count == 1
