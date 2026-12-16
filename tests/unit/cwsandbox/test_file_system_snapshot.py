# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Unit tests for file-system snapshot (FSS) functionality."""

from __future__ import annotations

import asyncio
import dataclasses
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from google.protobuf import timestamp_pb2
from google.rpc import error_details_pb2, status_pb2

import cwsandbox._sandbox as sandbox_module
from cwsandbox import (
    FileSystemSnapshotBucketConfig,
    FileSystemSnapshotBucketMode,
    FileSystemSnapshotOptions,
    FileSystemSnapshotStatus,
    FileSystemSnapshotTrigger,
    ResourceScope,
    Sandbox,
    SandboxDefaults,
    SandboxStatus,
    ScratchVolumeOptions,
)
from cwsandbox._defaults import (
    DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS,
    DEFAULT_FSS_STOP_GRACE_FALLBACK_SECONDS,
    DEFAULT_FSS_STOP_TIMEOUT_SECONDS,
)
from cwsandbox._error_info import (
    CWSANDBOX_FSS_BACKEND_THROTTLED,
    CWSANDBOX_FSS_BUCKET_MISMATCH,
    CWSANDBOX_FSS_BUCKET_PROVISIONING,
    CWSANDBOX_FSS_INFLIGHT_LIMIT,
    CWSANDBOX_FSS_NOT_FOUND,
    CWSANDBOX_FSS_NOT_READY,
    CWSANDBOX_FSS_NOT_SUPPORTED,
    CWSANDBOX_FSS_QUOTA_EXCEEDED,
    CWSANDBOX_FSS_RESTORE_FAILED,
    CWSANDBOX_FSS_SIZE_EXCEEDED,
    CWSANDBOX_FSS_WAIT_TIMEOUT,
    CWSANDBOX_INVALID_REQUEST,
)
from cwsandbox._proto import resource_scope_pb2, sandbox_pb2, settings_pb2
from cwsandbox._sandbox import _NotStarted, _Running, _Starting, _Stopping, _Terminal
from cwsandbox.exceptions import (
    SandboxError,
    SandboxRequestTimeoutError,
    SandboxSnapshotError,
    SandboxTimeoutError,
    SandboxUnavailableError,
    SnapshotBackendThrottledError,
    SnapshotBucketMismatchError,
    SnapshotBucketProvisioningError,
    SnapshotNotFoundError,
    SnapshotNotReadyError,
    SnapshotNotSupportedError,
    SnapshotOnStopConflictError,
    SnapshotQuotaExceededError,
    SnapshotSizeExceededError,
    SnapshotWaitTimeoutError,
)


def _fss_rpc_error(
    reason: str, code: grpc.StatusCode = grpc.StatusCode.FAILED_PRECONDITION
) -> grpc.RpcError:
    """Build an RpcError carrying an AIP-193 ErrorInfo with the given FSS reason."""
    info = error_details_pb2.ErrorInfo(reason=reason, domain="cwsandbox.com")
    status = status_pb2.Status(message="boom")
    status.details.add().Pack(info)
    status_bytes = status.SerializeToString()

    class _Err(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return code

        def details(self) -> str:
            return "boom"

        def trailing_metadata(self) -> list[tuple[str, bytes]]:  # type: ignore[override]
            return [("grpc-status-details-bin", status_bytes)]

    return _Err()


def _bare_rpc_error(code: grpc.StatusCode, details: str = "boom") -> grpc.RpcError:
    """Build an RpcError with only a status code (no AIP-193 details)."""

    class _Err(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return code

        def details(self) -> str:
            return details

        def trailing_metadata(self) -> list[tuple[str, bytes]]:  # type: ignore[override]
            return []

    return _Err()


# ---------------------------------------------------------------------------
# FileSystemSnapshotOptions
# ---------------------------------------------------------------------------


class TestFileSystemSnapshotOptions:
    def test_mount_path_optional(self) -> None:
        opts = FileSystemSnapshotOptions(size="10Gi")
        assert opts.mount_path is None
        scratch = opts.to_scratch_volume()
        assert scratch.mount_path is None
        assert scratch.name == "workspace"
        assert scratch.size == "10Gi"

    def test_minimal(self) -> None:
        opts = FileSystemSnapshotOptions(mount_path="/workspace")
        assert opts.mount_path == "/workspace"
        assert opts.size is None
        assert opts.file_system_snapshot_id is None

    def test_restore(self) -> None:
        opts = FileSystemSnapshotOptions(
            mount_path="/data", size="10Gi", file_system_snapshot_id="fss-1"
        )
        assert opts.size == "10Gi"
        assert opts.file_system_snapshot_id == "fss-1"

    def test_empty_optionals_normalized_to_none(self) -> None:
        opts = FileSystemSnapshotOptions(mount_path="/data", size="", file_system_snapshot_id="")
        assert opts.size is None
        assert opts.file_system_snapshot_id is None

    @pytest.mark.parametrize("bad", ["", "relative/path", "/"])
    def test_invalid_mount_path_raises(self, bad: str) -> None:
        with pytest.raises(ValueError):
            FileSystemSnapshotOptions(mount_path=bad)

    def test_frozen(self) -> None:
        opts = FileSystemSnapshotOptions(mount_path="/workspace")
        with pytest.raises(dataclasses.FrozenInstanceError):
            opts.mount_path = "/other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Proto conversions
# ---------------------------------------------------------------------------


class TestProtoConversions:
    @pytest.mark.parametrize("value", [0, 999])
    def test_unknown_or_missing_scope(self, value: int) -> None:
        record = sandbox_module._snapshot_from_proto(sandbox_pb2.FileSystemSnapshot(scope=value))
        assert record.scope == ResourceScope.UNSPECIFIED
        assert record.create_user_id == ""

    @pytest.mark.parametrize(
        ("proto_value", "expected"),
        [
            (sandbox_pb2.SNAPSHOT_STATE_CREATING, FileSystemSnapshotStatus.CREATING),
            (sandbox_pb2.SNAPSHOT_STATE_READY, FileSystemSnapshotStatus.READY),
            (sandbox_pb2.SNAPSHOT_STATE_FAILED, FileSystemSnapshotStatus.FAILED),
            (sandbox_pb2.SNAPSHOT_STATE_DELETING, FileSystemSnapshotStatus.DELETING),
        ],
    )
    def test_status_from_proto(self, proto_value: int, expected: FileSystemSnapshotStatus) -> None:
        assert sandbox_module._fss_status_from_proto(proto_value) == expected

    def test_status_from_proto_unknown(self) -> None:
        assert sandbox_module._fss_status_from_proto(999) == FileSystemSnapshotStatus.UNSPECIFIED

    def test_trigger_from_proto(self) -> None:
        assert (
            sandbox_module._fss_trigger_from_proto(sandbox_pb2.SNAPSHOT_TRIGGER_ON_DELETE)
            == FileSystemSnapshotTrigger.ON_DELETE
        )
        assert (
            sandbox_module._fss_trigger_from_proto(sandbox_pb2.SNAPSHOT_TRIGGER_MANUAL)
            == FileSystemSnapshotTrigger.MANUAL
        )

    def test_bucket_mode_from_proto(self) -> None:
        assert (
            sandbox_module._fss_bucket_mode_from_proto(
                settings_pb2.FILE_SYSTEM_SNAPSHOT_BUCKET_MODE_BRING_YOUR_OWN
            )
            == FileSystemSnapshotBucketMode.BRING_YOUR_OWN
        )

    def test_snapshot_from_proto(self) -> None:
        ts = timestamp_pb2.Timestamp()
        ts.FromJsonString("2026-06-07T10:00:00Z")
        proto = sandbox_pb2.FileSystemSnapshot(
            file_system_snapshot_id="fss-9",
            state=sandbox_pb2.SNAPSHOT_STATE_READY,
            state_reason="",
            size_bytes=4096,
            source_sandbox_id="sb-1",
            trigger=sandbox_pb2.SNAPSHOT_TRIGGER_MANUAL,
            scope=resource_scope_pb2.RESOURCE_SCOPE_TENANT_ORG,
            create_user_id="u-1",
            request_id="k",
            object_bucket="bucket-x",
            create_time=ts,
            updated_at=ts,
            complete_time=ts,
        )
        snap = sandbox_module._snapshot_from_proto(proto)
        assert snap.file_system_snapshot_id == "fss-9"
        assert snap.scope == ResourceScope.TENANT_ORG
        assert snap.create_user_id == "u-1"
        assert snap.status == FileSystemSnapshotStatus.READY
        assert snap.size_bytes == 4096
        assert snap.source_sandbox_id == "sb-1"
        assert snap.trigger == FileSystemSnapshotTrigger.MANUAL
        assert snap.request_id == "k"
        assert snap.object_bucket == "bucket-x"
        assert snap.created_at is not None
        assert snap.updated_at is not None
        assert snap.completed_at is not None

    def test_bucket_config_from_proto(self) -> None:
        proto = settings_pb2.FileSystemSnapshotBucketConfig(
            bucket_name="my-bucket",
            region="us-east-1",
            mode=settings_pb2.FILE_SYSTEM_SNAPSHOT_BUCKET_MODE_BRING_YOUR_OWN,
            effective_bucket_name="my-bucket",
        )
        cfg = sandbox_module._bucket_config_from_proto(proto)
        assert cfg.bucket_name == "my-bucket"
        assert cfg.region == "us-east-1"
        assert cfg.mode == FileSystemSnapshotBucketMode.BRING_YOUR_OWN
        assert cfg.effective_bucket_name == "my-bucket"

    def test_mount_kwargs_fresh(self) -> None:
        volume, mount = sandbox_module._scratch_from_fss_options(
            FileSystemSnapshotOptions(mount_path="/data")
        )
        assert volume == {"name": "workspace", "scratch": {}}
        assert mount == {"volume": "workspace", "mount_path": "/data"}

    def test_mount_kwargs_restore(self) -> None:
        volume, mount = sandbox_module._scratch_from_fss_options(
            FileSystemSnapshotOptions(
                mount_path="/data", size="5Gi", file_system_snapshot_id="fss-1"
            )
        )
        assert volume == {
            "name": "workspace",
            "scratch": {
                "size": "5Gi",
                "restore_from_snapshot_id": "fss-1",
            },
        }
        assert mount == {"volume": "workspace", "mount_path": "/data"}


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


class TestSnapshotErrorMapping:
    @pytest.mark.parametrize(
        ("reason", "cls"),
        [
            (CWSANDBOX_FSS_NOT_FOUND, SnapshotNotFoundError),
            (CWSANDBOX_FSS_NOT_READY, SnapshotNotReadyError),
            (CWSANDBOX_FSS_NOT_SUPPORTED, SnapshotNotSupportedError),
            (CWSANDBOX_FSS_SIZE_EXCEEDED, SnapshotSizeExceededError),
            (CWSANDBOX_FSS_QUOTA_EXCEEDED, SnapshotQuotaExceededError),
            (CWSANDBOX_FSS_BUCKET_MISMATCH, SnapshotBucketMismatchError),
            (CWSANDBOX_FSS_BUCKET_PROVISIONING, SnapshotBucketProvisioningError),
            (CWSANDBOX_FSS_RESTORE_FAILED, SandboxSnapshotError),
        ],
    )
    def test_terminal_reasons(self, reason: str, cls: type[SandboxSnapshotError]) -> None:
        exc = sandbox_module._translate_snapshot_reason(
            reason,
            details="d",
            operation="op",
            file_system_snapshot_id="fss-9",
            metadata={},
            retry_delay=None,
        )
        assert isinstance(exc, cls)
        assert exc.reason == reason
        assert exc.file_system_snapshot_id == "fss-9"

    def test_wait_timeout_is_non_retryable_timeout(self) -> None:
        exc = sandbox_module._translate_snapshot_reason(
            CWSANDBOX_FSS_WAIT_TIMEOUT,
            details="d",
            operation="op",
            file_system_snapshot_id="fss-9",
            metadata={},
            retry_delay=None,
        )
        assert isinstance(exc, SnapshotWaitTimeoutError)
        assert isinstance(exc, SandboxTimeoutError)
        assert isinstance(exc, SandboxSnapshotError)
        assert exc.file_system_snapshot_id == "fss-9"
        assert not isinstance(exc, sandbox_module._RETRYABLE_POLL_EXCEPTIONS)

    @pytest.mark.parametrize(
        "reason", [CWSANDBOX_FSS_BACKEND_THROTTLED, CWSANDBOX_FSS_INFLIGHT_LIMIT]
    )
    def test_transient_reasons_are_retryable(self, reason: str) -> None:
        exc = sandbox_module._translate_snapshot_reason(
            reason,
            details="d",
            operation="op",
            file_system_snapshot_id=None,
            metadata={},
            retry_delay=None,
        )
        assert isinstance(exc, SnapshotBackendThrottledError)
        assert isinstance(exc, SandboxUnavailableError)
        assert isinstance(exc, sandbox_module._RETRYABLE_POLL_EXCEPTIONS)

    def test_unknown_reason_returns_none(self) -> None:
        assert (
            sandbox_module._translate_snapshot_reason(
                "CWSANDBOX_NOT_AN_FSS_REASON",
                details="d",
                operation="op",
                file_system_snapshot_id=None,
                metadata={},
                retry_delay=None,
            )
            is None
        )

    def test_end_to_end_get_snapshot_not_supported(self, mock_api_key: str) -> None:
        """An FSS reason on a real RPC maps through _translate_rpc_error."""
        mock_channel = MagicMock()
        mock_channel.close = AsyncMock()
        mock_stub = MagicMock()
        mock_stub.GetFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_FSS_NOT_SUPPORTED)
        )
        with (
            patch("cwsandbox._sandbox.parse_grpc_target", return_value=("t:443", True)),
            patch("cwsandbox._sandbox.create_channel", return_value=mock_channel),
            patch(
                "cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub",
                return_value=mock_stub,
            ),
        ):
            with pytest.raises(SnapshotNotSupportedError):
                Sandbox.get_snapshot("fss-1").result()


# ---------------------------------------------------------------------------
# Start / stop wiring
# ---------------------------------------------------------------------------


class TestStartWiring:
    def test_run_param_builds_file_system_mount(self) -> None:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            file_system_snapshot=FileSystemSnapshotOptions(
                mount_path="/workspace", size="10Gi", file_system_snapshot_id="fss-7"
            ),
        )
        mock_response = sandbox_pb2.Sandbox(
            sandbox_id="sb-1",
            status=sandbox_pb2.SandboxStatus(state=sandbox_pb2.STATE_PENDING),
        )
        with patch.object(sandbox, "_ensure_client", new_callable=AsyncMock):
            sandbox._channel = MagicMock()
            sandbox._stub = MagicMock()
            sandbox._stub.CreateSandbox = AsyncMock(return_value=mock_response)
            sandbox.start().result()
            request = sandbox._stub.CreateSandbox.call_args[0][0]
            volume = request.sandbox.spec.volumes[0]
            assert volume.name == "workspace"
            assert volume.scratch.size == "10Gi"
            assert volume.scratch.restore_from_snapshot_id == "fss-7"
            mount = request.sandbox.spec.containers[0].volume_mounts[0]
            assert mount.volume == "workspace"
            assert mount.mount_path == "/workspace"

    def test_dict_coercion(self) -> None:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            file_system_snapshot={"mount_path": "/data"},
        )
        assert isinstance(sandbox._start_kwargs["file_system_snapshot"], FileSystemSnapshotOptions)

    def test_defaults_fallback(self) -> None:
        defaults = SandboxDefaults(
            file_system_snapshot=FileSystemSnapshotOptions(mount_path="/workspace")
        )
        sandbox = Sandbox(command="sleep", args=["infinity"], defaults=defaults)
        assert sandbox._start_kwargs["file_system_snapshot"].mount_path == "/workspace"

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(TypeError):
            Sandbox(command="x", file_system_snapshot=123)  # type: ignore[arg-type]


class TestStopWiring:
    def test_scope_requires_snapshot_on_stop(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        with pytest.raises(ValueError, match="snapshot_on_stop"):
            sandbox.stop(snapshot_scope="user")

    @pytest.mark.parametrize(
        ("scope", "wire_scope"),
        [
            (None, resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED),
            (ResourceScope.UNSPECIFIED, resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED),
            (ResourceScope.USER, resource_scope_pb2.RESOURCE_SCOPE_USER),
            ("tenant_org", resource_scope_pb2.RESOURCE_SCOPE_TENANT_ORG),
        ],
    )
    def test_snapshot_on_stop_sends_scope_and_captures_id(
        self, scope: str | None, wire_scope: int
    ) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub  # stop() tears down _stub on completion; keep a ref.
        sandbox._scratch_volume_names = ("workspace",)
        mock_response = sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=_ready_snapshot_proto("fss-new")
        )

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(snapshot_on_stop=True, snapshot_scope=scope, request_id="k").result()

        request = stub.DeleteSandbox.call_args[0][0]
        assert request.snapshot_scope == wire_scope
        assert list(request.snapshot_volumes) == ["workspace"]
        assert request.request_id == "k"
        assert request.allow_missing is False
        assert sandbox.file_system_snapshot_id == "fss-new"
        stub.GetFileSystemSnapshot.assert_awaited_once()

    def test_snapshot_on_stop_sends_allow_missing_when_missing_ok(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        sandbox._scratch_volume_names = ("workspace",)
        mock_response = sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=_ready_snapshot_proto("fss-new")
        )

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(snapshot_on_stop=True, missing_ok=True).result()

        assert stub.DeleteSandbox.call_args[0][0].allow_missing is True

    def test_snapshot_on_stop_invalid_request_is_conflict(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        sandbox._scratch_volume_names = ("workspace",)
        sandbox._stub.DeleteSandbox = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_INVALID_REQUEST)
        )

        with pytest.raises(SnapshotOnStopConflictError, match="allow_missing"):
            sandbox.stop(snapshot_on_stop=True, missing_ok=True).result()
        assert sandbox.file_system_snapshot_id is None

    def test_plain_stop_sends_allow_missing(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        mock_response = sandbox_pb2.DeleteSandboxResponse()
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(missing_ok=True).result()

        assert stub.DeleteSandbox.call_args[0][0].allow_missing is True

    def test_fractional_grace_ceils_to_one_second(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        mock_response = sandbox_pb2.DeleteSandboxResponse()
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(graceful_shutdown_seconds=0.5).result()

        assert stub.DeleteSandbox.call_args[0][0].grace_period_seconds == 1

    def test_snapshot_on_stop_retries_transient_archive_get(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        sandbox._scratch_volume_names = ("workspace",)
        mock_response = sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            side_effect=[
                _bare_rpc_error(grpc.StatusCode.UNAVAILABLE),
                _ready_snapshot_proto("fss-new"),
            ]
        )

        with (
            patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            sandbox.stop(snapshot_on_stop=True).result()

        assert stub.GetFileSystemSnapshot.call_count == 2
        assert sandbox.file_system_snapshot_id == "fss-new"

    def test_snapshot_on_stop_rejects_unknown_scratch_volume(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub

        with pytest.raises(SandboxSnapshotError, match="no known scratch volumes"):
            sandbox.stop(snapshot_on_stop=True).result()

        stub.DeleteSandbox.assert_not_called()

    def test_plain_stop_does_not_request_snapshot(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub  # stop() tears down _stub on completion; keep a ref.
        mock_response = sandbox_pb2.DeleteSandboxResponse()
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop().result()

        request = stub.DeleteSandbox.call_args[0][0]
        assert list(request.snapshot_volumes) == []
        assert request.request_id == ""
        assert sandbox.file_system_snapshot_id is None

    def test_snapshot_on_stop_deadline_covers_archive_plus_grace(self) -> None:
        # The backend archives the requested volume, then applies the grace period.
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        sandbox._scratch_volume_names = ("workspace",)
        mock_response = sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=_ready_snapshot_proto("fss-new")
        )

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(snapshot_on_stop=True, graceful_shutdown_seconds=30).result()

        request = stub.DeleteSandbox.call_args[0][0]
        assert request.grace_period_seconds == 30
        timeout = stub.DeleteSandbox.call_args.kwargs["timeout"]
        assert timeout == (
            int(DEFAULT_FSS_STOP_TIMEOUT_SECONDS) + 30 + int(DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS)
        )

    def test_snapshot_on_stop_deadline_budgets_zero_grace_when_zero(self) -> None:
        # In v1, graceful_shutdown_seconds=0 means immediate termination.
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Starting(sandbox_id="sb-1")
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        sandbox._stub = MagicMock()
        stub = sandbox._stub
        sandbox._scratch_volume_names = ("workspace",)
        mock_response = sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])
        sandbox._stub.DeleteSandbox = AsyncMock(return_value=mock_response)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=_ready_snapshot_proto("fss-new")
        )

        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop(snapshot_on_stop=True, graceful_shutdown_seconds=0).result()

        assert stub.DeleteSandbox.call_args[0][0].grace_period_seconds == 0
        timeout = stub.DeleteSandbox.call_args.kwargs["timeout"]
        assert timeout == (
            int(DEFAULT_FSS_STOP_TIMEOUT_SECONDS)
            + int(DEFAULT_FSS_STOP_GRACE_FALLBACK_SECONDS)
            + int(DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS)
        )


class TestSnapshotOnStopConflict:
    """stop(snapshot_on_stop=True) must not silently coalesce into a stop that
    will not archive the mount. It raises SnapshotOnStopConflictError instead.
    """

    def test_raises_when_already_terminating(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        # TERMINATING (e.g. an external stop / TTL the poller observed): no
        # snapshot RPC will be sent for this drain.
        sandbox._state = _Stopping(sandbox_id="sb-1")
        with pytest.raises(SnapshotOnStopConflictError, match="already terminating"):
            sandbox.stop(snapshot_on_stop=True).result()

    def test_raises_when_already_stopped_without_snapshot(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Terminal(sandbox_id="sb-1", status=SandboxStatus.COMPLETED)
        with pytest.raises(SnapshotOnStopConflictError, match="already stopped"):
            sandbox.stop(snapshot_on_stop=True).result()

    def test_plain_cleanup_after_poll_timeout_preserves_snapshot_scope(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")
        sandbox._scratch_volume_names = ("workspace",)
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        stub = MagicMock()
        sandbox._stub = stub
        stub.DeleteSandbox = AsyncMock(
            return_value=sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-shared"])
        )
        stub.GetFileSystemSnapshot = AsyncMock(return_value=_ready_snapshot_proto("fss-shared"))
        terminal = sandbox_module._as_sandbox_view(
            sandbox_pb2.Sandbox(
                sandbox_id="sb-1",
                status=sandbox_pb2.SandboxStatus(state=sandbox_pb2.STATE_COMPLETED, exit_code=0),
            )
        )
        with patch.object(
            sandbox, "_poll_with_retry", side_effect=[SandboxTimeoutError("timeout"), terminal]
        ):
            with pytest.raises(SandboxTimeoutError):
                sandbox.stop(snapshot_on_stop=True).result()
            # Cleanup only observes termination after the snapshot was accepted.
            sandbox.stop().result()

        with pytest.raises(SnapshotOnStopConflictError, match="different snapshot scope"):
            sandbox.stop(snapshot_on_stop=True, snapshot_scope="user").result()
        sandbox.stop(snapshot_on_stop=True, snapshot_scope="tenant_org").result()
        assert sandbox.file_system_snapshot_id == "fss-shared"
        stub.DeleteSandbox.assert_awaited_once()
        stub.GetFileSystemSnapshot.assert_awaited_once()

    async def test_failed_archive_retry_cannot_join_plain_cleanup(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")
        sandbox._scratch_volume_names = ("workspace",)
        sandbox._channel = MagicMock()
        sandbox._channel.close = AsyncMock()
        stub = MagicMock()
        sandbox._stub = stub
        stub.DeleteSandbox = AsyncMock(
            return_value=sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-failed"])
        )
        stub.GetFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-failed", state=sandbox_pb2.SNAPSHOT_STATE_FAILED
            )
        )
        with pytest.raises(SandboxSnapshotError) as initial:
            await sandbox._stop_async(snapshot_on_stop=True, snapshot_scope=ResourceScope.USER)

        started = asyncio.Event()
        release = asyncio.Event()

        async def observe() -> None:
            started.set()
            await release.wait()
            sandbox._state = _Terminal(sandbox_id="sb-1", status=SandboxStatus.COMPLETED)

        with patch.object(sandbox, "_await_terminal_after_stop", side_effect=observe):
            cleanup = asyncio.create_task(sandbox._stop_async())
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                with pytest.raises(SnapshotOnStopConflictError, match="plain stop"):
                    await asyncio.wait_for(
                        sandbox._stop_async(
                            snapshot_on_stop=True, snapshot_scope=ResourceScope.USER
                        ),
                        timeout=2,
                    )
            finally:
                release.set()
                await cleanup
        with pytest.raises(SnapshotOnStopConflictError, match="different snapshot scope"):
            await sandbox._stop_async(snapshot_on_stop=True)
        with pytest.raises(SandboxSnapshotError) as retry:
            await sandbox._stop_async(snapshot_on_stop=True, snapshot_scope=ResourceScope.USER)
        assert str(retry.value) == str(initial.value)
        assert retry.value.file_system_snapshot_id == "fss-failed"
        assert sandbox.file_system_snapshot_id == "fss-failed"
        stub.DeleteSandbox.assert_awaited_once()
        stub.GetFileSystemSnapshot.assert_awaited_once()

    @pytest.fixture
    def snapshot_stop(self, monkeypatch: pytest.MonkeyPatch) -> tuple[Sandbox, MagicMock]:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")
        sandbox._scratch_volume_names = ("workspace",)
        stub = MagicMock()
        stub.DeleteSandbox = AsyncMock(
            return_value=sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-prior"])
        )
        stub.GetSandbox = AsyncMock(
            return_value=sandbox_pb2.Sandbox(
                sandbox_id="sb-1",
                status=sandbox_pb2.SandboxStatus(state=sandbox_pb2.STATE_COMPLETED, exit_code=0),
            )
        )
        stub.GetFileSystemSnapshot = AsyncMock(return_value=_ready_snapshot_proto("fss-prior"))
        monkeypatch.setattr(
            sandbox_module, "create_channel", lambda *_: MagicMock(close=AsyncMock())
        )
        monkeypatch.setattr(
            "cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub", lambda _: stub
        )
        return sandbox, stub

    def test_wait_after_no_wait_checks_archive_once(
        self, snapshot_stop: tuple[Sandbox, MagicMock]
    ) -> None:
        sandbox, stub = snapshot_stop
        sandbox.stop(snapshot_on_stop=True, wait_for_ready=False).result()
        sandbox.stop(
            snapshot_on_stop=True, snapshot_scope="unspecified", wait_for_ready=False
        ).result()
        stub.GetFileSystemSnapshot.assert_not_awaited()
        with pytest.raises(SnapshotOnStopConflictError, match="different snapshot scope"):
            sandbox.stop(snapshot_on_stop=True, snapshot_scope="user").result()
        stub.GetFileSystemSnapshot.assert_not_awaited()
        sandbox.stop(snapshot_on_stop=True, snapshot_scope="tenant_org").result()
        sandbox.stop(snapshot_on_stop=True).result()
        assert sandbox.file_system_snapshot_id == "fss-prior"
        stub.DeleteSandbox.assert_awaited_once()
        stub.GetFileSystemSnapshot.assert_awaited_once()

    def test_wait_after_archive_timeout_resumes_at_unconfirmed_id(
        self, snapshot_stop: tuple[Sandbox, MagicMock]
    ) -> None:
        sandbox, stub = snapshot_stop
        sandbox._scratch_volume_names = ("workspace", "data")
        stub.DeleteSandbox.return_value.file_system_snapshot_ids.append("fss-data")
        stub.GetFileSystemSnapshot.side_effect = [
            _ready_snapshot_proto("fss-prior"),
            SnapshotWaitTimeoutError("timeout", file_system_snapshot_id="fss-data"),
            sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-data",
                state=sandbox_pb2.SNAPSHOT_STATE_FAILED,
                state_reason="archive failed",
            ),
        ]
        with pytest.raises(SnapshotWaitTimeoutError):
            sandbox.stop(snapshot_on_stop=True, snapshot_scope="user").result()
        sandbox.stop().result()
        assert sandbox.status == SandboxStatus.COMPLETED
        for _ in range(2):
            with pytest.raises(SandboxSnapshotError, match="archive failed") as exc:
                sandbox.stop(snapshot_on_stop=True, snapshot_scope="user").result()
            assert exc.value.file_system_snapshot_id == "fss-data"
        assert sandbox.file_system_snapshot_id == "fss-prior"
        stub.DeleteSandbox.assert_awaited_once()
        assert [
            call.args[0].file_system_snapshot_id
            for call in stub.GetFileSystemSnapshot.await_args_list
        ] == ["fss-prior", "fss-data", "fss-data"]

    async def test_new_stop_does_not_join_finished_failure(
        self, snapshot_stop: tuple[Sandbox, MagicMock]
    ) -> None:
        sandbox, stub = snapshot_stop
        retry: asyncio.Task[None] | None = None

        async def delete(
            request: sandbox_pb2.DeleteSandboxRequest, **_: object
        ) -> sandbox_pb2.DeleteSandboxResponse:
            nonlocal retry
            if not request.snapshot_volumes:
                # Schedule the new caller ahead of the first task's completion callback.
                retry = asyncio.create_task(
                    sandbox._stop_async(snapshot_on_stop=True, snapshot_scope=ResourceScope.USER)
                )
                raise _bare_rpc_error(grpc.StatusCode.INVALID_ARGUMENT)
            return sandbox_pb2.DeleteSandboxResponse(file_system_snapshot_ids=["fss-new"])

        stub.DeleteSandbox.side_effect = delete
        stub.GetFileSystemSnapshot.return_value = _ready_snapshot_proto("fss-new")
        with pytest.raises(SandboxError):
            await sandbox._stop_async()
        assert retry is not None
        await retry
        assert sandbox.file_system_snapshot_id == "fss-new"
        assert stub.DeleteSandbox.await_count == 2
        assert (
            stub.DeleteSandbox.await_args.args[0].snapshot_scope
            == resource_scope_pb2.RESOURCE_SCOPE_USER
        )

    def test_does_not_raise_when_cancelled_before_start(self) -> None:
        # Never started: no mount to archive, so this is the normal no-op path,
        # not a conflict.
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._state = _NotStarted(cancelled=True)
        sandbox._reject_unsatisfiable_snapshot_on_stop()  # does not raise

    def test_helper_raises_on_in_flight_plain_stop(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")
        # Simulate a plain stop already in flight (no snapshot).
        sandbox._stop_task = MagicMock()
        sandbox._stop_task.done.return_value = False
        sandbox._stop_snapshot_scope = None
        with pytest.raises(SnapshotOnStopConflictError, match="plain stop is already in progress"):
            sandbox._reject_unsatisfiable_snapshot_on_stop()

    def test_helper_allows_join_of_in_flight_snapshot_stop(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")
        # The in-flight stop is itself a snapshot-on-stop: joining is safe.
        sandbox._stop_task = MagicMock()
        sandbox._stop_task.done.return_value = False
        sandbox._stop_snapshot_scope = ResourceScope.TENANT_ORG
        with pytest.raises(SnapshotOnStopConflictError, match="different snapshot scope"):
            sandbox._reject_unsatisfiable_snapshot_on_stop(ResourceScope.USER)
        sandbox._reject_unsatisfiable_snapshot_on_stop()  # does not raise

    async def test_in_flight_plain_stop_is_left_untouched_on_conflict(self) -> None:
        # End-to-end through _stop_async: the conflict is raised before the
        # join, so the in-flight plain stop is neither cancelled nor awaited.
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Running(sandbox_id="sb-1")

        async def _never() -> None:
            await asyncio.sleep(3600)

        sandbox._stop_task = asyncio.create_task(_never())
        sandbox._stop_snapshot_scope = None
        try:
            with pytest.raises(SnapshotOnStopConflictError):
                await sandbox._stop_async(snapshot_on_stop=True)
            assert not sandbox._stop_task.done()  # the plain stop kept running
        finally:
            sandbox._stop_task.cancel()

    def test_plain_stop_still_coalesces_when_terminating(self) -> None:
        # Regression: a plain stop joining a TERMINATING sandbox must NOT raise
        # (it observes the drain to terminal). Only snapshot requests conflict.
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._state = _Stopping(sandbox_id="sb-1")
        with patch.object(sandbox, "_await_terminal_after_stop", new_callable=AsyncMock):
            sandbox.stop().result()  # no SnapshotOnStopConflictError


# ---------------------------------------------------------------------------
# snapshot() and management methods
# ---------------------------------------------------------------------------


def _ready_snapshot_proto(file_system_snapshot_id: str = "fss-1") -> sandbox_pb2.FileSystemSnapshot:
    return sandbox_pb2.FileSystemSnapshot(
        file_system_snapshot_id=file_system_snapshot_id,
        state=sandbox_pb2.SNAPSHOT_STATE_READY,
        source_sandbox_id="sb-1",
        trigger=sandbox_pb2.SNAPSHOT_TRIGGER_MANUAL,
    )


class TestSnapshotMethod:
    @pytest.mark.parametrize("scope", [None, ResourceScope.UNSPECIFIED, "unspecified"])
    def test_snapshot_returns_id(self, scope: str | None) -> None:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            volumes=[ScratchVolumeOptions(name="data", mount_path="/data", size="10Gi")],
        )
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        create_resp = _ready_snapshot_proto("fss-1")
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(return_value=create_resp)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock()
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(
                sandbox, "_wait_until_running_async", new_callable=AsyncMock
            ) as wait_running,
        ):
            snapshot_id = sandbox.snapshot(
                request_id="k", scope=scope, wait_for_ready=False
            ).result()
        # snapshot() waits for RUNNING before archiving the mount.
        wait_running.assert_awaited()
        # snapshot() returns just the ID; it does NOT fetch the full record.
        assert snapshot_id == "fss-1"
        sandbox._stub.GetFileSystemSnapshot.assert_not_called()
        create_req = sandbox._stub.CreateFileSystemSnapshot.call_args[0][0]
        assert create_req.sandbox_id == "sb-1"
        assert create_req.request_id == "k"
        assert create_req.scope == resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED
        assert create_req.scratch_volume_name == "data"

    def test_snapshot_raises_when_multiple_scratch_volumes(self) -> None:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            volumes=[
                ScratchVolumeOptions(name="data", mount_path="/data", size="10Gi"),
                ScratchVolumeOptions(name="cache", mount_path="/cache", size="1Gi"),
            ],
        )
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock()
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SandboxSnapshotError, match="multiple scratch volumes"):
                sandbox.snapshot(wait_for_ready=False).result()
        sandbox._stub.CreateFileSystemSnapshot.assert_not_called()

    def test_snapshot_failure_raises(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        create_resp = sandbox_pb2.FileSystemSnapshot(
            file_system_snapshot_id="fss-1",
            state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
        )
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(return_value=create_resp)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-1",
                state=sandbox_pb2.SNAPSHOT_STATE_FAILED,
                state_reason="nope",
            )
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SandboxSnapshotError, match="nope"):
                sandbox.snapshot(wait_for_ready=True).result()


class TestCreateSnapshotMethod:
    def _sandbox(self) -> Sandbox:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            volumes=[ScratchVolumeOptions(name="data", mount_path="/data", size="10Gi")],
        )
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        return sandbox

    def test_invalid_scope_fails_before_start(self) -> None:
        sandbox = self._sandbox()
        with patch.object(sandbox, "_ensure_started_async", new_callable=AsyncMock) as start:
            with pytest.raises(ValueError, match="ResourceScope"):
                sandbox.create_snapshot(scope="users").result()
        start.assert_not_awaited()

    def test_no_wait_returns_create_response_record(self) -> None:
        sandbox = self._sandbox()
        create_resp = sandbox_pb2.FileSystemSnapshot(
            file_system_snapshot_id="fss-1",
            state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
            source_sandbox_id="sb-1",
            source_volume_name="data",
            trigger=sandbox_pb2.SNAPSHOT_TRIGGER_MANUAL,
            scope=resource_scope_pb2.RESOURCE_SCOPE_USER,
            create_user_id="u-1",
            request_id="k",
        )
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(return_value=create_resp)
        sandbox._stub.GetFileSystemSnapshot = AsyncMock()
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(
                sandbox, "_wait_until_running_async", new_callable=AsyncMock
            ) as wait_running,
        ):
            snap = sandbox.create_snapshot(
                scope=ResourceScope.USER, request_id="k", wait_for_ready=False
            ).result()
        assert snap.scope == ResourceScope.USER
        assert snap.create_user_id == "u-1"
        req = sandbox._stub.CreateFileSystemSnapshot.call_args[0][0]
        assert req.scope == resource_scope_pb2.RESOURCE_SCOPE_USER
        wait_running.assert_awaited()
        assert snap.file_system_snapshot_id == "fss-1"
        assert snap.status == FileSystemSnapshotStatus.CREATING
        assert snap.source_sandbox_id == "sb-1"
        assert snap.source_volume_name == "data"
        assert snap.trigger == FileSystemSnapshotTrigger.MANUAL
        assert snap.request_id == "k"
        # The create response already carries the record; no extra get call.
        sandbox._stub.GetFileSystemSnapshot.assert_not_called()
        create_req = sandbox._stub.CreateFileSystemSnapshot.call_args[0][0]
        assert create_req.sandbox_id == "sb-1"
        assert create_req.request_id == "k"
        assert create_req.scratch_volume_name == "data"

    def test_wait_returns_ready_record_from_poll(self) -> None:
        sandbox = self._sandbox()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-1",
                state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
            )
        )
        ready = _ready_snapshot_proto("fss-1")
        ready.size_bytes = 4096
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            side_effect=[
                sandbox_pb2.FileSystemSnapshot(
                    file_system_snapshot_id="fss-1",
                    state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
                ),
                ready,
            ]
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            snap = sandbox.create_snapshot().result()
        assert snap.file_system_snapshot_id == "fss-1"
        assert snap.status == FileSystemSnapshotStatus.READY
        assert snap.size_bytes == 4096
        assert snap.source_sandbox_id == "sb-1"
        assert sandbox._stub.GetFileSystemSnapshot.call_count == 2
        get_req = sandbox._stub.GetFileSystemSnapshot.call_args[0][0]
        assert get_req.file_system_snapshot_id == "fss-1"

    def test_snapshot_returns_id_after_wait(self) -> None:
        sandbox = self._sandbox()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-1",
                state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
            )
        )
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(return_value=_ready_snapshot_proto("fss-1"))
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            assert sandbox.snapshot().result() == "fss-1"

    def test_failed_raises_snapshot_error(self) -> None:
        sandbox = self._sandbox()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-1",
                state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
            )
        )
        sandbox._stub.GetFileSystemSnapshot = AsyncMock(
            return_value=sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="fss-1",
                state=sandbox_pb2.SNAPSHOT_STATE_FAILED,
                state_reason="nope",
            )
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SandboxSnapshotError, match="nope") as exc_info:
                sandbox.create_snapshot().result()
        assert exc_info.value.file_system_snapshot_id == "fss-1"

    def test_not_supported_raises_typed_error(self) -> None:
        sandbox = self._sandbox()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_FSS_NOT_SUPPORTED)
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SnapshotNotSupportedError):
                sandbox.create_snapshot(wait_for_ready=False).result()
        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 1

    def test_raises_when_multiple_scratch_volumes(self) -> None:
        sandbox = Sandbox(
            command="sleep",
            args=["infinity"],
            volumes=[
                ScratchVolumeOptions(name="data", mount_path="/data", size="10Gi"),
                ScratchVolumeOptions(name="cache", mount_path="/cache", size="1Gi"),
            ],
        )
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock()
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SandboxSnapshotError, match="multiple scratch volumes"):
                sandbox.create_snapshot(wait_for_ready=False).result()
        sandbox._stub.CreateFileSystemSnapshot.assert_not_called()

    @pytest.mark.parametrize("budget", [-1, float("inf"), float("nan")])
    def test_invalid_budget_rejected_before_rpc(self, budget: float) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        with patch.object(sandbox, "_snapshot_async", new_callable=AsyncMock) as snapshot:
            with pytest.raises(ValueError, match="retry_budget_seconds"):
                sandbox.create_snapshot(retry_budget_seconds=budget)
            snapshot.assert_not_called()


class TestManagementClassmethods:
    def _patch_channel(self, mock_stub: MagicMock):  # type: ignore[no-untyped-def]
        mock_channel = MagicMock()
        mock_channel.close = AsyncMock()
        return (
            patch("cwsandbox._sandbox.parse_grpc_target", return_value=("t:443", True)),
            patch("cwsandbox._sandbox.create_channel", return_value=mock_channel),
            patch(
                "cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub",
                return_value=mock_stub,
            ),
            patch("cwsandbox._sandbox.resolve_auth_metadata", return_value=()),
        )

    def test_get_snapshot(self) -> None:
        mock_stub = MagicMock()
        mock_stub.GetFileSystemSnapshot = AsyncMock(return_value=_ready_snapshot_proto("fss-2"))
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            snap = Sandbox.get_snapshot("fss-2").result()
        assert snap.file_system_snapshot_id == "fss-2"
        req = mock_stub.GetFileSystemSnapshot.call_args[0][0]
        assert req.file_system_snapshot_id == "fss-2"

    def test_list_snapshots_with_client_side_filters(self) -> None:
        protos = [
            sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="a",
                state=sandbox_pb2.SNAPSHOT_STATE_READY,
                source_sandbox_id="sb-1",
            ),
            sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="b",
                state=sandbox_pb2.SNAPSHOT_STATE_CREATING,
                source_sandbox_id="sb-1",
            ),
            sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id="c",
                state=sandbox_pb2.SNAPSHOT_STATE_READY,
                source_sandbox_id="sb-2",
            ),
        ]
        mock_stub = MagicMock()
        mock_stub.ListFileSystemSnapshots = AsyncMock(
            return_value=sandbox_pb2.ListFileSystemSnapshotsResponse(
                file_system_snapshots=protos, next_page_token=""
            )
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            # No filter -> all three.
            all_snaps = Sandbox.list_snapshots().result()
            assert {s.file_system_snapshot_id for s in all_snaps} == {"a", "b", "c"}
            # Filter by source sandbox.
            sb1 = Sandbox.list_snapshots(source_sandbox_id="sb-1").result()
            assert {s.file_system_snapshot_id for s in sb1} == {"a", "b"}
            # Filter by status (string and enum both accepted).
            ready = Sandbox.list_snapshots(status=FileSystemSnapshotStatus.READY).result()
            assert {s.file_system_snapshot_id for s in ready} == {"a", "c"}
            # Combined filter.
            both = Sandbox.list_snapshots(source_sandbox_id="sb-1", status="ready").result()
            assert {s.file_system_snapshot_id for s in both} == {"a"}

    def test_list_snapshots_retry_restarts_pagination(self) -> None:
        """A mid-pagination transient retry restarts from page 1, no dropped pages.

        ``paginate_async`` mutates ``page_token`` in place, so the retried
        attempt must build a fresh request (page 1) rather than resuming at the
        last token; otherwise the already-collected first page is silently lost.
        """
        page1 = sandbox_pb2.ListFileSystemSnapshotsResponse(
            file_system_snapshots=[
                sandbox_pb2.FileSystemSnapshot(
                    file_system_snapshot_id="a",
                    state=sandbox_pb2.SNAPSHOT_STATE_READY,
                )
            ],
            next_page_token="tok1",
        )
        page2 = sandbox_pb2.ListFileSystemSnapshotsResponse(
            file_system_snapshots=[
                sandbox_pb2.FileSystemSnapshot(
                    file_system_snapshot_id="b",
                    state=sandbox_pb2.SNAPSHOT_STATE_READY,
                )
            ],
            next_page_token="",
        )
        failed_once = {"v": False}

        async def fake_list(request, *, metadata, timeout):  # type: ignore[no-untyped-def]
            if request.page_token == "":
                return page1
            # Reached page 2 (token "tok1"): fail transiently the first time.
            if not failed_once["v"]:
                failed_once["v"] = True
                raise _bare_rpc_error(grpc.StatusCode.UNAVAILABLE)
            return page2

        mock_stub = MagicMock()
        mock_stub.ListFileSystemSnapshots = fake_list
        patches = self._patch_channel(mock_stub)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            listed = Sandbox.list_snapshots().result()
        # Both pages present: the retry restarted pagination from page 1 rather
        # than resuming at "tok1" and dropping page 1.
        assert {s.file_system_snapshot_id for s in listed} == {"a", "b"}

    def test_invalid_list_scope_fails_before_auth(self) -> None:
        with patch.object(sandbox_module, "resolve_auth_metadata") as auth:
            with pytest.raises(ValueError, match="ResourceScope"):
                Sandbox.list_snapshots(scope="users").result()
        auth.assert_not_called()

    def test_list_snapshots_checks_scope_and_source_across_pages(self) -> None:
        """A server can ignore filters or omit scope on older records."""
        user = resource_scope_pb2.RESOURCE_SCOPE_USER
        org = resource_scope_pb2.RESOURCE_SCOPE_TENANT_ORG

        def record(
            snapshot_id: str, source: str, scope: resource_scope_pb2.ResourceScope
        ) -> sandbox_pb2.FileSystemSnapshot:
            return sandbox_pb2.FileSystemSnapshot(
                file_system_snapshot_id=snapshot_id, source_sandbox_id=source, scope=scope
            )

        pages = {
            "": sandbox_pb2.ListFileSystemSnapshotsResponse(
                file_system_snapshots=[record("a", "sb-1", user), record("shared", "sb-1", org)],
                next_page_token="tok1",
            ),
            "tok1": sandbox_pb2.ListFileSystemSnapshotsResponse(
                file_system_snapshots=[
                    record("legacy", "sb-1", resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED),
                    record("b", "sb-1", user),
                    record("other", "sb-2", user),
                ],
                next_page_token="",
            ),
        }
        # paginate_async mutates the request in place, so record the fields
        # as each call sees them.
        calls: list[tuple[str, str, int]] = []

        async def fake_list(request, *, metadata, timeout):  # type: ignore[no-untyped-def]
            calls.append((request.page_token, request.source_sandbox_id, request.scope))
            return pages[request.page_token]

        mock_stub = MagicMock()
        mock_stub.ListFileSystemSnapshots = fake_list
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            listed = Sandbox.list_snapshots(source_sandbox_id="sb-1", scope="user").result()
            assert [s.file_system_snapshot_id for s in listed] == ["a", "b"]
            assert calls == [("", "sb-1", user), ("tok1", "sb-1", user)]

            calls.clear()
            shared = Sandbox.list_snapshots(scope=ResourceScope.TENANT_ORG).result()
            assert [s.file_system_snapshot_id for s in shared] == ["shared"]
            assert calls == [("", "", org), ("tok1", "", org)]

            for scope in (None, ResourceScope.UNSPECIFIED):
                calls.clear()
                visible = Sandbox.list_snapshots(scope=scope).result()
                assert [s.file_system_snapshot_id for s in visible] == [
                    "a",
                    "shared",
                    "legacy",
                    "b",
                    "other",
                ]
                assert calls == [("", "", 0), ("tok1", "", 0)]

    def test_delete_snapshot_success(self) -> None:
        mock_stub = MagicMock()
        resp = MagicMock()
        mock_stub.DeleteFileSystemSnapshot = AsyncMock(return_value=resp)
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            assert Sandbox.delete_snapshot("fss-3").result() is None
        req = mock_stub.DeleteFileSystemSnapshot.call_args[0][0]
        assert req.file_system_snapshot_id == "fss-3"

    def test_delete_snapshot_missing_ok_suppresses_not_found(self) -> None:
        mock_stub = MagicMock()
        mock_stub.DeleteFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_FSS_NOT_FOUND, code=grpc.StatusCode.NOT_FOUND)
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            assert Sandbox.delete_snapshot("fss-3", missing_ok=True).result() is None

    def test_delete_snapshot_not_found_raises(self) -> None:
        mock_stub = MagicMock()
        mock_stub.DeleteFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_FSS_NOT_FOUND, code=grpc.StatusCode.NOT_FOUND)
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            with pytest.raises(SnapshotNotFoundError):
                Sandbox.delete_snapshot("fss-3").result()

    def test_get_snapshot_bare_not_found_maps_to_snapshot_not_found(self) -> None:
        """A bare gRPC NOT_FOUND (no FSS reason) still raises SnapshotNotFoundError."""
        mock_stub = MagicMock()
        mock_stub.GetFileSystemSnapshot = AsyncMock(
            side_effect=_bare_rpc_error(grpc.StatusCode.NOT_FOUND)
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            with pytest.raises(SnapshotNotFoundError):
                Sandbox.get_snapshot("fss-x").result()

    def test_delete_snapshot_not_found_on_retry_is_success(self) -> None:
        """A committed delete whose response was lost: retry hits NOT_FOUND -> success.

        With missing_ok=False, a transient failure followed by NOT_FOUND on the
        retry is treated as success, because the delete's postcondition (the
        snapshot is gone) is satisfied.
        """
        mock_stub = MagicMock()
        mock_stub.DeleteFileSystemSnapshot = AsyncMock(
            side_effect=[
                _bare_rpc_error(grpc.StatusCode.UNAVAILABLE),
                _fss_rpc_error(CWSANDBOX_FSS_NOT_FOUND, code=grpc.StatusCode.NOT_FOUND),
            ]
        )
        patches = self._patch_channel(mock_stub)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            assert Sandbox.delete_snapshot("fss-3").result() is None
        assert mock_stub.DeleteFileSystemSnapshot.call_count == 2


class TestBucketConfig:
    def _patch_channel(self, mock_stub: MagicMock):  # type: ignore[no-untyped-def]
        mock_channel = MagicMock()
        mock_channel.close = AsyncMock()
        return (
            patch("cwsandbox._sandbox.parse_grpc_target", return_value=("t:443", True)),
            patch("cwsandbox._sandbox.create_channel", return_value=mock_channel),
            patch(
                "cwsandbox._sandbox.settings_pb2_grpc.SettingsServiceStub",
                return_value=mock_stub,
            ),
            patch("cwsandbox._sandbox.resolve_auth_metadata", return_value=()),
        )

    def test_get_bucket_config(self) -> None:
        mock_stub = MagicMock()
        mock_stub.GetFileSystemSnapshotBucketConfig = AsyncMock(
            return_value=settings_pb2.FileSystemSnapshotBucketConfig(
                mode=settings_pb2.FILE_SYSTEM_SNAPSHOT_BUCKET_MODE_CW_MANAGED,
                effective_bucket_name="cw-bucket",
            )
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            cfg = Sandbox.get_snapshot_bucket_config().result()
        assert isinstance(cfg, FileSystemSnapshotBucketConfig)
        assert cfg.mode == FileSystemSnapshotBucketMode.CW_MANAGED
        assert cfg.effective_bucket_name == "cw-bucket"

    def test_set_bucket_config(self) -> None:
        mock_stub = MagicMock()
        mock_stub.UpdateFileSystemSnapshotBucketConfig = AsyncMock(
            return_value=settings_pb2.FileSystemSnapshotBucketConfig(
                bucket_name="byo",
                region="us-east-1",
                mode=settings_pb2.FILE_SYSTEM_SNAPSHOT_BUCKET_MODE_BRING_YOUR_OWN,
                effective_bucket_name="byo",
            )
        )
        patches = self._patch_channel(mock_stub)
        with patches[0], patches[1], patches[2], patches[3]:
            cfg = Sandbox.set_snapshot_bucket_config(bucket_name="byo", region="us-east-1").result()
        assert cfg.mode == FileSystemSnapshotBucketMode.BRING_YOUR_OWN
        req = mock_stub.UpdateFileSystemSnapshotBucketConfig.call_args[0][0]
        cfg = req.file_system_snapshot_bucket_config
        assert cfg.bucket_name == "byo"
        assert cfg.region == "us-east-1"


# ---------------------------------------------------------------------------
# Client-side transient retry on FSS RPCs
# ---------------------------------------------------------------------------


class TestTransientRetry:
    """The FSS RPCs retry transient backend errors with a bounded budget."""

    @pytest.mark.parametrize("provisioning", [False, True])
    def test_snapshot_retries_transient_then_succeeds(self, provisioning: bool) -> None:
        """A transient UNAVAILABLE on create is retried; the same auto-key reused."""
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        ok = _ready_snapshot_proto("fss-1")
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=[
                _fss_rpc_error(CWSANDBOX_FSS_BUCKET_PROVISIONING, code=grpc.StatusCode.UNAVAILABLE)
                if provisioning
                else _bare_rpc_error(grpc.StatusCode.UNAVAILABLE),
                ok,
            ]
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            snapshot_id = sandbox.snapshot(scope="user", wait_for_ready=False).result()

        assert snapshot_id == "fss-1"
        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 2
        # The caller passed no idempotency_key, so one was generated and the
        # retried attempt reuses it (so a committed-but-lost create dedups).
        calls = sandbox._stub.CreateFileSystemSnapshot.call_args_list
        assert all(c.args[0].scope == resource_scope_pb2.RESOURCE_SCOPE_USER for c in calls)
        first_key = calls[0][0][0].request_id
        second_key = calls[1][0][0].request_id
        assert first_key
        assert first_key == second_key

    def test_snapshot_does_not_retry_failed_precondition(self) -> None:
        """A FAILED_PRECONDITION is fatal: one attempt, no retry."""
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_bare_rpc_error(
                grpc.StatusCode.FAILED_PRECONDITION, "requires a running sandbox"
            )
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            with pytest.raises(SandboxError, match="requires a running sandbox"):
                sandbox.snapshot(wait_for_ready=False).result()

        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 1
        sleep.assert_not_called()

    def test_snapshot_does_not_retry_not_supported(self) -> None:
        """An org-not-enabled (NOT_SUPPORTED) reason is fatal: no retry."""
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(CWSANDBOX_FSS_NOT_SUPPORTED)
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            with pytest.raises(SnapshotNotSupportedError):
                sandbox.snapshot(wait_for_ready=False).result()
        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 1

    def test_snapshot_budget_zero_disables_retry(self) -> None:
        """With the budget at 0, the first transient error re-raises immediately."""
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_bare_rpc_error(grpc.StatusCode.UNAVAILABLE)
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
        ):
            with pytest.raises(SandboxUnavailableError):
                sandbox.snapshot(wait_for_ready=False, retry_budget_seconds=0).result()
        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 1

    def test_snapshot_does_not_retry_deadline_exceeded(self) -> None:
        """A client DEADLINE_EXCEEDED on a wait-for-ready create is the ceiling
        being hit, not a transient blip: one attempt, no retry, so a wedged
        backend cannot trigger a second full-length attempt (~2x overrun)."""
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_bare_rpc_error(grpc.StatusCode.DEADLINE_EXCEEDED)
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            with pytest.raises(SandboxRequestTimeoutError):
                sandbox.snapshot(wait_for_ready=False).result()
        assert sandbox._stub.CreateFileSystemSnapshot.call_count == 1
        sleep.assert_not_called()

    def test_get_snapshot_retries_transient_then_succeeds(self) -> None:
        """The management classmethods retry transient errors too."""
        mock_channel = MagicMock()
        mock_channel.close = AsyncMock()
        mock_stub = MagicMock()
        mock_stub.GetFileSystemSnapshot = AsyncMock(
            side_effect=[
                _bare_rpc_error(grpc.StatusCode.UNAVAILABLE),
                _ready_snapshot_proto("fss-2"),
            ]
        )
        with (
            patch("cwsandbox._sandbox.parse_grpc_target", return_value=("t:443", True)),
            patch("cwsandbox._sandbox.create_channel", return_value=mock_channel),
            patch(
                "cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub",
                return_value=mock_stub,
            ),
            patch("cwsandbox._sandbox.resolve_auth_metadata", return_value=()),
            patch("cwsandbox._sandbox.asyncio.sleep", new_callable=AsyncMock),
        ):
            snap = Sandbox.get_snapshot("fss-2").result()
        assert snap.file_system_snapshot_id == "fss-2"
        assert mock_stub.GetFileSystemSnapshot.call_count == 2


class TestSnapshotRetryBudget:
    @pytest.mark.parametrize("budget", [-1, float("inf"), float("-inf"), float("nan")])
    def test_invalid_budget_rejected_before_rpc(self, budget: float) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        with patch.object(sandbox, "_snapshot_async", new_callable=AsyncMock) as snapshot:
            with pytest.raises(ValueError, match="retry_budget_seconds"):
                sandbox.snapshot(retry_budget_seconds=budget)
            snapshot.assert_not_called()

    def test_custom_budget_reaches_retry_loop(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch(
                "cwsandbox._sandbox._retry_transient_rpc",
                new_callable=AsyncMock,
                return_value=sandbox_module._snapshot_from_proto(_ready_snapshot_proto("fss-1")),
            ) as retry,
        ):
            assert sandbox.snapshot(retry_budget_seconds=300).result() == "fss-1"
        assert retry.call_args.kwargs["budget_seconds"] == 300

    def test_provisioning_error_preserves_retry_contract_and_source(self) -> None:
        sandbox = Sandbox(command="sleep", args=["infinity"])
        sandbox._sandbox_id = "sb-1"
        sandbox._stub = MagicMock()
        sandbox._stub.CreateFileSystemSnapshot = AsyncMock(
            side_effect=_fss_rpc_error(
                CWSANDBOX_FSS_BUCKET_PROVISIONING, code=grpc.StatusCode.UNAVAILABLE
            )
        )
        with (
            patch.object(sandbox, "_ensure_client", new_callable=AsyncMock),
            patch.object(sandbox, "_wait_until_running_async", new_callable=AsyncMock),
            patch.object(sandbox, "stop") as stop,
        ):
            with pytest.raises(SandboxSnapshotError) as caught:
                sandbox.snapshot(
                    request_id="same-build", wait_for_ready=False, retry_budget_seconds=0
                ).result()
            assert isinstance(caught.value, SnapshotBucketProvisioningError)
            assert isinstance(caught.value, SandboxUnavailableError)
            assert caught.value.reason == CWSANDBOX_FSS_BUCKET_PROVISIONING
            stop.assert_not_called()
            sandbox._stub.CreateFileSystemSnapshot.side_effect = None
            sandbox._stub.CreateFileSystemSnapshot.return_value = _ready_snapshot_proto("fss-1")
            assert (
                sandbox.snapshot(
                    request_id="same-build", wait_for_ready=False, retry_budget_seconds=0
                ).result()
                == "fss-1"
            )
        assert all(
            call.args[0].request_id == "same-build"
            for call in sandbox._stub.CreateFileSystemSnapshot.call_args_list
        )
