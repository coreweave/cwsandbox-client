# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

from __future__ import annotations

import asyncio
import builtins
import codecs
import contextlib
import hashlib
import inspect
import logging
import math
import os
import random
import re
import shlex
import threading
import time
import unicodedata
import uuid
import warnings
import weakref
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast

import grpc
import grpc.aio
from google.protobuf import timestamp_pb2

from cwsandbox import _directory_upload as _dirup
from cwsandbox._auth import AuthConfig, resolve_auth_metadata
from cwsandbox._defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS,
    DEFAULT_FILE_OPERATION_CAP_BYTES,
    DEFAULT_FSS_RETRY_BUDGET_SECONDS,
    DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS,
    DEFAULT_FSS_STOP_TIMEOUT_SECONDS,
    DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
    DEFAULT_MAX_POLL_INTERVAL_SECONDS,
    DEFAULT_POLL_BACKOFF_FACTOR,
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_POLL_RETRY_BUDGET_SECONDS,
    DEFAULT_POLL_RPC_TIMEOUT_SECONDS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    MAX_AUTO_FALLBACK_BYTES,
    MAX_CONCURRENT_FILE_REQUESTS_PER_BATCH,
    MAX_FILE_UNARY_BYTES,
    MAX_LINE_BUFFER_BYTES,
    STAT_INTEGRITY_TIMEOUT_SECONDS,
    STDIN_CHUNK_SIZE,
    STREAMING_OUTPUT_QUEUE_SIZE,
    STREAMING_READ_STDERR_CAP_BYTES,
    STREAMING_RESPONSE_QUEUE_SIZE,
    STREAMING_RESUME_BACKOFF_SECONDS,
    STREAMING_RESUME_MAX_ATTEMPTS,
    STREAMING_RESUME_MAX_BACKOFF_SECONDS,
    STREAMING_WRITE_CHUNK_SIZE,
    TRUNCATION_CHECK_MIN_BYTES,
    SandboxDefaults,
    _normalize_tags,
    _resolve_selector,
    _validate_poll_config,
)
from cwsandbox._direct import (
    DirectDataPlaneClient,
    DirectDataPlanePermissionUnavailable,
    DirectDataPlaneUnavailable,
)
from cwsandbox._error_info import (
    CWSANDBOX_BACKEND_UNAVAILABLE,
    CWSANDBOX_COMMAND_TIMEOUT,
    CWSANDBOX_DIRECT_CREDENTIAL_STALE,
    CWSANDBOX_DNS_EGRESS_UNAVAILABLE,
    CWSANDBOX_ERROR_DOMAIN,
    CWSANDBOX_ETAG_MISMATCH,
    CWSANDBOX_FILE_IO_FAILED,
    CWSANDBOX_FILE_IS_DIRECTORY,
    CWSANDBOX_FILE_NOT_FOUND,
    CWSANDBOX_FILE_TOO_LARGE,
    CWSANDBOX_FILE_TRUNCATED,
    CWSANDBOX_FSS_BUCKET_MISMATCH,
    CWSANDBOX_FSS_BUCKET_PROVISIONING,
    CWSANDBOX_FSS_NOT_FOUND,
    CWSANDBOX_FSS_NOT_READY,
    CWSANDBOX_FSS_NOT_SUPPORTED,
    CWSANDBOX_FSS_QUOTA_EXCEEDED,
    CWSANDBOX_FSS_SIZE_EXCEEDED,
    CWSANDBOX_FSS_WAIT_TIMEOUT,
    CWSANDBOX_INVALID_REQUEST,
    CWSANDBOX_NETWORK_CONFIG_IN_USE,
    CWSANDBOX_NETWORK_CONFIG_NOT_FOUND,
    CWSANDBOX_RESOURCE_CEILING_EXCEEDED,
    CWSANDBOX_RUNNER_CAPACITY_EXHAUSTED,
    CWSANDBOX_RUNNER_OVERLOADED,
    CWSANDBOX_RUNNER_SHARD_RETIRING,
    CWSANDBOX_SANDBOX_DISPLAY_NAME_IN_USE,
    CWSANDBOX_SANDBOX_NOT_FOUND,
    CWSANDBOX_VOLUME_BACKEND_NOT_FOUND,
    CWSANDBOX_VOLUME_IN_USE,
    CWSANDBOX_VOLUME_NOT_FOUND,
    CWSANDBOX_VOLUME_NOT_READY,
    CWSANDBOX_VOLUME_NOT_SNAPSHOTTABLE,
    CWSANDBOX_VOLUME_PLACEMENT_CONFLICT,
    CWSANDBOX_VOLUME_QUOTA_EXCEEDED,
    CWSANDBOX_VOLUME_RUNNER_INELIGIBLE,
    CWSANDBOX_VOLUME_RUNNER_UNAVAILABLE,
    CWSANDBOX_VOLUME_TYPE_NOT_SUPPORTED,
    FILE_ERROR_REASONS,
    SNAPSHOT_INTERNAL_REASONS,
    SNAPSHOT_TRANSIENT_REASONS,
    SPILLOVER_ELIGIBLE_REASONS,
    STREAM_BACKPRESSURE,
    STREAM_TRUNCATED,
    UNAVAILABLE_REASONS,
    is_not_found,
    parse_error_info,
)
from cwsandbox._loop_manager import _LoopManager
from cwsandbox._network import (
    create_channel,
    paginate_async,
    parse_grpc_target,
    translate_grpc_error,
)
from cwsandbox._network_config import NetworkConfig, _update_network_config_async
from cwsandbox._proto import (
    resource_scope_pb2,
    sandbox_pb2,
    sandbox_pb2_grpc,
    settings_pb2,
    settings_pb2_grpc,
)
from cwsandbox._resources import normalize_resources
from cwsandbox._spec import (
    coerce_security_context,
    dns_egress_from_proto,
    egress_rule_from_proto,
    ingress_rule_from_proto,
    network_to_proto,
    object_storage_to_proto,
    scratch_volume_to_proto,
    security_context_to_proto,
    volume_mount_to_proto,
    volumes_to_proto,
)
from cwsandbox._types import (
    Container,
    DataPlaneMode,
    DirectoryUploadResult,
    DNSEgressMode,
    EgressRule,
    Endpoint,
    EndpointAuth,
    EndpointKind,
    EndpointShareToken,
    ExecOutcome,
    FileSystemSnapshot,
    FileSystemSnapshotBucketConfig,
    FileSystemSnapshotBucketMode,
    FileSystemSnapshotOptions,
    FileSystemSnapshotStatus,
    FileSystemSnapshotTrigger,
    HttpsEndpointStatus,
    ImagePullCredentials,
    IngressRule,
    LogCursor,
    LogStreamReader,
    NetworkOptions,
    ObjectStorageAccess,
    OperationRef,
    PlacementMode,
    PlacementSpillover,
    Process,
    ProcessResult,
    PurgeResult,
    RegisteredVolumeOptions,
    ResourceOptions,
    ResourceScope,
    SandboxControl,
    SandboxFileType,
    ScratchVolumeOptions,
    Secret,
    SecurityContext,
    Service,
    ServiceProtocol,
    ServiceVisibility,
    StreamReader,
    StreamWriter,
    TerminalResult,
    TerminalSession,
    TlsPassthroughEndpointStatus,
    VolumeMount,
    _coerce_container,
    _coerce_object_storage_access,
    _coerce_volume_mount,
    _LogLine,
    _unique_secrets_by_env_var,
    _validate_containers,
)
from cwsandbox.exceptions import (
    CWSandboxError,
    DNSEgressUnavailableError,
    NetworkConfigError,
    NetworkConfigEtagMismatchError,
    NetworkConfigInUseError,
    NetworkConfigNotFoundError,
    SandboxCommandTimeoutError,
    SandboxError,
    SandboxExecutionError,
    SandboxFailedError,
    SandboxFileError,
    SandboxLogReplayGapError,
    SandboxLogResumeError,
    SandboxNameInUseError,
    SandboxNotFoundError,
    SandboxNotRunningError,
    SandboxProtocolError,
    SandboxRequestTimeoutError,
    SandboxResourceExhaustedError,
    SandboxSnapshotError,
    SandboxStreamBackpressureError,
    SandboxStreamInterruptedError,
    SandboxStreamTruncatedError,
    SandboxTerminalStateUnavailableError,
    SandboxTerminatedError,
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
    VolumeBackendNotFoundError,
    VolumeError,
    VolumeInUseError,
    VolumeNotFoundError,
    VolumeNotReadyError,
    VolumeNotSnapshottableError,
    VolumePlacementConflictError,
    VolumeQuotaExceededError,
    VolumeRunnerIneligibleError,
    VolumeRunnerUnavailableError,
    VolumeTypeNotSupportedError,
)

if TYPE_CHECKING:
    import concurrent.futures

    from cwsandbox._session import Session

_STARTUP_POLL_WINDOW_SECONDS = 15.0
_STARTUP_POLL_MAX_INTERVAL_SECONDS = 0.5

logger = logging.getLogger(__name__)


@dataclass
class _PreparedDataPlaneCall:
    """A data-plane stub plus the metadata and optional direct-channel lease."""

    stub: Any
    metadata: tuple[tuple[str, str], ...]
    direct_lease: Any | None = None
    invalidate_credential: Callable[[], Awaitable[None]] | None = None
    _released: bool = False

    async def release(self, *, discard: bool = False) -> None:
        if self._released:
            return
        self._released = True
        if self.direct_lease is not None:
            await self.direct_lease.release(discard=discard)

    @property
    def is_direct(self) -> bool:
        return self.direct_lease is not None

    async def discard(self) -> None:
        if self.direct_lease is not None:
            await self.direct_lease.discard()

    async def discard_stale_credential(self, error: grpc.RpcError) -> None:
        if self.invalidate_credential is None or error.code() != grpc.StatusCode.PERMISSION_DENIED:
            return
        parsed = parse_error_info(error)
        if (
            parsed is not None
            and parsed.domain == CWSANDBOX_ERROR_DOMAIN
            and parsed.reason == CWSANDBOX_DIRECT_CREDENTIAL_STALE
        ):
            await self.invalidate_credential()

    def release_when_done(self, call: Any) -> None:
        """Hold a direct channel until a streaming RPC reaches a terminal state."""

        if self.direct_lease is None:
            return

        async def _release(done_call: Any) -> None:
            discard = False
            try:
                code = done_call.code()
                if inspect.isawaitable(code):
                    code = await code
                discard = code == grpc.StatusCode.UNAVAILABLE
            except Exception:
                pass
            if discard:
                await self.discard()
            await self.release(discard=discard)

        call.add_done_callback(lambda done_call: asyncio.create_task(_release(done_call)))


_T = TypeVar("_T")


async def _data_plane_responses(
    call: AsyncIterable[_T], prepared: _PreparedDataPlaneCall
) -> AsyncIterator[_T]:
    try:
        async for response in call:
            if response is None:
                raise SandboxProtocolError(
                    "The sandbox service returned a stream response that could not be decoded"
                )
            yield response
    except grpc.RpcError as exc:
        await prepared.discard_stale_credential(exc)
        raise


class SandboxStatus(StrEnum):
    """Sandbox lifecycle status values.

    Lifecycle: CREATING | PREPARING -> RUNNING -> TERMINATING -> COMPLETED | FAILED

    Attributes:
        PENDING: Sandbox has been accepted but not yet scheduled.
        CREATING: Sandbox container is being created.
        PREPARING: Accepted image fill; not placed. Gateway does not insert
            this state yet. ``wait()`` polls through it; it is not a success.
        RUNNING: Sandbox is running and ready for operations.
        PAUSED: Sandbox is paused (resources may be reclaimed).
        TERMINATING: Sandbox is draining through its grace period before exit.
        COMPLETED: Sandbox exited normally (check ``returncode``).
        FAILED: Sandbox failed to start or encountered a fatal error.
        TERMINATED: Sandbox was stopped via ``stop()`` or timeout (deprecated
            in favor of the TERMINATING -> COMPLETED/FAILED flow, but still
            emitted by older backends).
        UNSPECIFIED: Status is unknown or not yet reported by the backend.
    """

    RUNNING = "running"
    CREATING = "creating"
    PREPARING = "preparing"
    PENDING = "pending"
    PAUSED = "paused"
    TERMINATING = "terminating"
    COMPLETED = "completed"
    FAILED = "failed"
    TERMINATED = "terminated"
    UNSPECIFIED = "unspecified"

    @classmethod
    def from_proto(cls, proto_status: int) -> SandboxStatus:
        """Convert protobuf State enum to SandboxStatus."""
        try:
            proto_name = sandbox_pb2.State.Name(proto_status)
            enum_name = proto_name.replace("STATE_", "")
            return cls[enum_name]
        except (ValueError, KeyError):
            logger.warning("Unknown sandbox status %s, treating as UNSPECIFIED", proto_status)
            return cls.UNSPECIFIED

    def to_proto(self) -> int:
        """Convert SandboxStatus to protobuf State enum."""
        proto_name = f"STATE_{self.name}"
        return sandbox_pb2.State.Value(proto_name)


@dataclass(frozen=True, kw_only=True)
class ContainerStatus:
    """Observed state of one container on a sandbox.

    Sandbox ``status`` / ``returncode`` stay primary-owned. This row is the
    kubelet's view of that named container.

    Attributes:
        name: Container name.
        state: Observed lifecycle state of this container.
        exit_code: Exit code once the container is in a terminal state.
            None while the container is still running.
        restart_count: Times the container has restarted.
    """

    name: str
    state: SandboxStatus
    exit_code: int | None = None
    restart_count: int = 0


def _fss_status_from_proto(value: int) -> FileSystemSnapshotStatus:
    """Convert a proto SnapshotState enum to the SDK enum."""
    try:
        name = sandbox_pb2.SnapshotState.Name(value).replace("SNAPSHOT_STATE_", "")
        return FileSystemSnapshotStatus[name]
    except (ValueError, KeyError):
        logger.warning("Unknown snapshot status %s, treating as UNSPECIFIED", value)
        return FileSystemSnapshotStatus.UNSPECIFIED


def _scope_to_proto(scope: ResourceScope | str | None) -> resource_scope_pb2.ResourceScope:
    value = ResourceScope.UNSPECIFIED if scope is None else ResourceScope(scope)
    return {
        ResourceScope.UNSPECIFIED: resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED,
        ResourceScope.TENANT_ORG: resource_scope_pb2.RESOURCE_SCOPE_TENANT_ORG,
        ResourceScope.USER: resource_scope_pb2.RESOURCE_SCOPE_USER,
    }[value]


def _effective_snapshot_scope(scope: ResourceScope | None) -> ResourceScope:
    if scope is None or scope == ResourceScope.UNSPECIFIED:
        return ResourceScope.TENANT_ORG
    return scope


def _scope_from_proto(value: int) -> ResourceScope:
    try:
        name = resource_scope_pb2.ResourceScope.Name(value).removeprefix("RESOURCE_SCOPE_")
        return ResourceScope[name]
    except (ValueError, KeyError):
        logger.warning("Unknown resource scope %s, treating as UNSPECIFIED", value)
        return ResourceScope.UNSPECIFIED


def _fss_trigger_from_proto(value: int) -> FileSystemSnapshotTrigger:
    """Convert a proto SnapshotTrigger enum to the SDK enum."""
    try:
        name = sandbox_pb2.SnapshotTrigger.Name(value).replace("SNAPSHOT_TRIGGER_", "")
        if name == "ON_DELETE":
            return FileSystemSnapshotTrigger.ON_DELETE
        return FileSystemSnapshotTrigger[name]
    except (ValueError, KeyError):
        logger.warning("Unknown snapshot trigger %s, treating as UNSPECIFIED", value)
        return FileSystemSnapshotTrigger.UNSPECIFIED


def _fss_bucket_mode_from_proto(value: int) -> FileSystemSnapshotBucketMode:
    """Convert a proto FileSystemSnapshotBucketMode enum to the SDK enum."""
    try:
        name = settings_pb2.FileSystemSnapshotBucketMode.Name(value).replace(
            "FILE_SYSTEM_SNAPSHOT_BUCKET_MODE_", ""
        )
        return FileSystemSnapshotBucketMode[name]
    except (ValueError, KeyError):
        logger.warning("Unknown snapshot bucket mode %s, treating as UNSPECIFIED", value)
        return FileSystemSnapshotBucketMode.UNSPECIFIED


def _proto_timestamp_to_datetime(message: Any, field_name: str) -> datetime | None:
    """Return a UTC datetime for a set proto Timestamp field, else None."""
    if not message.HasField(field_name):
        return None
    result = getattr(message, field_name).ToDatetime(tzinfo=UTC)
    return result if isinstance(result, datetime) else None


def _snapshot_from_proto(proto: sandbox_pb2.FileSystemSnapshot) -> FileSystemSnapshot:
    """Convert a proto FileSystemSnapshot to the SDK dataclass."""
    return FileSystemSnapshot(
        file_system_snapshot_id=proto.file_system_snapshot_id,
        status=_fss_status_from_proto(proto.state),
        status_reason=proto.state_reason,
        size_bytes=proto.size_bytes,
        source_sandbox_id=proto.source_sandbox_id,
        trigger=_fss_trigger_from_proto(proto.trigger),
        scope=_scope_from_proto(proto.scope),
        create_user_id=proto.create_user_id,
        request_id=proto.request_id,
        object_bucket=proto.object_bucket,
        source_volume_name=proto.source_volume_name,
        created_at=_proto_timestamp_to_datetime(proto, "create_time"),
        updated_at=_proto_timestamp_to_datetime(proto, "updated_at"),
        completed_at=_proto_timestamp_to_datetime(proto, "complete_time"),
    )


def _bucket_config_from_proto(
    proto: settings_pb2.FileSystemSnapshotBucketConfig,
) -> FileSystemSnapshotBucketConfig:
    """Convert a proto FileSystemSnapshotBucketConfig to the SDK dataclass."""
    return FileSystemSnapshotBucketConfig(
        mode=_fss_bucket_mode_from_proto(proto.mode),
        bucket_name=proto.bucket_name,
        region=proto.region,
        effective_bucket_name=proto.effective_bucket_name,
    )


@dataclass(frozen=True)
class _SandboxView:
    """Adapt a v1 Sandbox resource to poll/lifecycle field accessors."""

    _sandbox: sandbox_pb2.Sandbox

    @property
    def sandbox_id(self) -> str:
        return self._sandbox.sandbox_id

    @property
    def sandbox_status(self) -> int:
        return self._sandbox.status.state

    @property
    def exit_code(self) -> int:
        return self._sandbox.status.exit_code

    @property
    def runner_id(self) -> str:
        return self._sandbox.status.runner_id

    @property
    def runner_group_id(self) -> str:
        return self._sandbox.status.runner_group_id

    @property
    def status_reason(self) -> str:
        return self._sandbox.status.state_reason

    @property
    def started_at_time(self) -> Any:
        if self._sandbox.status.HasField("start_time"):
            return self._sandbox.status.start_time
        return None

    @property
    def endpoint_share_token(self) -> str | None:
        token = self._sandbox.endpoint_share_token
        return token if isinstance(token, str) and token else None

    @property
    def has_share_token_endpoint(self) -> bool:
        """Whether the create response describes an HTTPS share-token endpoint."""
        service_groups: list[Any] = []
        if self._sandbox.HasField("spec"):
            service_groups.extend(self._sandbox.spec.services)
        if self._sandbox.HasField("status"):
            service_groups.extend(self._sandbox.status.services)
        return any(
            service.HasField("endpoint")
            and service.endpoint.kind == sandbox_pb2.ENDPOINT_KIND_HTTPS
            and service.endpoint.auth == sandbox_pb2.ENDPOINT_AUTH_SHARE_TOKEN
            for service in service_groups
        )

    def HasField(self, field_name: str) -> bool:
        if field_name == "exit_code":
            return self._sandbox.status.HasField("exit_code")
        if field_name in ("start_time", "create_time", "end_time", "started_at_time"):
            key = "start_time" if field_name == "started_at_time" else field_name
            return self._sandbox.status.HasField(key)
        if field_name in ("status", "spec"):
            return self._sandbox.HasField(field_name)
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sandbox, name)


def _as_sandbox_view(value: Any, *, sandbox_id: str | None = None) -> _SandboxView:
    """Normalize Get/List sandbox messages to ``_SandboxView``.

    Duck-typed stand-ins used by unit tests (SimpleNamespace/MagicMock that
    already expose ``sandbox_status``) are returned unchanged.

    Raises:
        SandboxProtocolError: ``value`` is ``None``, which is what the gRPC
            layer yields when a response cannot be deserialized.
    """
    if value is None:
        target = f" for sandbox {sandbox_id}" if sandbox_id else ""
        raise SandboxProtocolError(
            f"The sandbox service returned a response that could not be decoded{target}"
        )
    if isinstance(value, _SandboxView):
        return value
    if isinstance(value, sandbox_pb2.Sandbox):
        return _SandboxView(value)
    # Non-proto stand-ins already expose the poll accessors.
    if hasattr(value, "sandbox_status"):
        return cast(_SandboxView, value)
    return _SandboxView(value)


DEFAULT_SCRATCH_VOLUME_NAME = "workspace"

_DISPLAY_NAME_MAX_BYTES = 128
# UUID spellings the backend parses as IDs: dashed, dashed with any single
# ASCII character on each side (not only braces), and 32 hex. The
# ``urn:uuid:`` form is already rejected by the colon rule.
_DISPLAY_NAME_DASHED_UUID = (
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_DISPLAY_NAME_UUID_RE = re.compile(
    _DISPLAY_NAME_DASHED_UUID
    + r"|[\x00-\x7f]"
    + _DISPLAY_NAME_DASHED_UUID
    + r"[\x00-\x7f]|[0-9a-fA-F]{32}"
)


def _validate_display_name(display_name: str | None) -> str | None:
    """Check a sandbox ``display_name`` against the backend rules.

    Mirrors the backend check so callers fail fast; the backend stays
    authoritative. ``None`` and ``""`` mean no name.

    Raises:
        TypeError: ``display_name`` is not a string.
        ValueError: ``display_name`` breaks a naming rule.
    """
    if display_name is None or display_name == "":
        return None
    if not isinstance(display_name, str):
        raise TypeError(f"display_name must be a str, got {type(display_name).__name__}")
    try:
        size = len(display_name.encode("utf-8"))
    except UnicodeEncodeError:
        size = None
    if (
        size is None
        or size > _DISPLAY_NAME_MAX_BYTES
        or display_name.strip() != display_name
        or any(ch in "/\\:" or unicodedata.category(ch) == "Cc" for ch in display_name)
        or _DISPLAY_NAME_UUID_RE.fullmatch(display_name)
    ):
        raise ValueError(
            f"invalid display_name {display_name!r}: must be valid UTF-8 of at most "
            f"{_DISPLAY_NAME_MAX_BYTES} bytes, without leading or trailing whitespace, "
            "slashes, backslashes, colons, control characters, or a UUID value"
        )
    return display_name


def _coerce_file_system_snapshot(
    value: FileSystemSnapshotOptions | Mapping[str, Any] | None,
) -> FileSystemSnapshotOptions | None:
    """Coerce convenience FSS options (maps to a named scratch volume)."""
    if value is None:
        return None
    if isinstance(value, FileSystemSnapshotOptions):
        return value
    if isinstance(value, Mapping):
        return FileSystemSnapshotOptions(**value)
    raise TypeError(
        "file_system_snapshot must be FileSystemSnapshotOptions, dict, or None, "
        f"got {type(value).__name__}"
    )


def _scratch_from_fss_options(
    opts: FileSystemSnapshotOptions,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return (SandboxVolume kwargs, VolumeMount kwargs or None) for convenience FSS."""
    scratch: dict[str, Any] = {}
    if opts.size is not None:
        scratch["size"] = opts.size
    if opts.file_system_snapshot_id is not None:
        scratch["restore_from_snapshot_id"] = opts.file_system_snapshot_id
    volume = {"name": opts.name or DEFAULT_SCRATCH_VOLUME_NAME, "scratch": scratch}
    if not opts.mount_path:
        return volume, None
    mount = {"volume": volume["name"], "mount_path": opts.mount_path}
    return volume, mount


_CONTAINERS_EXCLUSIVE_KWARGS = (
    "container_image",
    "command",
    "args",
    "resources",
    "mounted_files",
    "secrets",
    "image_pull_credentials",
    "environment_variables",
)


def _normalize_container_target(container: str | None) -> str | None:
    if container is None:
        return None
    stripped = container.strip()
    return stripped or None


def _set_request_container(message: Any, container: str | None) -> None:
    target = _normalize_container_target(container)
    if target:
        message.container = target


def _has_compute_resources(resources: ResourceOptions | None) -> bool:
    return resources is not None and bool(resources.requests or resources.limits or resources.gpu)


def _validate_container_compute(containers: Sequence[Container]) -> None:
    count = len(containers)
    for row in containers:
        is_primary = row.primary or count == 1
        resources = normalize_resources(row.resources)
        if count > 1 and not _has_compute_resources(resources):
            label = row.name or "<unnamed>"
            raise ValueError(
                f"container {label!r} requires resources when more than one container is specified"
            )
        if resources is not None and resources.gpu and not is_primary:
            raise ValueError("GPU is only allowed on the primary container")


def _containers_conflict_message(conflicts: Sequence[str]) -> str:
    listed = ", ".join(conflicts)
    return f"containers= is mutually exclusive with single-container kwargs ({listed})"


async def _create_snapshot_via_stub(
    stub: sandbox_pb2_grpc.SandboxServiceStub,
    sandbox_id: str,
    *,
    request_id: str | None,
    wait_for_ready: bool,
    auth_metadata: tuple[tuple[str, str], ...],
    timeout: float,
    scratch_volume_name: str | None = None,
    scope: resource_scope_pb2.ResourceScope = resource_scope_pb2.RESOURCE_SCOPE_UNSPECIFIED,
) -> FileSystemSnapshot:
    """Call CreateFileSystemSnapshot on ``stub``; return the new snapshot record.

    When ``wait_for_ready`` is False, return the record from the create response
    (likely still CREATING). When True, poll GetFileSystemSnapshot until
    READY/FAILED and return the READY record.
    """
    request = sandbox_pb2.CreateFileSystemSnapshotRequest(sandbox_id=sandbox_id, scope=scope)
    if request_id:
        request.request_id = request_id
    if scratch_volume_name:
        request.scratch_volume_name = scratch_volume_name
    try:
        response = await stub.CreateFileSystemSnapshot(
            request, timeout=timeout, metadata=auth_metadata
        )
    except grpc.RpcError as e:
        raise _translate_rpc_error(
            e, sandbox_id=sandbox_id, operation="Create file-system snapshot"
        ) from e
    created = _snapshot_from_proto(response)
    if not wait_for_ready:
        return created

    settled = await _wait_for_snapshot_via_stub(
        stub,
        created.file_system_snapshot_id,
        auth_metadata=auth_metadata,
        timeout=timeout,
    )
    if settled.status == FileSystemSnapshotStatus.FAILED:
        raise _snapshot_failure(settled)
    return settled


def _snapshot_failure(snapshot: FileSystemSnapshot) -> SandboxSnapshotError:
    reason = snapshot.status_reason or "unknown error"
    return SandboxSnapshotError(
        f"Snapshot {snapshot.file_system_snapshot_id} failed: {reason}",
        file_system_snapshot_id=snapshot.file_system_snapshot_id,
    )


async def _wait_for_snapshot_via_stub(
    stub: sandbox_pb2_grpc.SandboxServiceStub,
    snapshot_id: str,
    *,
    auth_metadata: tuple[tuple[str, str], ...],
    timeout: float,
) -> FileSystemSnapshot:
    """Return the terminal snapshot record so callers can retain a confirmed failure."""
    deadline = time.monotonic() + max(0.0, timeout)
    interval = DEFAULT_POLL_INTERVAL_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SnapshotWaitTimeoutError(
                f"Timed out waiting for snapshot {snapshot_id} to become ready",
                file_system_snapshot_id=snapshot_id,
            )
        get_timeout = min(remaining, DEFAULT_POLL_RPC_TIMEOUT_SECONDS)

        async def _get_once(timeout: float = get_timeout) -> FileSystemSnapshot:
            return await _get_snapshot_via_stub(
                stub,
                snapshot_id,
                auth_metadata=auth_metadata,
                timeout=timeout,
            )

        snap = await _retry_transient_rpc(
            _get_once,
            budget_seconds=min(remaining, DEFAULT_FSS_RETRY_BUDGET_SECONDS),
            operation="Wait for file-system snapshot",
        )
        if snap.status in (FileSystemSnapshotStatus.READY, FileSystemSnapshotStatus.FAILED):
            return snap
        await asyncio.sleep(interval)
        interval = min(interval * DEFAULT_POLL_BACKOFF_FACTOR, DEFAULT_MAX_POLL_INTERVAL_SECONDS)


async def _get_snapshot_via_stub(
    stub: sandbox_pb2_grpc.SandboxServiceStub,
    file_system_snapshot_id: str,
    *,
    auth_metadata: tuple[tuple[str, str], ...],
    timeout: float,
) -> FileSystemSnapshot:
    """Call GetFileSystemSnapshot on ``stub``; return the snapshot record."""
    request = sandbox_pb2.GetFileSystemSnapshotRequest(
        file_system_snapshot_id=file_system_snapshot_id
    )
    try:
        proto = await stub.GetFileSystemSnapshot(request, timeout=timeout, metadata=auth_metadata)
    except grpc.RpcError as e:
        raise _translate_rpc_error(
            e,
            operation="Get file-system snapshot",
            file_system_snapshot_id=file_system_snapshot_id,
        ) from e
    return _snapshot_from_proto(proto)


def _validate_snapshot_retry_budget(retry_budget_seconds: float | None) -> None:
    """Reject a non-finite or negative snapshot retry budget before any RPC."""
    if retry_budget_seconds is not None and (
        not math.isfinite(retry_budget_seconds) or retry_budget_seconds < 0
    ):
        raise ValueError("retry_budget_seconds must be finite and nonnegative")


def _validate_cwd(cwd: str | None) -> None:
    """Validate cwd parameter for exec().

    Args:
        cwd: Working directory path to validate

    Raises:
        ValueError: If cwd is empty string or not an absolute path
    """
    if cwd is None:
        return
    if not cwd:
        raise ValueError("cwd cannot be empty string")
    if not cwd.startswith("/"):
        raise ValueError(f"cwd must be an absolute path, got: {cwd!r}")


def _coerce_bytes_chunk(chunk: Any) -> bytes:
    """Coerce a caller-supplied iterator chunk to bytes for gRPC transmission.

    Accepts bytes (identity), bytearray, or memoryview. Anything else raises
    TypeError; without this guard, ``bytes(int)`` would silently produce NUL
    padding and corrupt the upload.
    """
    if isinstance(chunk, bytes):
        return chunk
    if isinstance(chunk, (bytearray, memoryview)):
        return bytes(chunk)
    raise TypeError(
        f"streaming source must yield bytes-like objects (bytes, bytearray, "
        f"or memoryview); got {type(chunk).__name__}"
    )


# Sentinel marking normal exhaustion of a synchronous source iterator across the
# executor boundary. ``StopIteration`` cannot propagate out of a Future, so the
# executor task returns this instead.
_SYNC_ITER_DONE = object()


def _next_coerced_chunk(iterator: Iterator[bytes]) -> bytes | object:
    """Pull and coerce the next chunk from a sync iterator (runs in an executor).

    Returns the coerced ``bytes`` chunk, or ``_SYNC_ITER_DONE`` on normal
    exhaustion. A non-bytes-like chunk raises ``TypeError`` (the documented
    write_file_streaming contract) right here in the worker thread; the Future
    carries it back so the caller re-raises it unchanged.
    """
    try:
        chunk = next(iterator)
    except StopIteration:
        return _SYNC_ITER_DONE
    return _coerce_bytes_chunk(chunk)


async def _iter_sync_source_in_executor(source: Iterable[bytes]) -> AsyncIterator[bytes]:
    """Yield from a *synchronous* iterable without blocking the event loop.

    A caller-supplied sync iterable (a file handle, an NFS/FUSE read, a network
    generator) can block on ``next()``; driving it inline on the shared
    background loop would stall every other operation: heartbeats, other
    sandboxes' RPCs. Each ``next()`` is instead run in the default executor, so
    the blocking call parks an executor thread rather than the event loop.

    No prefetch buffer is needed: the generator advances the iterator exactly
    one step per item the consumer pulls, so a slow downstream naturally paces a
    fast source and nothing runs ahead. The downstream exec stdin path applies
    its own bounded-queue backpressure. A non-bytes-like chunk raises
    ``TypeError`` from the executor, propagating out unchanged (the documented
    write_file_streaming contract).
    """
    loop = asyncio.get_running_loop()
    iterator = iter(source)
    while True:
        item = await loop.run_in_executor(None, _next_coerced_chunk, iterator)
        if item is _SYNC_ITER_DONE:
            return
        assert isinstance(item, bytes)
        yield item


def _wrap_command_with_cwd(command: Sequence[str], cwd: str) -> list[str]:
    """Wrap command with shell cd to change working directory.

    Args:
        command: Original command and arguments (must not be empty)
        cwd: Absolute path for working directory

    Returns:
        Wrapped command: ["/bin/sh", "-c", "cd /path && exec cmd arg1 arg2"]

    Raises:
        ValueError: If command is empty
    """
    if not command:
        raise ValueError("Command cannot be empty when wrapping with cwd")
    escaped_cwd = shlex.quote(cwd)
    escaped_command = " ".join(shlex.quote(arg) for arg in command)
    return ["/bin/sh", "-c", f"cd {escaped_cwd} && exec {escaped_command}"]


def _translate_snapshot_reason(
    reason: str,
    *,
    details: str,
    operation: str,
    file_system_snapshot_id: str | None,
    metadata: Mapping[str, str] | None,
    retry_delay: timedelta | None,
) -> CWSandboxError | None:
    """Map a trusted FSS ``CWSANDBOX_FSS_*`` reason to a typed exception.

    Returns ``None`` when ``reason`` is not a known FSS reason, so the caller
    can fall through to status-code mapping. All mapped exceptions belong to
    ``SandboxSnapshotError`` and carry the snapshot ID when known.
    """
    snapshot_classes: dict[str, type[SandboxSnapshotError]] = {
        CWSANDBOX_FSS_NOT_FOUND: SnapshotNotFoundError,
        CWSANDBOX_FSS_NOT_READY: SnapshotNotReadyError,
        CWSANDBOX_FSS_NOT_SUPPORTED: SnapshotNotSupportedError,
        CWSANDBOX_FSS_SIZE_EXCEEDED: SnapshotSizeExceededError,
        CWSANDBOX_FSS_QUOTA_EXCEEDED: SnapshotQuotaExceededError,
        CWSANDBOX_FSS_BUCKET_MISMATCH: SnapshotBucketMismatchError,
        CWSANDBOX_FSS_BUCKET_PROVISIONING: SnapshotBucketProvisioningError,
    }
    cls = snapshot_classes.get(reason)
    if cls is not None:
        return cls(
            f"{operation} failed ({reason}): {details}",
            file_system_snapshot_id=file_system_snapshot_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if reason in SNAPSHOT_INTERNAL_REASONS:
        return SandboxSnapshotError(
            f"{operation} failed ({reason}): {details}",
            file_system_snapshot_id=file_system_snapshot_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if reason == CWSANDBOX_FSS_WAIT_TIMEOUT:
        return SnapshotWaitTimeoutError(
            f"{operation} timed out waiting for snapshot ready ({reason}): {details}",
            file_system_snapshot_id=file_system_snapshot_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if reason in SNAPSHOT_TRANSIENT_REASONS:
        return SnapshotBackendThrottledError(
            f"Snapshot backend throttled ({reason}): {details}",
            file_system_snapshot_id=file_system_snapshot_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    return None


def _translate_volume_reason(
    reason: str,
    *,
    details: str,
    operation: str,
    volume_id: str | None,
    metadata: Mapping[str, str] | None,
    retry_delay: timedelta | None,
) -> CWSandboxError | None:
    """Map a trusted ``CWSANDBOX_VOLUME_*`` reason to a typed exception."""
    volume_classes: dict[str, type[VolumeError]] = {
        CWSANDBOX_VOLUME_NOT_FOUND: VolumeNotFoundError,
        CWSANDBOX_VOLUME_NOT_READY: VolumeNotReadyError,
        CWSANDBOX_VOLUME_PLACEMENT_CONFLICT: VolumePlacementConflictError,
        CWSANDBOX_VOLUME_TYPE_NOT_SUPPORTED: VolumeTypeNotSupportedError,
        CWSANDBOX_VOLUME_NOT_SNAPSHOTTABLE: VolumeNotSnapshottableError,
        CWSANDBOX_VOLUME_RUNNER_INELIGIBLE: VolumeRunnerIneligibleError,
        CWSANDBOX_VOLUME_BACKEND_NOT_FOUND: VolumeBackendNotFoundError,
        CWSANDBOX_VOLUME_IN_USE: VolumeInUseError,
        CWSANDBOX_VOLUME_QUOTA_EXCEEDED: VolumeQuotaExceededError,
    }
    cls = volume_classes.get(reason)
    if cls is not None:
        return cls(
            f"{operation} failed ({reason}): {details}",
            volume_id=volume_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if reason == CWSANDBOX_VOLUME_RUNNER_UNAVAILABLE:
        return VolumeRunnerUnavailableError(
            f"{operation} failed ({reason}): {details}",
            volume_id=volume_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    return None


def _translate_network_config_reason(
    reason: str,
    *,
    details: str,
    operation: str,
    network_config_id: str | None,
    metadata: Mapping[str, str] | None,
    retry_delay: timedelta | None,
) -> CWSandboxError | None:
    """Map a trusted NetworkConfig reason to a typed exception."""
    network_config_classes: dict[str, type[NetworkConfigError]] = {
        CWSANDBOX_NETWORK_CONFIG_NOT_FOUND: NetworkConfigNotFoundError,
        CWSANDBOX_NETWORK_CONFIG_IN_USE: NetworkConfigInUseError,
        CWSANDBOX_ETAG_MISMATCH: NetworkConfigEtagMismatchError,
        CWSANDBOX_DNS_EGRESS_UNAVAILABLE: DNSEgressUnavailableError,
    }
    cls = network_config_classes.get(reason)
    if cls is None:
        return None
    return cls(
        f"{operation} failed ({reason}): {details}",
        network_config_id=network_config_id,
        reason=reason,
        metadata=metadata,
        retry_delay=retry_delay,
    )


def _is_runner_shard_retiring_error(error: grpc.RpcError) -> bool:
    parsed = parse_error_info(error)
    return (
        parsed is not None
        and parsed.domain == CWSANDBOX_ERROR_DOMAIN
        and parsed.reason == CWSANDBOX_RUNNER_SHARD_RETIRING
    )


def _is_unavailable_rpc_error(error: grpc.RpcError) -> bool:
    return error.code() == grpc.StatusCode.UNAVAILABLE


def _is_log_session_wrong_shard_error(error: grpc.RpcError) -> bool:
    parsed = parse_error_info(error)
    return (
        parsed is not None
        and parsed.domain == CWSANDBOX_ERROR_DOMAIN
        and parsed.reason == CWSANDBOX_BACKEND_UNAVAILABLE
        and bool(parsed.metadata.get("owner_shard_id"))
        and bool(parsed.metadata.get("local_shard_id"))
    )


def _translate_rpc_error(
    e: grpc.RpcError,
    *,
    sandbox_id: str | None = None,
    operation: str = "operation",
    filepath: str | None = None,
    file_system_snapshot_id: str | None = None,
    volume_id: str | None = None,
    network_config_id: str | None = None,
    exec_stream: bool = False,
) -> CWSandboxError:
    """Translate gRPC RpcError to appropriate CWSandbox exception.

    Resolves the exception class in this priority order:

    1. If AIP-193 ``ErrorInfo`` is present with a matching ``domain`` and the
       ``reason`` matches a known ``CWSANDBOX_*`` string, use the reason-
       specific mapping (file ops, sandbox-not-found, timeout, unavailable).
       Reason mapping only applies when the ErrorInfo ``domain`` matches
       ``CWSANDBOX_ERROR_DOMAIN``. This is a namespace gate, not a peer-
       identity check: any peer with a valid TLS certificate can set the
       domain field, but distinct AIP-193 services (``google.rpc.*``,
       third-party sidecars, service-mesh-injected details) typically use
       their own domain, so the gate prevents accidental collisions with
       reason strings emitted by other AIP-193 services in the gRPC pipe.
       Peer-identity trust comes from the TLS trust chain, not this check.
    2. Otherwise fall through to gRPC status code mapping (NOT_FOUND,
       CANCELLED, DEADLINE_EXCEEDED, UNAVAILABLE).
    3. Otherwise delegate to the shared transport-level translator.

    Any parsed ``ErrorInfo`` / ``RetryInfo`` fields are attached to the
    returned exception regardless of which branch picks the class - the
    ``reason`` attribute is populated even when the domain does not match,
    so callers that want to inspect raw server metadata still can.

    For ``SandboxFileError``, ``filepath`` is resolved from the caller's
    ``filepath`` kwarg first, then falls back to
    ``ErrorInfo.metadata["filepath"]`` if the backend provided one. The
    explicit kwarg always wins so client-local context survives even
    when the backend drops metadata.

    Args:
        e: The gRPC RpcError to translate.
        sandbox_id: Optional sandbox ID for context in error messages.
        operation: Description of the operation that failed.
        exec_stream: True for an error raised while consuming StreamExec.
        filepath: Optional file path for file-op callers; used as fallback
            target for ``SandboxFileError.filepath``.

    Returns:
        An appropriate CWSandbox exception.
    """
    code = e.code()
    details = e.details() or str(e)
    parsed = parse_error_info(e)
    reason = parsed.reason if parsed is not None else None
    metadata = parsed.metadata if parsed is not None else None
    retry_delay = parsed.retry_delay if parsed is not None else None
    domain_trusted = parsed is not None and parsed.domain == CWSANDBOX_ERROR_DOMAIN

    # grpcio can report this local status during teardown. The exec
    # collector checks its deadline first. Never make this a replay signal.
    if (
        exec_stream
        and code == grpc.StatusCode.INTERNAL
        and details == "Internal error from Core"
        and parsed is None
    ):
        return SandboxStreamInterruptedError(
            f"{operation} failed: {details}. The command outcome is unknown."
        )

    if domain_trusted and reason is not None:
        parsed_metadata = parsed.metadata if parsed is not None else {}
        if reason in FILE_ERROR_REASONS:
            effective_filepath = (
                filepath if filepath is not None else parsed_metadata.get("filepath")
            )
            return SandboxFileError(
                f"File operation failed ({reason}): {details}",
                filepath=effective_filepath,
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if reason == CWSANDBOX_SANDBOX_NOT_FOUND:
            return SandboxNotFoundError(
                f"Sandbox '{sandbox_id}' not found" if sandbox_id else details,
                sandbox_id=sandbox_id,
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if reason == CWSANDBOX_SANDBOX_DISPLAY_NAME_IN_USE:
            return SandboxNameInUseError(
                f"{operation} failed ({reason}): {details}",
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if reason == CWSANDBOX_COMMAND_TIMEOUT:
            return SandboxCommandTimeoutError(
                f"{operation} timed out: {details}",
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if reason in UNAVAILABLE_REASONS:
            return SandboxUnavailableError(
                f"Service unavailable: {details}",
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        # File-system snapshot (FSS) reasons. The transient ones subclass
        # SandboxUnavailableError so the poll loop treats them as retryable;
        # the rest are terminal SandboxSnapshotError variants.
        snapshot_exc = _translate_snapshot_reason(
            reason,
            details=details,
            operation=operation,
            file_system_snapshot_id=file_system_snapshot_id,
            metadata=metadata,
            retry_delay=retry_delay,
        )
        if snapshot_exc is not None:
            return snapshot_exc
        volume_exc = _translate_volume_reason(
            reason,
            details=details,
            operation=operation,
            volume_id=volume_id or (parsed_metadata.get("volume_id") if parsed_metadata else None),
            metadata=metadata,
            retry_delay=retry_delay,
        )
        if volume_exc is not None:
            return volume_exc
        network_config_exc = _translate_network_config_reason(
            reason,
            details=details,
            operation=operation,
            network_config_id=network_config_id
            or (parsed_metadata.get("network_config_id") if parsed_metadata else None),
            metadata=metadata,
            retry_delay=retry_delay,
        )
        if network_config_exc is not None:
            return network_config_exc

    if code == grpc.StatusCode.NOT_FOUND:
        # An FSS operation carries a snapshot ID, not a sandbox ID. Map a bare
        # NOT_FOUND (no AIP-193 FSS reason, e.g. an older backend or a proxy that
        # dropped the metadata) to the documented SnapshotNotFoundError so callers
        # catching it still work.
        if file_system_snapshot_id is not None:
            return SnapshotNotFoundError(
                f"File-system snapshot '{file_system_snapshot_id}' not found",
                file_system_snapshot_id=file_system_snapshot_id,
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if volume_id is not None:
            return VolumeNotFoundError(
                f"Volume '{volume_id}' not found",
                volume_id=volume_id,
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        if network_config_id is not None:
            return NetworkConfigNotFoundError(
                f"NetworkConfig '{network_config_id}' not found",
                network_config_id=network_config_id,
                reason=reason,
                metadata=metadata,
                retry_delay=retry_delay,
            )
        return SandboxNotFoundError(
            f"Sandbox '{sandbox_id}' not found" if sandbox_id else details,
            sandbox_id=sandbox_id,
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if code == grpc.StatusCode.CANCELLED:
        return SandboxNotRunningError(
            f"{operation} was cancelled"
            + (f" (sandbox {sandbox_id} connection closed)" if sandbox_id else ""),
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if code == grpc.StatusCode.DEADLINE_EXCEEDED:
        return SandboxRequestTimeoutError(
            f"{operation} timed out: {details}",
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if code == grpc.StatusCode.UNAVAILABLE:
        return SandboxUnavailableError(
            f"Service unavailable: {details}",
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return SandboxResourceExhaustedError(
            f"{operation} resource exhausted: {details}",
            reason=reason,
            metadata=metadata,
            retry_delay=retry_delay,
        )
    return translate_grpc_error(
        e,
        operation=operation,
        fallback_cls=SandboxError,
        parsed=parsed,
    )


def _normalize_placement_spillover(
    value: PlacementSpillover | str | None,
) -> PlacementSpillover:
    """Normalize spillover config; ``None`` means ``STRICT``."""
    if value is None:
        return PlacementSpillover.STRICT
    if isinstance(value, str):
        return PlacementSpillover(value.lower())
    return value


def _resolve_placement_for_spillover(
    placement_mode: PlacementMode | None,
    spillover: PlacementSpillover,
    *,
    from_template: bool,
    from_file: bool = False,
) -> PlacementMode | None:
    """Validate spillover against placement_mode/template; resolve attempt-1 mode.

    For non-``STRICT`` spillover, an unset/unspecified primary is filled in as
    the spillover's first mode (CKS or serverless). Templates and from-file
    creates only allow ``STRICT``.
    """
    if from_file and spillover != PlacementSpillover.STRICT:
        raise ValueError(
            f"placement_spillover must be STRICT for run_from_file (got {spillover.value!r})"
        )
    if from_template and spillover != PlacementSpillover.STRICT:
        raise ValueError(
            f"placement_spillover must be STRICT for template sandboxes (got {spillover.value!r})"
        )
    if spillover == PlacementSpillover.STRICT:
        return placement_mode

    primary = placement_mode
    if primary == PlacementMode.UNSPECIFIED:
        primary = None

    if spillover == PlacementSpillover.CKS_THEN_SERVERLESS:
        if primary == PlacementMode.SERVERLESS:
            raise ValueError(
                "placement_spillover='cks_then_serverless' requires "
                "placement_mode=cks (or unset); got serverless"
            )
        return PlacementMode.CKS if primary is None else primary

    if spillover == PlacementSpillover.SERVERLESS_THEN_CKS:
        if primary == PlacementMode.CKS:
            raise ValueError(
                "placement_spillover='serverless_then_cks' requires "
                "placement_mode=serverless (or unset); got cks"
            )
        return PlacementMode.SERVERLESS if primary is None else primary

    return placement_mode


# Raw Compose YAML cap for CreateSandboxFromFile (Gateway also enforces this).
_CREATE_FROM_FILE_CONTENTS_MAX_BYTES = 256 * 1024

_FROM_FILE_UNSUPPORTED_KWARGS = frozenset(
    {
        "build_contexts",
        "container_image",
        "containers",
        "environment_variables",
        "file_system_snapshot",
        "headless_services",
        "instance_type",
        "mounted_files",
        "network_ids",
        "resources",
        "runtime_class",
        "secrets",
        "security_context",
        "services",
        "template_id",
        "volumes",
        "working_dir",
    }
)


@dataclass(frozen=True)
class _FromFileCreate:
    """CreateSandboxFromFile payload. Do not log ``contents``."""

    contents: bytes
    file_type: SandboxFileType
    primary_service: str | None
    image_overrides: dict[str, str]
    default_resources: ResourceOptions | None
    control: SandboxControl
    image_pull_credentials: tuple[ImagePullCredentials, ...]

    def __repr__(self) -> str:
        return (
            f"_FromFileCreate(file_type={self.file_type!r}, "
            f"control={self.control!r}, "
            f"primary_service={self.primary_service!r}, "
            f"contents=<{len(self.contents)} bytes>, "
            f"image_overrides={self.image_overrides!r}, "
            f"default_resources={self.default_resources!r}, "
            f"image_pull_credentials={self.image_pull_credentials!r})"
        )


def _read_from_file_contents(contents: str | Path | bytes) -> bytes:
    if isinstance(contents, bytes):
        return contents
    return Path(contents).read_bytes()


def _coerce_sandbox_file_type(file_type: SandboxFileType | str) -> SandboxFileType:
    if isinstance(file_type, str):
        return SandboxFileType(file_type.lower())
    if not isinstance(file_type, SandboxFileType):
        raise TypeError(f"file_type must be SandboxFileType or str, got {type(file_type).__name__}")
    return file_type


_SANDBOX_CONTROL_FROM_PROTO = {
    sandbox_pb2.CONTROL_PLATFORM: SandboxControl.PLATFORM,
    sandbox_pb2.CONTROL_CONTAINER_ENGINE: SandboxControl.CONTAINER_ENGINE,
}


def _coerce_sandbox_control(control: SandboxControl | str) -> SandboxControl:
    if isinstance(control, str):
        return SandboxControl(control.lower())
    if not isinstance(control, SandboxControl):
        raise TypeError(f"control must be SandboxControl or str, got {type(control).__name__}")
    return control


def _coerce_from_file_pull_credentials(
    credentials: Sequence[ImagePullCredentials | dict[str, Any]] | None,
) -> tuple[ImagePullCredentials, ...]:
    if credentials is None:
        return ()
    if isinstance(credentials, (ImagePullCredentials, Mapping, str, bytes)):
        raise TypeError(
            "run_from_file() image_pull_credentials must be a list of "
            "ImagePullCredentials (one per registry), got a single "
            f"{type(credentials).__name__}"
        )
    coerced: list[ImagePullCredentials] = []
    for item in credentials:
        if isinstance(item, Mapping):
            item = ImagePullCredentials(**item)
        elif not isinstance(item, ImagePullCredentials):
            raise TypeError(
                "image_pull_credentials entries must be ImagePullCredentials or dict, "
                f"got {type(item).__name__}"
            )
        coerced.append(item)
    return tuple(coerced)


def _is_spillover_eligible(error: grpc.RpcError) -> bool:
    """True when a CreateSandbox failure may trigger one alternate-mode retry.

    Spillable when the primary mode cannot satisfy the request, identified
    by AIP-193 reasons in ``SPILLOVER_ELIGIBLE_REASONS`` from
    ``CWSANDBOX_ERROR_DOMAIN``. A resource ceiling allows spillover only with
    ``INVALID_ARGUMENT``; the alternate mode's policy may accept the request.
    Never spills on auth, other ``INVALID_ARGUMENT`` failures, or ambiguous
    transport failures without a recognized placement rejection.
    """
    parsed = parse_error_info(error)
    if parsed is None or parsed.domain != CWSANDBOX_ERROR_DOMAIN:
        return False
    code = error.code()
    if parsed.reason == CWSANDBOX_RESOURCE_CEILING_EXCEEDED:
        return code == grpc.StatusCode.INVALID_ARGUMENT
    return parsed.reason in SPILLOVER_ELIGIBLE_REASONS and code in (
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.UNAVAILABLE,
    )


def _create_attempt_definitely_rejected(error: grpc.RpcError) -> bool:
    """True when a CreateSandbox error means the server did not commit a sandbox.

    Restore the original request id only for a definite rejection status or
    a recognized placement rejection. Ambiguous transport failures keep the
    spilled id so a later ``start()`` retries the same create, even when the
    error carries an unrelated reason.
    """
    return error.code() in (
        grpc.StatusCode.INVALID_ARGUMENT,
        grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.UNAUTHENTICATED,
        grpc.StatusCode.PERMISSION_DENIED,
        grpc.StatusCode.NOT_FOUND,
    ) or _is_spillover_eligible(error)


def _volume_source_is_scratch(volume: sandbox_pb2.SandboxVolume) -> bool:
    """True when the volume is scratch (explicit or proto3 default).

    Proto3 optional oneof: an unset source serializes as scratch.
    ``HasField("scratch")`` is false for that default, so treat
    "not a named volume" as scratch.
    """
    return not volume.HasField("volume_id")


def _https_endpoint_auth(proto_auth: int) -> EndpointAuth | None:
    """Map a proto HTTPS auth value, or None when unspecified/unknown."""
    if proto_auth == sandbox_pb2.ENDPOINT_AUTH_OPEN:
        return EndpointAuth.OPEN
    if proto_auth == sandbox_pb2.ENDPOINT_AUTH_SHARE_TOKEN:
        return EndpointAuth.SHARE_TOKEN
    return None


def _scratch_names_from_volumes(volumes: Sequence[Any]) -> tuple[str, ...]:
    """Collect scratch volume names; skip registered-volume mounts."""
    names: list[str] = []
    for vol in volumes:
        if isinstance(vol, RegisteredVolumeOptions):
            continue
        if isinstance(vol, ScratchVolumeOptions):
            names.append(vol.name)
            continue
        if isinstance(vol, Mapping):
            if "volume_id" in vol:
                continue
            name = vol.get("name", "")
            if name:
                names.append(str(name))
    return tuple(names)


_PollErrorClassification = Literal["retryable", "fatal"]


# Maximum time to honor for a server-hinted retry_delay (AIP-193 RetryInfo).
# Ensures one hinted sleep cannot consume the entire retry budget in a
# single sleep - the remaining budget is also a ceiling, so a misconfigured
# server emitting a large hint still only stalls the poll by at most
# min(hint, budget, 10s).
MAX_POLL_RETRY_HINTED_DELAY_SECONDS: float = 10.0

# A successful create can omit a share token while the Gateway confirms the
# HTTPS URL durably. Replaying the exact request_id/body asks the owning runner
# for the existing token without creating another sandbox. Recovery is bounded
# by a short overall budget, and each replay also honors the caller's API
# request timeout, so it cannot hold the create lock or block stop().
ENDPOINT_SHARE_TOKEN_REPLAY_ATTEMPTS: int = 3
ENDPOINT_SHARE_TOKEN_REPLAY_DELAY_SECONDS: float = 1.0
ENDPOINT_SHARE_TOKEN_REPLAY_MAX_DELAY_SECONDS: float = 5.0
ENDPOINT_SHARE_TOKEN_REPLAY_BUDGET_SECONDS: float = 15.0
ENDPOINT_SHARE_TOKEN_REPLAY_RPC_TIMEOUT_SECONDS: float = 5.0
_ACCEPTED_CREATE_REQUEST_TYPES: dict[str, type[Any]] = {
    "CreateSandbox": sandbox_pb2.CreateSandboxRequest,
    "CreateSandboxFromTemplate": sandbox_pb2.CreateSandboxFromTemplateRequest,
}

# Bounded retry budget for post-stop NOT_FOUND responses. The backend
# persists terminal state for stopped sandboxes, so Get should return
# COMPLETED or FAILED. NOT_FOUND here is expected only in a narrow race
# between the backend's terminal-state write and our next poll, or in
# backend-rollout skew; retrying briefly lets the backend converge. If
# NOT_FOUND persists past this budget, SandboxTerminalStateUnavailableError
# is raised so the caller sees the ambiguity explicitly.
NOT_FOUND_AFTER_STOP_RETRY_BUDGET_SECONDS: float = 2.0

# Bounded grace re-poll for COMPLETED responses that lack an exit code. The
# runner reports exit codes on a batched status flush (~5s cadence), so a Get
# can observe COMPLETED before the report carrying the code lands in the
# backend. Once the poll loop latches the terminal state, returncode is
# frozen, so take up to EXIT_CODE_GRACE_POLLS extra polls first. Bounded
# because "no code" is also a legitimate permanent state (older gateways,
# gateway-initiated stops, containers that never ran).
EXIT_CODE_GRACE_POLLS: int = 2
EXIT_CODE_GRACE_POLL_INTERVAL_SECONDS: float = 2.0
# Per-RPC timeout for the grace re-poll's single unretried Get. Deliberately
# short and separate from the primary poll's 15s/30s retry envelope: the
# grace poll is best-effort enrichment of an answer already in hand.
EXIT_CODE_GRACE_RPC_TIMEOUT_SECONDS: float = 2.0


_RETRYABLE_POLL_EXCEPTIONS: tuple[type[CWSandboxError], ...] = (
    SandboxUnavailableError,
    SandboxRequestTimeoutError,
    SandboxResourceExhaustedError,
)


# In-band error codes the server may emit on a streaming response.  These
# are application-level (the gRPC call itself succeeds); the codes describe
# server-side outcomes for the streaming session.  Mirrors the documented
# error contract in sandbox_pb2.pyi (LogStreamError.code).
#
# Per the wire contract every LogStreamError is terminal — the server will
# not send further frames on the same call.  The client's recovery action
# is dictated by the code:
#
#   SESSION_NOT_FOUND / REPLAY_GAP / RUNNER_UNAVAILABLE / RUNNER_DRAINING
#       reconnect with a FRESH init (no resume_session_id / resume_offset)
#       to pick up the live tail from the current head. On a stream started
#       from a caller cursor (stream_logs(resume=...)), raise
#       SandboxLogResumeError instead (SandboxLogReplayGapError for
#       REPLAY_GAP), at any point in the stream.
#   STREAM_INTERRUPTED
#       reconnect and RESUME (keep session_id / offset). The server still
#       holds the session; this is emitted on routine restarts/deploys.
#   INVALID_RESUME_OFFSET
#       terminal, no retry — the echoed offset is corrupt and reconnecting
#       with the same state would just reproduce the failure. Raised as
#       SandboxLogResumeError on a stream started from a caller cursor.
#   SANDBOX_NOT_FOUND / PERMISSION_DENIED / other unknown codes
#       terminal, no retry — surface to the caller as a SandboxError.
_STREAMING_SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
_STREAMING_REPLAY_GAP = "REPLAY_GAP"
_STREAMING_INVALID_RESUME_OFFSET = "INVALID_RESUME_OFFSET"
_STREAMING_RUNNER_UNAVAILABLE = "RUNNER_UNAVAILABLE"
_STREAMING_RUNNER_DRAINING = "RUNNER_DRAINING"
_STREAMING_INTERRUPTED = "STREAM_INTERRUPTED"

# Codes that the wire contract says are transient — the client should drop
# its resume state and reconnect with a fresh init.  Membership in this set
# is the only thing that controls fresh-reinit behavior; the dispatcher
# below treats every other documented code as terminal.
_STREAMING_FRESH_REINIT_CODES: frozenset[str] = frozenset(
    {
        _STREAMING_SESSION_NOT_FOUND,
        _STREAMING_REPLAY_GAP,
        _STREAMING_RUNNER_UNAVAILABLE,
        _STREAMING_RUNNER_DRAINING,
    }
)


def _exec_stream_error(message: str, code: str | None) -> SandboxExecutionError:
    """Build the typed exception for a terminal ``ExecStreamError``.

    ``STREAM_BACKPRESSURE`` means the output stream was ended early because it
    was not being read fast enough to keep up with the command's output, so
    some output was lost. Surface it as ``SandboxStreamBackpressureError`` (a
    subclass of ``SandboxExecutionError``) with guidance the caller can act on,
    rather than an opaque exec failure.

    ``STREAM_TRUNCATED`` means the command ran to completion but some of its
    output was lost in transit. Surface it as ``SandboxStreamTruncatedError``
    with guidance (use a file for large output; re-run only if idempotent).

    For both, the code is carried on ``.stream_code`` (a streaming-channel
    code). Interruptions retain the raw reason on SandboxStreamInterruptedError.
    Other errors retain it on SandboxExecutionError.
    """
    if code in (_STREAMING_INTERRUPTED, _STREAMING_RUNNER_DRAINING, _STREAMING_RUNNER_UNAVAILABLE):
        return SandboxStreamInterruptedError(f"Exec stream error: {message}", reason=code)
    if code == STREAM_BACKPRESSURE:
        return SandboxStreamBackpressureError(
            "Output stream ended early because it was not being read fast "
            "enough to keep up with the command's output; some output was "
            "lost. If you do slow work between reads, move it off the read "
            "loop (drain into a fast local sink such as a file, then process "
            "afterward) and use read_file_streaming / write_file_streaming for "
            "large files. If the destination is itself slow (rate-limited API, "
            "slow disk) and cannot keep up no matter how tight the loop, split "
            "the work into smaller transfers. Retrying the same pattern will "
            "hit this again.",
            stream_code=code,
        )
    if code == STREAM_TRUNCATED:
        return SandboxStreamTruncatedError(
            "The command completed but some of its output was lost in transit, "
            "so the output you received is incomplete. For large output, write "
            "it to a file and retrieve the file (read_file_streaming) instead "
            "of streaming over stdout. Re-running may truncate again and may "
            "have side effects, so re-run only if the command is idempotent.",
            stream_code=code,
        )
    return SandboxExecutionError(
        f"Exec stream error: {message}",
        reason=code or None,
    )


# gRPC status codes that indicate a transient transport-level failure where
# a resume attempt makes sense.  DEADLINE_EXCEEDED is intentionally excluded
# — it reflects a real client timeout that the caller asked for, not a
# server-side blip.  CANCELLED is excluded because it is overwhelmingly a
# client- or server-initiated signal (sandbox.stop(), call.cancel() during
# shutdown, intentional teardown) — retrying it just burns the resume
# budget on a session that is being torn down on purpose.  NOT_FOUND /
# PERMISSION_DENIED / INVALID_ARGUMENT are terminal and must not be
# retried.
_STREAMING_RESUMABLE_STATUS_CODES: frozenset[grpc.StatusCode] = frozenset(
    {
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.INTERNAL,
        grpc.StatusCode.UNKNOWN,
    }
)


def _is_resumable_transport_error(exc: BaseException) -> bool:
    """Return True if a streaming gRPC error is worth attempting to resume.

    Only the transport-level codes that typically map to a gateway pod
    restart or a transient network blip qualify.  Anything else, including
    DEADLINE_EXCEEDED (caller-requested timeout), NOT_FOUND, PERMISSION_DENIED,
    and INVALID_ARGUMENT, propagates as-is.

    Note: this classifier intentionally diverges from ``_translate_rpc_error``,
    the canonical translator that consults AIP-193 ``ErrorInfo`` reasons
    (e.g. ``CWSANDBOX_*``) when deciding the typed-exception class.  The
    streaming retry loop runs on the hot path during transient gateway
    churn, so it dispatches on the raw ``grpc.StatusCode`` only and skips
    the metadata parse.  The current set of streaming errors the backend
    emits has no AIP-193 reason payload, so the simpler check is correct
    today.  If the backend ever attaches a ``CWSANDBOX_*`` reason to a
    streaming error (e.g. a hypothetical ``CWSANDBOX_RUNNER_TERMINATED``
    on ``INTERNAL``), this classifier should be updated to consult
    ``_translate_rpc_error`` first and dispatch on the resulting typed
    exception, matching the pattern in ``_classify_poll_error``.
    """
    if not isinstance(exc, grpc.aio.AioRpcError):
        return False
    return exc.code() in _STREAMING_RESUMABLE_STATUS_CODES


def _exec_deadline_passed(deadline: float | None) -> bool:
    """Return True if the caller's exec deadline (a ``time.monotonic()`` value) has passed.

    Use it when a StreamExec call fails with a status other than
    ``DEADLINE_EXCEEDED``. When the deadline fires while a stdin frame is being
    sent, grpcio fails the send and gives the call a local ``INTERNAL``
    ("Internal error from Core") status, which can reach the caller before the
    real ``DEADLINE_EXCEEDED``. The client set the deadline, so once it has
    passed, the deadline is the cause whatever status the call reports.
    """
    return deadline is not None and time.monotonic() >= deadline


def _is_retryable_transient_error(exc: CWSandboxError) -> bool:
    """Return whether a translated failure belongs to the transient registry."""
    return not isinstance(exc, SandboxNotFoundError) and isinstance(exc, _RETRYABLE_POLL_EXCEPTIONS)


def _classify_poll_error(exc: CWSandboxError) -> _PollErrorClassification:
    """Classify a translated poll exception as retryable or fatal.

    NOT_FOUND is always fatal regardless of the reason or transport code
    that produced it - callers that receive ``SandboxNotFoundError`` have an
    authoritative "gone" signal and must not retry it at the poll level.
    """
    return "retryable" if _is_retryable_transient_error(exc) else "fatal"


async def _retry_transient_rpc(
    attempt: Callable[[], Awaitable[_T]],
    *,
    budget_seconds: float,
    operation: str,
    non_retryable: tuple[type[CWSandboxError], ...] = (),
) -> _T:
    """Run ``attempt`` with bounded retry on transient CWSandbox errors.

    ``attempt`` performs exactly one RPC try and must raise a *translated*
    ``CWSandboxError`` on failure (i.e. wrap the stub call and
    ``_translate_rpc_error``). Only classes in ``_RETRYABLE_POLL_EXCEPTIONS``
    are retried - transient unavailability, request-deadline, resource
    exhaustion, and FSS backend-throttling (which subclasses
    ``SandboxUnavailableError``). Every other error, including ``NOT_FOUND``
    and ``FAILED_PRECONDITION``, is fatal and re-raised on the first attempt.

    ``non_retryable`` lists exception classes to treat as fatal even when they
    would otherwise be retryable. Use it when the per-attempt timeout *is* the
    operation's ceiling, so a deadline is the ceiling being hit rather than a
    transient blip - retrying would just re-spend the full (large) timeout and
    overrun the ceiling (the loop bounds the inter-attempt gap, not attempt
    duration).

    ``budget_seconds`` caps wall-clock time spent *retrying*; it never delays
    the first attempt. On exhaustion the last translated exception is re-raised
    unchanged. AIP-193 ``RetryInfo`` hints are honored; otherwise the backoff
    uses the same decorrelated jitter as the status-poll loop.
    """
    retry_deadline: float | None = None
    last_exc: CWSandboxError | None = None
    prev_sleep = DEFAULT_POLL_INTERVAL_SECONDS
    attempts = 0

    while True:
        try:
            return await attempt()
        except CWSandboxError as exc:
            last_exc = exc
            if (
                isinstance(exc, non_retryable)
                or _classify_poll_error(exc) != "retryable"
                or budget_seconds <= 0
            ):
                raise

            # First retryable failure starts the budget timer.
            if retry_deadline is None:
                retry_deadline = time.monotonic() + budget_seconds

            attempts += 1
            now = time.monotonic()
            if now >= retry_deadline:
                logger.debug(
                    "FSS retry budget exhausted for %s after %d attempt(s)",
                    operation,
                    attempts,
                )
                raise
            remaining = retry_deadline - now
            hinted_delay = exc.retry_delay.total_seconds() if exc.retry_delay else None
            if hinted_delay is not None and hinted_delay > 0:
                sleep_for = min(hinted_delay, remaining, MAX_POLL_RETRY_HINTED_DELAY_SECONDS)
            else:
                base = DEFAULT_POLL_INTERVAL_SECONDS
                cap = DEFAULT_MAX_POLL_INTERVAL_SECONDS
                jitter_ceiling = max(
                    base, min(cap, prev_sleep * DEFAULT_POLL_BACKOFF_FACTOR, remaining)
                )
                sleep_for = min(random.uniform(base, jitter_ceiling), remaining)
            logger.debug(
                "FSS retry for %s: sleep=%.2fs remaining=%.2fs attempt=%d",
                operation,
                sleep_for,
                remaining,
                attempts,
            )
        await asyncio.sleep(sleep_for)
        prev_sleep = sleep_for
        # A long hinted delay can exhaust the budget while we slept; re-raise
        # rather than issuing an attempt guaranteed to overrun the ceiling.
        assert retry_deadline is not None
        if time.monotonic() >= retry_deadline:
            assert last_exc is not None
            raise last_exc


TRANSIENT_UNAVAILABLE_MAX_ATTEMPTS: int = 3
"""Total attempts (first try included) for ``_retry_transient_unavailable``."""

TRANSIENT_UNAVAILABLE_JITTER: float = 0.2
"""Upward-only jitter on the server's ``RetryInfo`` delay (never sleeps less)."""

TRANSIENT_UNAVAILABLE_MIN_ATTEMPT_SECONDS: float = 5.0
"""Time a retried attempt must still have after the backoff, or the last error is raised.

Keeps a starved final attempt from failing with ``DEADLINE_EXCEEDED`` and
hiding the server's ``UNAVAILABLE`` reason.
"""


def _transient_unavailable_hint(e: grpc.RpcError) -> tuple[float, str | None] | None:
    """Return ``(delay_seconds, reason)`` when the server asked for a retry, else ``None``.

    Eligible only when the raw gRPC status is ``UNAVAILABLE`` *and* the server
    attached a usable, non-negative AIP-193 ``RetryInfo`` delay. The translated
    exception class is not used: ``SandboxUnavailableError`` also covers bare
    ``UNAVAILABLE`` (proxy, dead connection) and non-UNAVAILABLE statuses that
    carry an unavailable reason, none of which this policy retries.
    """
    if e.code() != grpc.StatusCode.UNAVAILABLE:
        return None
    parsed = parse_error_info(e)
    if parsed is None or parsed.retry_delay is None:
        return None
    delay = parsed.retry_delay.total_seconds()
    if delay < 0:
        return None
    return delay, parsed.reason


async def _retry_transient_unavailable(
    attempt: Callable[[float], Awaitable[_T]],
    *,
    timeout: float,
    operation: str,
    enabled: bool = True,
    max_attempts: int = TRANSIENT_UNAVAILABLE_MAX_ATTEMPTS,
    still_valid: Callable[[], bool] | None = None,
    reconcile: Callable[[float], Awaitable[_T | None]] | None = None,
) -> _T:
    """Retry an idempotent unary RPC within one timeout and attempt limit.

    The attempt receives the remaining timeout and lets raw grpc.RpcError
    escape. Honor a server RetryInfo hint in full, including zero. Raise if
    it exceeds MAX_POLL_RETRY_HINTED_DELAY_SECONDS or leaves too little
    time for another call. This differs from _retry_transient_rpc, which
    backs off even when the server provides no hint.

    Only plain stop supplies reconcile for a bare UNAVAILABLE. After backoff
    it reads the sandbox and returns an observed result, or None to retry.
    Check the remaining time and stub identity after each wait so cancelling
    a concurrent stop cannot trigger a retry on a closed channel.
    """
    deadline = time.monotonic() + timeout
    rpc_timeout = timeout
    attempts = 0
    while True:
        attempts += 1
        try:
            return await attempt(rpc_timeout)
        except grpc.RpcError as e:
            if not enabled or attempts >= max_attempts:
                raise
            hint = _transient_unavailable_hint(e)
            if hint is not None:
                delay, reason = hint
            elif (
                reconcile is not None
                and e.code() == grpc.StatusCode.UNAVAILABLE
                and parse_error_info(e) is None
            ):
                delay = DEFAULT_POLL_INTERVAL_SECONDS * 2 ** (attempts - 1)
                reason = "lost reply"
            else:
                raise
            if delay > MAX_POLL_RETRY_HINTED_DELAY_SECONDS:
                raise
            sleep_for = delay * random.uniform(1.0, 1.0 + TRANSIENT_UNAVAILABLE_JITTER)
            if time.monotonic() + sleep_for + TRANSIENT_UNAVAILABLE_MIN_ATTEMPT_SECONDS > deadline:
                raise
            logger.info(
                "Retrying %s after transient unavailability: reason=%s attempt=%d/%d delay=%.2fs",
                operation,
                reason,
                attempts + 1,
                max_attempts,
                sleep_for,
            )
            await asyncio.sleep(sleep_for)
            rpc_timeout = deadline - time.monotonic()
            if rpc_timeout < TRANSIENT_UNAVAILABLE_MIN_ATTEMPT_SECONDS:
                raise
            if still_valid is not None and not still_valid():
                raise
            if hint is None and reconcile is not None:
                observed = await reconcile(rpc_timeout)
                if observed is not None:
                    return observed
                rpc_timeout = deadline - time.monotonic()
                if rpc_timeout < TRANSIENT_UNAVAILABLE_MIN_ATTEMPT_SECONDS:
                    raise
                if still_valid is not None and not still_valid():
                    raise


_R = TypeVar("_R")


def _validate_batch_paths(paths: Iterable[str], method: str) -> None:
    """Require every batch path to be non-empty, absolute, and unique."""
    seen: set[str] = set()
    for path in paths:
        if not path:
            raise ValueError(f"{method} path must not be empty")
        if not path.startswith("/"):
            raise ValueError(f"{method} path must be absolute, got: {path!r}")
        if path in seen:
            raise ValueError(f"{method} contains duplicate path: {path!r}")
        seen.add(path)


async def _map_file_batch(
    items: Sequence[_T],
    operation: Callable[[_T], Awaitable[_R]],
) -> list[_R]:
    """Run ``operation`` per item with capped concurrency, in input order.

    At most ``MAX_CONCURRENT_FILE_REQUESTS_PER_BATCH`` calls are in flight.
    After the first failure no new item starts; in-flight calls are left to
    finish, then the first error is raised.
    """
    results: list[_R | None] = [None] * len(items)
    errors: list[Exception] = []
    pending = iter(enumerate(items))

    async def worker() -> None:
        for index, item in pending:
            if errors:
                return
            try:
                results[index] = await operation(item)
            except Exception as e:
                errors.append(e)
                return

    workers = min(MAX_CONCURRENT_FILE_REQUESTS_PER_BATCH, len(items))
    await asyncio.gather(*(worker() for _ in range(workers)))
    if errors:
        raise errors[0]
    return cast(list[_R], results)


# ---------------------------------------------------------------------------
# Lifecycle state types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NotStarted:
    cancelled: bool = False


@dataclass(frozen=True)
class _Starting:
    sandbox_id: str
    status: SandboxStatus = SandboxStatus.PENDING


@dataclass(frozen=True)
class _Running:
    sandbox_id: str
    status: SandboxStatus = SandboxStatus.RUNNING
    runner_id: str | None = None
    runner_group_id: str | None = None
    started_at: datetime | None = None


@dataclass(frozen=True)
class _Stopping:
    sandbox_id: str
    status: SandboxStatus = SandboxStatus.TERMINATING
    runner_id: str | None = None
    runner_group_id: str | None = None
    started_at: datetime | None = None


@dataclass(frozen=True)
class _Terminal:
    sandbox_id: str
    status: SandboxStatus
    returncode: int | None = None
    runner_id: str | None = None
    runner_group_id: str | None = None
    started_at: datetime | None = None


_LifecycleState = _NotStarted | _Starting | _Running | _Stopping | _Terminal


@dataclass(frozen=True)
class _StopSnapshots:
    """Archives accepted by the server, independent of later cleanup stops."""

    ids: tuple[str, ...]
    scope: ResourceScope
    # Poll in response order. A timeout leaves the current ID unconfirmed.
    ready_count: int = 0
    failed: FileSystemSnapshot | None = None

    @property
    def pending(self) -> tuple[str, ...]:
        return self.ids[self.ready_count :]


class _SandboxInfoLike(Protocol):
    """Structural type for protobuf sandbox info responses.

    Required fields are always present. Optional fields are guarded by
    hasattr/getattr in _apply_sandbox_info. The main-process exit code
    arrives as proto3 ``optional int32 exit_code``; its presence is checked
    via ``HasField("exit_code")`` (with a getattr fallback for non-proto
    stand-ins that lack presence tracking).
    """

    @property
    def sandbox_id(self) -> Any: ...
    @property
    def sandbox_status(self) -> Any: ...
    @property
    def exit_code(self) -> int: ...
    def HasField(self, field_name: str) -> bool: ...


_RUNNING_STATUSES = frozenset({SandboxStatus.RUNNING, SandboxStatus.PAUSED})
_TERMINAL_STATUSES = frozenset(
    {SandboxStatus.COMPLETED, SandboxStatus.FAILED, SandboxStatus.TERMINATED}
)


def _exit_code_from_info(info: _SandboxInfoLike) -> int | None:
    """Exit code from a sandbox info response, None when absent.

    The backend reports it as proto3 ``optional int32 exit_code``: HasField
    distinguishes "exited 0" from "not reported" (older gateways, gateway-
    initiated stops, and sandboxes whose container never ran omit the field
    entirely).
    """
    try:
        if info.HasField("exit_code"):
            return info.exit_code
        return None
    except (ValueError, AttributeError):
        # ValueError: proto message whose descriptor lacks the field (stubs
        # vendored before exit_code existed). AttributeError: non-proto
        # stand-ins (tests) without HasField.
        return getattr(info, "exit_code", None)


def _lifecycle_state_from_info(
    *,
    sandbox_id: str,
    status: SandboxStatus,
    runner_id: str | None = None,
    runner_group_id: str | None = None,
    started_at: datetime | None = None,
    returncode: int | None = None,
) -> _LifecycleState:
    """Build a lifecycle state from sandbox info fields.

    Used by _from_sandbox_info and _apply_sandbox_info (poll/query).
    """
    if status in _RUNNING_STATUSES:
        return _Running(
            sandbox_id=sandbox_id,
            status=status,
            runner_id=runner_id,
            runner_group_id=runner_group_id,
            started_at=started_at,
        )
    if status == SandboxStatus.TERMINATING:
        return _Stopping(
            sandbox_id=sandbox_id,
            status=status,
            runner_id=runner_id,
            runner_group_id=runner_group_id,
            started_at=started_at,
        )
    if status in _TERMINAL_STATUSES:
        return _Terminal(
            sandbox_id=sandbox_id,
            status=status,
            returncode=returncode,
            runner_id=runner_id,
            runner_group_id=runner_group_id,
            started_at=started_at,
        )
    return _Starting(sandbox_id=sandbox_id, status=status)


@dataclass(frozen=True, kw_only=True)
class SandboxPage:
    """One page of sandboxes from ``Sandbox.list_page()``.

    Attributes:
        sandboxes: Sandbox handles on this page, in server order. May be
            empty even when ``next_page_token`` is set.
        next_page_token: Pass as ``page_token`` to fetch the next page, or
            ``None`` when this is the last page.
    """

    sandboxes: list[Sandbox]
    next_page_token: str | None = None


class Sandbox:
    """CWSandbox client with sync/async hybrid API.

    All methods return immediately and can be used in both sync and async contexts.
    Operations are executed in a background event loop managed by _LoopManager.

    Examples:
        Factory method:
        ```python
        sb = Sandbox.run("echo", "hello")  # Returns immediately
        result = sb.exec(["echo", "more"]).result()  # Block for result
        sb.stop().result()  # Block for completion
        ```

        Context manager (recommended):
        ```python
        with Sandbox.run("sleep", "infinity") as sb:
            result = sb.exec(["echo", "hello"]).result()
        # Automatically stopped on exit
        ```

        Async context manager:
        ```python
        async with Sandbox.run("sleep", "infinity") as sb:
            result = await sb.exec(["echo", "hello"])
        ```

    Attributes:
        sandbox_id: Unique identifier for this sandbox.
        display_name: Optional name, unique among active sandboxes in the org.
        status: Cached status from last API call.
        runner_id: Runner ID where sandbox is running.
        returncode: Exit code if sandbox completed.
        started_at: When sandbox started running.
        dns_egress_names: Hostnames granted to the sandbox (from status.effective_egress).
        endpoint_share_token: Create-only share-token credential for
            ``auth=SHARE_TOKEN`` HTTPS URLs. Get, list, and ``from_id``
            omit it. Use ``as_headers()`` to authenticate requests.
    """

    def __init__(
        self,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        defaults: SandboxDefaults | None = None,
        auth: AuthConfig | None = None,
        container_image: str | None = None,
        tags: list[str] | None = None,
        base_url: str | None = None,
        request_timeout_seconds: float | None = None,
        create_retry_budget_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        profile_ids: list[str] | None = None,
        profile_names: list[str] | None = None,
        runner_ids: list[str] | None = None,
        resources: ResourceOptions | dict[str, Any] | None = None,
        mounted_files: list[dict[str, Any]] | None = None,
        s3_mount: dict[str, Any] | None = None,
        ports: list[dict[str, Any]] | None = None,
        network: NetworkOptions | dict[str, Any] | None = None,
        network_config_id: str | None = None,
        file_system_snapshot: FileSystemSnapshotOptions | dict[str, Any] | None = None,
        max_timeout_seconds: int | None = None,
        placement_mode: PlacementMode | str | None = None,
        placement_spillover: PlacementSpillover | str | None = None,
        services: list[Service] | tuple[Service, ...] | None = None,
        volumes: (
            list[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any]]
            | tuple[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any], ...]
            | None
        ) = None,
        template_id: str | None = None,
        image_pull_credentials: ImagePullCredentials | dict[str, Any] | None = None,
        runtime_class: str | None = None,
        headless_services: bool | None = None,
        security_context: SecurityContext | dict[str, Any] | None = None,
        working_dir: str | None = None,
        object_storage_access: ObjectStorageAccess | dict[str, Any] | None = None,
        environment_variables: dict[str, str] | None = None,
        annotations: dict[str, str] | None = None,
        secrets: Sequence[Secret | dict[str, Any]] | None = None,
        data_plane_mode: DataPlaneMode | str | None = None,
        containers: Sequence[Container | Mapping[str, Any]] | None = None,
        display_name: str | None = None,
        _from_file: _FromFileCreate | None = None,
        _session: Session | None = None,
    ) -> None:
        """Initialize a sandbox (does not start it).

        Args:
            command: Optional command to run in the sandbox
            args: Optional arguments for the command
            defaults: Optional SandboxDefaults to apply
            auth: Authentication mode or provider. Explicit values override
                ``defaults.auth`` for this sandbox instance.
            container_image: Container image to use (default: python:3.11)
            tags: Optional tags for the sandbox
            base_url: API URL (default: CWSANDBOX_BASE_URL env or localhost)
            create_retry_budget_seconds: Opt-in capacity retry budget per placement
                attempt, in seconds (default 0, disabled). Retries trusted runner
                capacity/overload rejections with backoff and the same request ID.
                Does not retry quota, auth, or ambiguous transport failures.
            request_timeout_seconds: Timeout for API requests (client-side,
                default: 300s). Share-token recovery also caps each replay at
                this value, 5s, and the remaining 15s recovery budget.
            poll_retry_budget_seconds: Wall-clock budget for retrying transient
                errors on the sandbox-status poll loop (default: 30s). Set to 0
                to disable retry.
            poll_rpc_timeout_seconds: Per-call timeout for poll Get RPCs
                (default: 15s). Separate from request_timeout_seconds.
            max_lifetime_seconds: Max sandbox lifetime (server-side). If not set,
                the backend controls the default.
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Optional CKS runner pin (incompatible with serverless
                and with ``placement_spillover='serverless_then_cks'``).
            resources: Resource configuration. Accepts ResourceOptions for separate
                requests/limits, or a flat dict for backward-compatible Guaranteed QoS.
            mounted_files: Files to mount into the sandbox at startup. Each dict
                should have ``mount_path`` (str) and ``file_content`` (bytes).
                Note: Mounted files are read-only at runtime. To modify a file,
                use ``sandbox.write_file()`` after the sandbox is running.
            s3_mount: Removed in 1.x; passing a value raises ``TypeError``.
            ports: Removed in 1.x; use ``services=[Service(...)]`` instead.
            network: ``NetworkOptions`` (or dict) with deny flags and optional
                create-time hostname grants (``egress=[EgressRule(dns_name=...)]``).
                Port exposure uses ``services=``. The backend stores it as a
                platform-managed NetworkConfig that ``update_network()`` edits.
            network_config_id: Bind an existing unbound ``NetworkConfig`` instead
                of sending ``network``. Mutually exclusive with ``network``;
                ``SandboxDefaults.network`` is not applied. Templates accept it
                as an override; ``run_from_file`` and ``@session.function`` do not.
            placement_mode: ``PlacementMode`` or string (``serverless`` / ``cks``).
            placement_spillover: ``PlacementSpillover`` or string. Default
                ``strict`` (no create retry). Non-strict modes retry CreateSandbox
                once on the alternate mode when the primary cannot place the
                request. ``serverless_then_cks`` cannot be combined with
                ``runner_ids``. Template and from-file sandboxes require
                ``strict``.
            services: Typed service ports (``Service`` list/tuple).
            volumes: Scratch or registered volumes (``ScratchVolumeOptions``,
                ``RegisteredVolumeOptions``, or a ``volume_id`` dict).
            runtime_class: Optional runtime-class pin (e.g. ``"gvisor"``).
            headless_services: When True, services get no dedicated virtual
                address. ``service_urls`` then report the sandbox's own
                address, which is reachable only from inside its cluster and
                can change while RUNNING, so re-read it (``get_status()``)
                instead of caching it. Who may connect is unchanged. A
                PUBLIC service without an endpoint is rejected, and only
                runners that support it are eligible. ``None`` sends nothing;
                on a template create, ``False`` clears a template's ``True``.
            security_context: In-guest privilege for the primary container.
            working_dir: Working directory for the primary container command.
            object_storage_access: Temporary object-storage credentials.
            file_system_snapshot: Convenience single-mount FSS options
                (``FileSystemSnapshotOptions`` or dict). Prefer ``volumes=`` for
                multi-volume setups. Requires the organization to be enabled for FSS.
            max_timeout_seconds: Removed in 1.x; use ``request_timeout_seconds``.
            environment_variables: Environment variables to inject into the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive config only.
            annotations: Kubernetes pod annotations for the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive metadata only.
            secrets: Secrets to inject as environment variables at create time.
                Merged with defaults (defaults first, then this list).
            data_plane_mode: Transport policy for exec, logs, and file operations.
                Defaults to ``SandboxDefaults.data_plane_mode``.
            containers: Multi-container spec. Mutually exclusive with
                ``container_image``, ``command``/``args``, ``resources``,
                ``mounted_files``, ``secrets``, ``image_pull_credentials``,
                ``environment_variables``, ``security_context``, and
                ``working_dir``. This list replaces those single-container
                fields, including the same names on ``SandboxDefaults``.
                Put secrets, env, and working_dir on each ``Container``.
            display_name: Optional name, unique among active sandboxes in the
                organization and reusable once the sandbox is terminal.
                Case-sensitive, at most 128 UTF-8 bytes, without leading or
                trailing whitespace, ``/``, ``\\``, ``:``, control characters,
                or a UUID value (``ValueError``). Pass it to ``from_id()`` to
                look the sandbox up. A name held by another active sandbox
                raises ``SandboxNameInUseError`` on create.
        """
        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            elif not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )

        display_name = _validate_display_name(display_name)

        if network_config_id is not None:
            if not isinstance(network_config_id, str) or not network_config_id:
                raise ValueError("network_config_id must be a non-empty string")
            if network is not None:
                raise ValueError(
                    "network and network_config_id are mutually exclusive; "
                    "set the rules on the NetworkConfig instead"
                )
            if _from_file is not None:
                raise TypeError("network_config_id cannot be combined with run_from_file")

        self._defaults = defaults or SandboxDefaults()
        self._session = _session
        self._auth = auth if auth is not None else self._defaults.auth

        from_template = template_id is not None
        from_file = _from_file is not None
        if from_file and from_template:
            raise TypeError("template_id cannot be combined with run_from_file")
        skip_spec_defaults = from_template or from_file
        effective_containers = (
            containers
            if containers is not None
            else (None if skip_spec_defaults else self._defaults.containers)
        )
        using_containers = effective_containers is not None
        if effective_containers is not None:
            user_containers = _validate_containers(
                tuple(_coerce_container(row) for row in effective_containers)
            )
            _validate_container_compute(user_containers)
            conflicts = [
                name
                for name, value in (
                    ("container_image", container_image),
                    ("command", command),
                    ("args", args),
                    ("resources", resources),
                    ("mounted_files", mounted_files),
                    ("secrets", secrets),
                    ("image_pull_credentials", image_pull_credentials),
                    ("environment_variables", environment_variables),
                    ("security_context", security_context),
                    ("working_dir", working_dir),
                )
                if value is not None
            ]
            if conflicts:
                raise TypeError(_containers_conflict_message(conflicts))
        else:
            user_containers = None

        # Template creates stay sparse for spec-owned fields (env, annotations,
        # command): SDK defaults would otherwise replace the template. Tags
        # still merge so session.list()/adopt can find the sandbox after a crash.
        if using_containers:
            self._command: str | None = None
            self._args: list[str] | None = None
            self._container_image: str | None = None
        else:
            self._command = command if skip_spec_defaults else command or self._defaults.command
            self._args = (
                args
                if args is not None
                else (None if skip_spec_defaults else list(self._defaults.args))
            )
            self._container_image = (
                container_image
                if skip_spec_defaults
                else container_image or self._defaults.container_image
            )
        self._base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or self._defaults.base_url
        ).rstrip("/")
        self._request_timeout_seconds = (
            request_timeout_seconds
            if request_timeout_seconds is not None
            else self._defaults.request_timeout_seconds
        )
        effective_data_plane_mode = (
            data_plane_mode if data_plane_mode is not None else self._defaults.data_plane_mode
        )
        self._data_plane_mode = (
            DataPlaneMode(effective_data_plane_mode.lower())
            if isinstance(effective_data_plane_mode, str)
            else effective_data_plane_mode
        )
        self._direct_data_plane = DirectDataPlaneClient()
        self._create_retry_budget_seconds = (
            self._defaults.create_retry_budget_seconds
            if create_retry_budget_seconds is None
            else create_retry_budget_seconds
        )
        if (
            not math.isfinite(self._create_retry_budget_seconds)
            or self._create_retry_budget_seconds < 0
        ):
            raise ValueError("create_retry_budget_seconds must be finite and nonnegative")
        self._poll_retry_budget_seconds = (
            poll_retry_budget_seconds
            if poll_retry_budget_seconds is not None
            else self._defaults.poll_retry_budget_seconds
        )
        self._poll_rpc_timeout_seconds = (
            poll_rpc_timeout_seconds
            if poll_rpc_timeout_seconds is not None
            else self._defaults.poll_rpc_timeout_seconds
        )
        _validate_poll_config(
            self._poll_retry_budget_seconds,
            self._poll_rpc_timeout_seconds,
        )
        self._max_lifetime_seconds = max_lifetime_seconds
        if not from_template and self._max_lifetime_seconds is None:
            self._max_lifetime_seconds = self._defaults.max_lifetime_seconds

        self._tags: list[str] | None = self._defaults.merge_tags(tags)
        self._observed_tags: tuple[str, ...] = tuple(self._tags or ())
        self._display_name: str | None = display_name
        self._created_at: datetime | None = None
        self._environment_variables = (
            {}
            if using_containers
            else (
                dict(environment_variables or {})
                if skip_spec_defaults
                else self._defaults.merge_environment_variables(environment_variables)
            )
        )
        self._annotations = (
            dict(annotations or {})
            if from_template
            else self._defaults.merge_annotations(annotations)
        )

        if profile_ids is not None or profile_names is not None:
            raise TypeError(
                "profile_ids/profile_names were removed in cwsandbox 1.x; "
                "use placement_mode, runner_ids, and discovery capabilities"
            )
        self._runner_ids = _resolve_selector(
            runner_ids, None if from_template else self._defaults.runner_ids
        )

        self._start_kwargs: dict[str, Any] = {}
        self._create_request_id: str | None = None
        self._placement_mode: PlacementMode | None = None
        self._placement_spillover: PlacementSpillover = PlacementSpillover.STRICT
        self._services: list[Service] | None = None
        self._template_id: str | None = None
        self._image_pull_credentials: ImagePullCredentials | None = None
        self._runtime_class: str | None = None
        self._security_context: SecurityContext | None = None
        self._working_dir: str | None = None
        self._object_storage_access: ObjectStorageAccess | None = None
        self._effective_runtime_class: str | None = None
        self._control: SandboxControl | None = None
        self._attached_volume_ids: tuple[str, ...] = ()
        self._effective_egress: tuple[EgressRule, ...] = ()
        self._effective_ingress: tuple[IngressRule, ...] = ()
        self._effective_dns_egress: DNSEgressMode | None = None
        self._requested_network_config_id: str | None = network_config_id
        self._network_config_id: str | None = network_config_id
        self._scratch_volume_names: tuple[str, ...] = ()
        self._service_urls: tuple[tuple[int, str, str], ...] = ()
        self._service_endpoints: tuple[HttpsEndpointStatus, ...] = ()
        self._service_addresses: tuple[TlsPassthroughEndpointStatus, ...] = ()
        self._endpoint_share_token: EndpointShareToken | None = None
        self._endpoint_share_token_replay_pending = False
        self._endpoint_share_token_recovery_task: asyncio.Task[None] | None = None
        self._endpoint_share_token_recovery_lock = asyncio.Lock()
        self._accepted_create_request_bytes: bytes | None = None
        self._accepted_create_rpc: str | None = None
        self._dns_egress_names: tuple[str, ...] = ()
        self._spec_containers: tuple[Container, ...] = ()
        self._container_statuses: tuple[ContainerStatus, ...] = ()
        self._status_reason: str | None = None
        # Use explicit resources or fall back to defaults, then normalize
        effective_resources = (
            None
            if using_containers
            else (
                resources
                if resources is not None or skip_spec_defaults
                else self._defaults.resources
            )
        )
        normalized = normalize_resources(effective_resources)
        if normalized is not None:
            self._start_kwargs["resources"] = normalized
        if mounted_files is not None:
            self._start_kwargs["mounted_files"] = mounted_files
        if s3_mount is not None:
            raise TypeError("s3_mount was removed in cwsandbox 1.x")
        if ports is not None:
            raise TypeError("ports was removed in cwsandbox 1.x")
        # Use explicit network or fall back to defaults
        effective_network = (
            network
            if network is not None or from_template or network_config_id is not None
            else self._defaults.network
        )
        if effective_network is not None:
            self._start_kwargs["network"] = effective_network
        # Use explicit file-system snapshot mount or fall back to defaults.
        effective_fss = (
            file_system_snapshot
            if file_system_snapshot is not None
            else (None if skip_spec_defaults else self._defaults.file_system_snapshot)
        )
        effective_fss = _coerce_file_system_snapshot(effective_fss)
        if effective_fss is not None:
            self._start_kwargs["file_system_snapshot"] = effective_fss
        if max_timeout_seconds is not None:
            raise TypeError(
                "max_timeout_seconds was removed in cwsandbox 1.x; use request_timeout_seconds"
            )
        if placement_mode is not None:
            if isinstance(placement_mode, str):
                placement_mode = PlacementMode(placement_mode.lower())
            self._placement_mode = placement_mode
        elif not from_template and self._defaults.placement_mode is not None:
            pm = self._defaults.placement_mode
            self._placement_mode = PlacementMode(pm.lower()) if isinstance(pm, str) else pm
        if placement_spillover is not None:
            self._placement_spillover = _normalize_placement_spillover(placement_spillover)
        elif from_template or from_file:
            self._placement_spillover = PlacementSpillover.STRICT
        else:
            self._placement_spillover = _normalize_placement_spillover(
                self._defaults.placement_spillover
            )
        self._placement_mode = _resolve_placement_for_spillover(
            self._placement_mode,
            self._placement_spillover,
            from_template=from_template,
            from_file=from_file,
        )
        if self._placement_spillover == PlacementSpillover.SERVERLESS_THEN_CKS and self._runner_ids:
            raise ValueError(
                "placement_spillover='serverless_then_cks' cannot be combined with "
                "runner_ids: the first create attempt is serverless, which rejects "
                "runner pins. Use placement_spillover='cks_then_serverless' or omit "
                "runner_ids."
            )
        if services is not None:
            self._services = [Service(**s) if isinstance(s, dict) else s for s in services]
        elif not skip_spec_defaults and self._defaults.services is not None:
            self._services = list(self._defaults.services)
        if volumes is not None:
            self._start_kwargs["volumes"] = list(volumes)
            self._scratch_volume_names = _scratch_names_from_volumes(volumes)
        elif not skip_spec_defaults and self._defaults.volumes is not None:
            self._start_kwargs["volumes"] = list(self._defaults.volumes)
            self._scratch_volume_names = _scratch_names_from_volumes(self._defaults.volumes)
        if template_id is not None:
            self._template_id = template_id
        self._from_file = _from_file
        if image_pull_credentials is not None:
            if isinstance(image_pull_credentials, dict):
                image_pull_credentials = ImagePullCredentials(**image_pull_credentials)
            self._image_pull_credentials = image_pull_credentials
        effective_runtime_class = (
            runtime_class
            if runtime_class is not None or skip_spec_defaults
            else self._defaults.runtime_class
        )
        self._runtime_class = effective_runtime_class or None
        self._headless_services: bool | None = (
            headless_services
            if headless_services is not None or skip_spec_defaults
            else self._defaults.headless_services
        )
        self._observed_headless_services = self._headless_services
        effective_security_context = (
            security_context
            if security_context is not None or skip_spec_defaults
            else (None if using_containers else self._defaults.security_context)
        )
        self._security_context = coerce_security_context(effective_security_context)
        effective_working_dir = (
            working_dir
            if working_dir is not None or skip_spec_defaults
            else (None if using_containers else self._defaults.working_dir)
        )
        self._working_dir = effective_working_dir or None
        effective_osa = (
            object_storage_access
            if object_storage_access is not None or from_template
            else self._defaults.object_storage_access
        )
        self._object_storage_access = _coerce_object_storage_access(effective_osa)
        if using_containers:
            assert user_containers is not None
            self._start_kwargs["containers"] = list(user_containers)
        inherited_secrets: list[Secret] = (
            [] if skip_spec_defaults or using_containers else list(self._defaults.secrets or ())
        )
        merged_secrets = inherited_secrets + [
            Secret(**s) if isinstance(s, dict) else s for s in (secrets or ())
        ]
        if merged_secrets:
            self._start_kwargs["secrets"] = list(_unique_secrets_by_env_var(merged_secrets))

        self._channel: grpc.aio.Channel | None = None
        self._stub: sandbox_pb2_grpc.SandboxServiceStub | None = None
        self._auth_metadata: tuple[tuple[str, str], ...] = ()
        self._auth_metadata_resolved = False
        self._streaming_channel: grpc.aio.Channel | None = None
        self._streaming_channel_lock = asyncio.Lock()
        self._sandbox_id: str | None = None
        self._start_lock = asyncio.Lock()

        # Updated when the server reports CWSANDBOX_FILE_TOO_LARGE with
        # max_size_bytes; lets the client use the cluster's actual cap on
        # subsequent file operations.
        self._observed_file_op_cap_bytes: int | None = None
        self._streaming_fallback_warned: bool = False

        self._state: _LifecycleState = _NotStarted()

        # Shared polling task for _wait_until_running_async deduplication
        self._running_task: asyncio.Task[None] | None = None
        self._running_lock = asyncio.Lock()

        # Shared polling task for _wait_until_complete_async deduplication
        self._complete_task: asyncio.Task[SandboxStatus] | None = None
        self._complete_lock = asyncio.Lock()

        # Terminal response held by an in-flight exit-code grace re-poll.
        # The grace window defers the terminal latch, so a waiter whose
        # deadline expires mid-window latches this instead of raising a
        # spurious SandboxTimeoutError for an already-observed completion.
        self._grace_pending_response: _SandboxView | None = None

        # Shared stop task so repeated stop() calls join the same operation
        self._stop_task: asyncio.Task[None] | None = None
        self._stop_lock = asyncio.Lock()
        self._stop_owned: bool = False
        # Only the current stop task can accept callers waiting for a snapshot.
        self._stop_snapshot_scope: ResourceScope | None = None
        # Set when a caller invokes stop(missing_ok=True) on a sandbox that
        # is already draining (observe-only path). Widens the NOT_FOUND
        # retry gate in _do_poll_complete so the observe-only waiter treats
        # NOT_FOUND as a backend race (retry briefly for authoritative
        # terminal state) rather than propagating SandboxNotFoundError.
        self._missing_ok_observe: bool = False

        self._status_updated_at: datetime | None = None
        self._exposed_ports: tuple[tuple[int, str], ...] | None = None
        self._resource_limits: dict[str, str] | None = None
        self._resource_requests: dict[str, str] | None = None
        self._resource_gpu: dict[str, Any] | None = None
        self._stop_snapshots: _StopSnapshots | None = None

        # Execution statistics for metrics (protected by _exec_stats_lock)
        self._exec_stats_lock = threading.Lock()
        self._exec_count = 0
        self._exec_completed_ok = 0
        self._exec_completed_nonzero = 0
        self._exec_failures = 0

        # Startup timing for metrics
        self._start_accepted_at: float | None = None
        self._startup_recorded: bool = False

        # Get the singleton loop manager for sync/async bridging
        self._loop_manager = _LoopManager.get()

        # Session-owned handles activate from Session._register_sandbox().
        # Standalone construction (run / run_from_template / run_from_file /
        # Sandbox()) activates here, after validation succeeds and before
        # async work moves to the background loop thread.
        if _session is None:
            from cwsandbox._cleanup import _activate_cleanup_handlers

            _activate_cleanup_handlers()

    @classmethod
    def run(
        cls,
        *args: str,
        container_image: str | None = None,
        defaults: SandboxDefaults | None = None,
        auth: AuthConfig | None = None,
        request_timeout_seconds: float | None = None,
        create_retry_budget_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        tags: list[str] | None = None,
        profile_ids: list[str] | None = None,
        profile_names: list[str] | None = None,
        runner_ids: list[str] | None = None,
        resources: ResourceOptions | dict[str, Any] | None = None,
        mounted_files: list[dict[str, Any]] | None = None,
        s3_mount: dict[str, Any] | None = None,
        ports: list[dict[str, Any]] | None = None,
        network: NetworkOptions | dict[str, Any] | None = None,
        network_config_id: str | None = None,
        file_system_snapshot: FileSystemSnapshotOptions | dict[str, Any] | None = None,
        max_timeout_seconds: int | None = None,
        placement_mode: PlacementMode | str | None = None,
        placement_spillover: PlacementSpillover | str | None = None,
        services: list[Service] | tuple[Service, ...] | None = None,
        volumes: (
            list[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any]]
            | tuple[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any], ...]
            | None
        ) = None,
        template_id: str | None = None,
        image_pull_credentials: ImagePullCredentials | dict[str, Any] | None = None,
        runtime_class: str | None = None,
        headless_services: bool | None = None,
        security_context: SecurityContext | dict[str, Any] | None = None,
        working_dir: str | None = None,
        object_storage_access: ObjectStorageAccess | dict[str, Any] | None = None,
        environment_variables: dict[str, str] | None = None,
        annotations: dict[str, str] | None = None,
        secrets: Sequence[Secret | dict[str, Any]] | None = None,
        data_plane_mode: DataPlaneMode | str | None = None,
        containers: Sequence[Container | Mapping[str, Any]] | None = None,
        display_name: str | None = None,
    ) -> Sandbox:
        """Create and start a sandbox.

        Returns after the backend accepts the create request. If a share-token
        response omits its token, this also waits through bounded recovery
        (15s overall, up to 5s per replay). Does NOT wait for RUNNING status.
        Use .wait() to block until ready.
        If positional args are provided, the first is the command and the rest
        are its arguments. If no args are provided, uses a shell-trapped
        keep-alive default that responds to SIGTERM on stop.

        Args:
            *args: Optional command and arguments (e.g., "echo", "hello", "world").
                If omitted, uses default command from SandboxDefaults.
            container_image: Container image to use
            defaults: Optional SandboxDefaults to apply
            auth: Authentication mode or provider. Overrides ``defaults.auth``.
            create_retry_budget_seconds: Opt-in capacity retry budget per placement
                attempt, in seconds (default 0, disabled). Retries trusted runner
                capacity/overload rejections with backoff and the same request ID.
                Does not retry quota, auth, or ambiguous transport failures.
            request_timeout_seconds: Timeout for API requests (client-side).
                Share-token recovery replays are also capped at this value.
            poll_retry_budget_seconds: Wall-clock budget for retrying transient
                errors on the sandbox-status poll loop (default: 30s). Set to
                0 to disable retry.
            poll_rpc_timeout_seconds: Per-call timeout for poll Get RPCs
                (default: 15s). Separate from request_timeout_seconds.
            max_lifetime_seconds: Max sandbox lifetime (server-side)
            tags: Optional tags for the sandbox
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Optional CKS runner pin (incompatible with serverless
                and with ``placement_spillover='serverless_then_cks'``).
            resources: Resource configuration. Accepts ResourceOptions for separate
                requests/limits, or a flat dict for backward-compatible Guaranteed QoS.
            mounted_files: Files to mount into the sandbox at startup. Each dict
                should have ``mount_path`` (str) and ``file_content`` (bytes).
                Note: Mounted files are read-only at runtime. To modify a file,
                use ``sandbox.write_file()`` after the sandbox is running.
            s3_mount: Removed in 1.x; passing a value raises ``TypeError``.
            ports: Removed in 1.x; use ``services=[Service(...)]`` instead.
            network: ``NetworkOptions`` (or dict) with deny flags and optional
                create-time hostname grants (``egress=[EgressRule(dns_name=...)]``).
                Port exposure uses ``services=``. The backend stores it as a
                platform-managed NetworkConfig that ``update_network()`` edits.
            network_config_id: Bind an existing unbound ``NetworkConfig`` instead
                of sending ``network``. Mutually exclusive with ``network``;
                ``SandboxDefaults.network`` is not applied. Templates accept it
                as an override; ``run_from_file`` and ``@session.function`` do not.
            placement_mode: ``PlacementMode`` or string (``serverless`` / ``cks``).
            placement_spillover: ``PlacementSpillover`` or string. Default
                ``strict``. See ``Sandbox.__init__``.
            services: Typed service ports (``Service`` list/tuple).
            volumes: Scratch or registered volumes (``ScratchVolumeOptions``,
                ``RegisteredVolumeOptions``, or a ``volume_id`` dict).
            runtime_class: Optional runtime-class pin (e.g. ``"gvisor"``).
            headless_services: Give services no dedicated virtual address.
                ``service_urls`` can then change while RUNNING; re-read them
                instead of caching. See ``Sandbox.__init__``.
            security_context: In-guest privilege for the primary container.
            working_dir: Working directory for the primary container command.
            object_storage_access: Temporary object-storage credentials.
            file_system_snapshot: Convenience single-mount FSS options
                (``FileSystemSnapshotOptions`` or dict). Prefer ``volumes=`` for
                multi-volume setups.
            max_timeout_seconds: Removed in 1.x; use ``request_timeout_seconds``.
            environment_variables: Environment variables to inject into the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive config only.
            annotations: Kubernetes pod annotations for the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive metadata only.
            secrets: Secrets to inject as environment variables at create time.
                Merged with defaults (defaults first, then this list).
            data_plane_mode: Transport policy for exec, logs, and file operations.
                ``auto`` prefers direct mTLS with gateway fallback.
            containers: Multi-container spec. Mutually exclusive with
                positional command/args and with ``container_image``,
                ``resources``, ``mounted_files``, ``secrets``,
                ``image_pull_credentials``, ``environment_variables``,
                ``security_context``, and ``working_dir``. This list
                replaces those single-container fields, including the
                same names on ``SandboxDefaults``. Put secrets, env,
                and working_dir on each ``Container``.
            display_name: Optional name, unique among active sandboxes in the
                organization and reusable once the sandbox is terminal. See
                ``Sandbox.__init__`` for the naming rules. A name held by
                another active sandbox raises ``SandboxNameInUseError``.
        Returns:
            A Sandbox instance (start request sent, but may still be starting)

        Examples:
            ```python
            # Using defaults (shell-trapped keep-alive)
            sb = Sandbox.run()

            # Fire and forget style
            sb = Sandbox.run("echo", "hello")
            # sb.sandbox_id is set, but sandbox may still be starting

            # Wait for ready if needed
            sb = Sandbox.run("sleep", "infinity").wait()
            result = sb.exec(["echo", "hello"]).result()

            # Or use context manager for automatic cleanup
            with Sandbox.run("sleep", "infinity") as sb:
                result = sb.exec(["echo", "hello"]).result()

            # Name it, then find it again by name
            sb = Sandbox.run(display_name="build-worker-1")
            same = Sandbox.from_id("build-worker-1").result()
            ```
        """
        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            elif not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )

        command = args[0] if args else None
        cmd_args = list(args[1:]) if len(args) > 1 else None

        sandbox = cls(
            command=command,
            args=cmd_args,
            container_image=container_image,
            defaults=defaults,
            auth=auth,
            request_timeout_seconds=request_timeout_seconds,
            create_retry_budget_seconds=create_retry_budget_seconds,
            poll_retry_budget_seconds=poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
            max_lifetime_seconds=max_lifetime_seconds,
            tags=tags,
            profile_ids=profile_ids,
            profile_names=profile_names,
            runner_ids=runner_ids,
            resources=resources,
            mounted_files=mounted_files,
            s3_mount=s3_mount,
            ports=ports,
            network=network,
            network_config_id=network_config_id,
            file_system_snapshot=file_system_snapshot,
            max_timeout_seconds=max_timeout_seconds,
            placement_mode=placement_mode,
            placement_spillover=placement_spillover,
            services=services,
            volumes=volumes,
            template_id=template_id,
            image_pull_credentials=image_pull_credentials,
            runtime_class=runtime_class,
            headless_services=headless_services,
            security_context=security_context,
            working_dir=working_dir,
            object_storage_access=object_storage_access,
            environment_variables=environment_variables,
            annotations=annotations,
            secrets=secrets,
            data_plane_mode=data_plane_mode,
            containers=containers,
            display_name=display_name,
        )
        logger.debug("Creating sandbox with command: %s", command)
        sandbox.start().result()
        return sandbox

    @classmethod
    def run_from_template(
        cls,
        template_id: str,
        /,
        *args: str,
        command: str | None = None,
        defaults: SandboxDefaults | None = None,
        **kwargs: Any,
    ) -> Sandbox:
        """Create a sandbox from an organization template (CreateSandboxFromTemplate).

        Args:
            template_id: Organization-scoped template UUID.
            *args: Optional command args override. Honored without ``command``.
                Sparse single-container overlays still require ``container_image``.
            command: Optional command override. Requires ``container_image``
                unless ``containers=`` replaces the whole list.
            defaults: Optional SandboxDefaults.
            **kwargs: Same advanced create kwargs as ``run()``. Passing
                ``container_image`` replaces the whole template container
                (command, args, env, files, resources, name ``main``); there
                is no fetch-and-merge. ``containers=`` is a full list replace
                and does not require ``container_image``. Other container-field
                overlays (``command``, ``args``, ``environment_variables``,
                ``secrets``, ``resources``, ``mounted_files``, ``volumes``,
                ``file_system_snapshot``, ``image_pull_credentials``,
                ``security_context``, ``working_dir``) require
                ``container_image`` unless ``containers=`` replaces the list:
                the API replaces the whole container list and rejects a
                sparse patch. Session/default tags are merged and sent as a
                replace-on-presence override so ``list()``/``adopt`` can find
                the sandbox; environment variables and annotations are not
                merged (template-owned).

        Returns:
            Sandbox handle (lazy-start).
        """
        if not template_id:
            raise ValueError("template_id must not be empty")
        kwargs = dict(kwargs)
        kwargs["template_id"] = template_id
        # Do not route args-only overrides through run(*args): run() treats the
        # first positional as the command, which would replace the template
        # command with an argument value.
        if command is not None:
            return cls.run(command, *args, defaults=defaults, **kwargs)
        sandbox = cls(
            command=None,
            args=list(args) if args else None,
            defaults=defaults,
            **kwargs,
        )
        sandbox.start().result()
        return sandbox

    @classmethod
    def run_from_file(
        cls,
        contents: str | Path | bytes,
        /,
        *,
        primary_service: str | None = None,
        file_type: SandboxFileType | str = SandboxFileType.COMPOSE,
        control: SandboxControl | str = SandboxControl.UNSPECIFIED,
        image_pull_credentials: Sequence[ImagePullCredentials | dict[str, Any]] | None = None,
        image_overrides: Mapping[str, str] | None = None,
        default_resources: ResourceOptions | dict[str, Any] | None = None,
        defaults: SandboxDefaults | None = None,
        auth: AuthConfig | None = None,
        request_timeout_seconds: float | None = None,
        create_retry_budget_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        tags: list[str] | None = None,
        runner_ids: list[str] | None = None,
        network: NetworkOptions | dict[str, Any] | None = None,
        placement_mode: PlacementMode | str | None = None,
        placement_spillover: PlacementSpillover | str | None = None,
        object_storage_access: ObjectStorageAccess | dict[str, Any] | None = None,
        annotations: dict[str, str] | None = None,
        request_id: str | None = None,
        data_plane_mode: DataPlaneMode | str | None = None,
        display_name: str | None = None,
        **kwargs: Any,
    ) -> Sandbox:
        """Create a sandbox from an uploaded file (CreateSandboxFromFile).

        v1 Compose only, pull-only images. Reads ``contents`` as raw bytes and
        does not normalize YAML: the same ``request_id`` with different bytes
        (including whitespace-only edits) is ``CWSANDBOX_REQUEST_ID_CONFLICT``.
        Returns immediately once the backend accepts; reuse ``wait()`` for
        RUNNING. Do not wait for ``PREPARING``.

        GetSandbox returns the translated spec, not the source file. A leftover
        Compose ``build:`` is ``CWSANDBOX_NOT_IMPLEMENTED``. Skip-build by
        setting ``image:`` in the YAML or ``image_overrides``.

        With ``control=SandboxControl.CONTAINER_ENGINE``, the file runs as
        written under Docker Compose in a container named ``cws-engine``.
        ``wait()`` returns once ``docker compose up --wait`` succeeds. Exec,
        shell, logs, and file calls all reach ``cws-engine``; manage services
        with ``exec(["docker", "compose", ...])``. Engine startup can take
        longer than the default ``request_timeout_seconds``, so pass explicit
        ``wait(timeout=...)`` and ``exec(..., timeout_seconds=...)`` values.

        Args:
            contents: Compose file path (``str`` / ``Path``) or raw YAML bytes.
                A ``str`` is always opened as a path; pass Compose text as
                ``bytes`` (``.encode("utf-8")``). Cap is 256 KiB. Bytes are
                sent as-is.
            primary_service: Compose service that is the sandbox primary.
                Required unless ``control`` is ``CONTAINER_ENGINE``, where the
                backend rejects it.
            file_type: Document type. Defaults to ``compose``.
            control: Who controls the containers. Defaults to the platform.
                ``CONTAINER_ENGINE`` runs the file under Docker Compose.
            image_pull_credentials: Registry credentials for image pulls, one
                per registry, as a list of ``ImagePullCredentials`` or dicts.
            image_overrides: Per-service pullable image refs. Keys must be
                services in ``contents``.
            default_resources: CPU/memory copied onto each service that omitted
                ``deploy.resources``. Per container, not a project budget.
                GPU is rejected locally (Gateway also rejects it).
            defaults: Optional ``SandboxDefaults``. Tags, network,
                ``placement_mode``, ``runner_ids``, annotations, object-storage
                access, and max lifetime are inherited. Container/volume/
                service defaults are not. Non-strict ``placement_spillover``
                on defaults is ignored (from-file is always strict). An
                explicit non-strict keyword argument raises.
            request_id: Optional idempotency token. Auto-generated when omitted.
            display_name: Optional sandbox name. Same rules as ``run()``.
            **kwargs: Rejected. This RPC does not accept volumes, published
                services, ``runtime_class``, ``headless_services``,
                ``network_ids``, or ``build_contexts``.

        Returns:
            Sandbox handle (create accepted; may still be starting).
        """
        if kwargs:
            bad = ", ".join(sorted(kwargs))
            extra = sorted(set(kwargs) & _FROM_FILE_UNSUPPORTED_KWARGS)
            if extra:
                raise TypeError(
                    "CreateSandboxFromFile does not accept "
                    + ", ".join(extra)
                    + "; use Sandbox.run() for volumes, published services, "
                    "runtime_class, and headless_services"
                )
            raise TypeError(f"run_from_file() got unexpected keyword argument(s): {bad}")

        control = _coerce_sandbox_control(control)
        if not primary_service and control != SandboxControl.CONTAINER_ENGINE:
            raise ValueError("primary_service is required unless control is CONTAINER_ENGINE")
        pull_credentials = _coerce_from_file_pull_credentials(image_pull_credentials)

        file_type = _coerce_sandbox_file_type(file_type)
        raw = _read_from_file_contents(contents)
        if len(raw) > _CREATE_FROM_FILE_CONTENTS_MAX_BYTES:
            raise ValueError(
                f"contents exceeds {_CREATE_FROM_FILE_CONTENTS_MAX_BYTES} bytes "
                f"(got {len(raw)}). Gateway cap is 256 KiB raw YAML."
            )

        resources_opt = normalize_resources(default_resources)
        if resources_opt is not None and resources_opt.gpu:
            raise ValueError("default_resources must not set GPU")

        overrides = dict(image_overrides) if image_overrides else {}
        sandbox = cls(
            defaults=defaults,
            auth=auth,
            request_timeout_seconds=request_timeout_seconds,
            create_retry_budget_seconds=create_retry_budget_seconds,
            poll_retry_budget_seconds=poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
            max_lifetime_seconds=max_lifetime_seconds,
            tags=tags,
            runner_ids=runner_ids,
            network=network,
            placement_mode=placement_mode,
            placement_spillover=placement_spillover,
            object_storage_access=object_storage_access,
            annotations=annotations,
            data_plane_mode=data_plane_mode,
            display_name=display_name,
            _from_file=_FromFileCreate(
                contents=raw,
                file_type=file_type,
                primary_service=primary_service,
                image_overrides=overrides,
                default_resources=resources_opt,
                control=control,
                image_pull_credentials=pull_credentials,
            ),
        )
        if request_id:
            sandbox._create_request_id = request_id
        sandbox.start().result()
        return sandbox

    @classmethod
    def session(
        cls,
        defaults: SandboxDefaults | Mapping[str, Any] | None = None,
        *,
        auth: AuthConfig | None = None,
    ) -> Session:
        """Create a session for managing multiple sandboxes.

        Sessions provide:
        - Shared configuration via defaults
        - Automatic cleanup of orphaned sandboxes
        - Function execution via @session.function() decorator

        Args:
            defaults: Optional defaults to apply to sandboxes created via session
            auth: Authentication strategy, resolved headers, or provider. Overrides
                ``defaults.auth`` when provided.

        Returns:
            A Session instance

        Examples:
            ```python
            session = Sandbox.session(defaults)
            sb = session.create(command="sleep", args=["infinity"])

            @session.function()
            def compute(x, y):
                return x + y

            await session.close()
            ```
        """
        from cwsandbox._session import Session

        return Session(defaults, auth=auth)

    @classmethod
    def _from_sandbox_info(
        cls,
        info: _SandboxInfoLike,
        *,
        base_url: str,
        timeout_seconds: float,
        poll_retry_budget_seconds: float = DEFAULT_POLL_RETRY_BUDGET_SECONDS,
        poll_rpc_timeout_seconds: float = DEFAULT_POLL_RPC_TIMEOUT_SECONDS,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        auth: AuthConfig | None = None,
        auth_metadata: tuple[tuple[str, str], ...] | None = None,
    ) -> Sandbox:
        """Create a Sandbox instance from a protobuf sandbox info response."""
        info = _as_sandbox_view(info)
        sandbox = cls.__new__(cls)
        sandbox._sandbox_id = str(info.sandbox_id)
        sandbox._status_updated_at = datetime.now(UTC)
        sandbox._base_url = base_url
        sandbox._request_timeout_seconds = timeout_seconds
        sandbox._create_retry_budget_seconds = 0.0
        sandbox._poll_retry_budget_seconds = poll_retry_budget_seconds
        sandbox._poll_rpc_timeout_seconds = poll_rpc_timeout_seconds
        _validate_poll_config(
            sandbox._poll_retry_budget_seconds,
            sandbox._poll_rpc_timeout_seconds,
        )
        # Not applicable for discovered sandboxes
        sandbox._command = None
        sandbox._args = None
        sandbox._container_image = None
        sandbox._tags = None
        sandbox._observed_tags = ()
        sandbox._display_name = None
        sandbox._created_at = None
        sandbox._max_lifetime_seconds = None
        sandbox._runner_ids = None
        sandbox._environment_variables = {}
        sandbox._annotations = {}
        sandbox._channel = None
        sandbox._stub = None
        sandbox._auth = auth
        sandbox._auth_metadata = auth_metadata or ()
        sandbox._auth_metadata_resolved = auth_metadata is not None
        sandbox._streaming_channel = None
        sandbox._streaming_channel_lock = asyncio.Lock()
        sandbox._data_plane_mode = (
            DataPlaneMode(data_plane_mode.lower())
            if isinstance(data_plane_mode, str)
            else data_plane_mode
        )
        sandbox._direct_data_plane = DirectDataPlaneClient()
        sandbox._observed_file_op_cap_bytes = None
        sandbox._streaming_fallback_warned = False
        sandbox._session = None
        sandbox._defaults = SandboxDefaults(auth=auth)
        sandbox._start_kwargs = {}
        sandbox._create_request_id = None
        sandbox._placement_mode = None
        sandbox._placement_spillover = PlacementSpillover.STRICT
        sandbox._services = None
        sandbox._template_id = None
        sandbox._from_file = None
        sandbox._image_pull_credentials = None
        sandbox._runtime_class = None
        sandbox._headless_services = None
        sandbox._observed_headless_services = None
        sandbox._security_context = None
        sandbox._working_dir = None
        sandbox._object_storage_access = None
        sandbox._effective_runtime_class = None
        sandbox._control = None
        sandbox._attached_volume_ids = ()
        sandbox._effective_egress = ()
        sandbox._effective_ingress = ()
        sandbox._effective_dns_egress = None
        sandbox._requested_network_config_id = None
        sandbox._network_config_id = None
        sandbox._scratch_volume_names = (
            tuple(
                volume.name
                for volume in info._sandbox.spec.volumes
                if _volume_source_is_scratch(volume)
            )
            if isinstance(info, _SandboxView)
            else ()
        )
        sandbox._service_urls = ()
        sandbox._service_endpoints = ()
        sandbox._service_addresses = ()
        sandbox._endpoint_share_token = None
        sandbox._endpoint_share_token_replay_pending = False
        sandbox._endpoint_share_token_recovery_task = None
        sandbox._endpoint_share_token_recovery_lock = asyncio.Lock()
        sandbox._accepted_create_request_bytes = None
        sandbox._accepted_create_rpc = None
        sandbox._dns_egress_names = ()
        sandbox._stop_snapshots = None
        sandbox._spec_containers = ()
        sandbox._container_statuses = ()
        sandbox._status_reason = None
        sandbox._observed_file_op_cap_bytes = None
        sandbox._streaming_fallback_warned = False
        sandbox._start_lock = asyncio.Lock()
        sandbox._running_task = None
        sandbox._running_lock = asyncio.Lock()
        sandbox._complete_task = None
        sandbox._complete_lock = asyncio.Lock()
        sandbox._grace_pending_response = None
        sandbox._stop_task = None
        sandbox._stop_snapshot_scope = None
        sandbox._stop_lock = asyncio.Lock()
        sandbox._stop_owned = False
        sandbox._missing_ok_observe = False
        sandbox._loop_manager = _LoopManager.get()
        sandbox._exposed_ports = None
        sandbox._resource_limits = None
        sandbox._resource_requests = None
        sandbox._resource_gpu = None
        # Exec stats (protected by _exec_stats_lock)
        sandbox._exec_stats_lock = threading.Lock()
        sandbox._exec_count = 0
        sandbox._exec_completed_ok = 0
        sandbox._exec_completed_nonzero = 0
        sandbox._exec_failures = 0
        sandbox._start_accepted_at = None
        sandbox._startup_recorded = True

        status = SandboxStatus.from_proto(info.sandbox_status)
        started_at = (
            info.started_at_time.ToDatetime()
            if hasattr(info, "started_at_time") and info.started_at_time
            else None
        )
        sandbox._state = _lifecycle_state_from_info(
            sandbox_id=str(info.sandbox_id),
            status=status,
            runner_id=getattr(info, "runner_id", None) or None,
            runner_group_id=getattr(info, "runner_group_id", None) or None,
            started_at=started_at,
        )
        if isinstance(info, _SandboxView):
            sandbox._apply_status_echo(info)
        return sandbox

    @classmethod
    def list(
        cls,
        *,
        tags: list[str] | None = None,
        status: str | None = None,
        profile_ids: list[str] | None = None,
        profile_names: list[str] | None = None,
        runner_ids: list[str] | None = None,
        show_terminated: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> OperationRef[builtins.list[Sandbox]]:
        """List existing sandboxes with optional filters.

        Returns OperationRef that resolves to Sandbox instances usable for
        operations like exec(), stop(), get_status(), read_file(), write_file().

        By default, only active (non-terminal) sandboxes are returned.
        Set ``show_terminated=True`` to widen the search to include terminal
        sandboxes (completed, failed, terminated).
        A terminal status filter (e.g. ``status="completed"``) also widens
        the search automatically.

        Follows every page before resolving. Use ``list_page()`` to fetch one
        page at a time.

        Args:
            tags: Filter by tags (sandboxes must have ALL specified tags)
            status: Filter by status ("running", "completed", "failed", etc.)
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Filter by runner IDs
            volume_ids: Filter to sandboxes attached to these registered Volume IDs
            show_terminated: If True, include terminal sandboxes (completed,
                failed, terminated). Defaults to False.
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default)
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s)
            poll_retry_budget_seconds: Wall-clock budget for retrying transient
                errors on the sandbox-status poll loop (default: 30s). Set to 0
                to disable retry. Applied to returned Sandbox instances.
            poll_rpc_timeout_seconds: Per-call timeout for poll Get RPCs
                (default: 15s). Separate from ``timeout_seconds``. Applied to
                returned Sandbox instances.
            data_plane_mode: Transport policy applied to returned sandboxes.

        Returns:
            OperationRef[list[Sandbox]]: Use .result() to block for results,
            or await directly in async contexts.

        Examples:
            ```python
            # Sync usage - active sandboxes only (default)
            sandboxes = Sandbox.list(tags=["my-batch-job"]).result()
            for sb in sandboxes:
                print(f"{sb.sandbox_id}: {sb.status}")
                sb.stop().result()

            # Include stopped sandboxes
            all_sandboxes = Sandbox.list(
                tags=["my-batch-job"], show_terminated=True
            ).result()

            # Async usage
            sandboxes = await Sandbox.list(status="running")
            for sb in sandboxes:
                result = await sb.exec(["echo", "hello"])
            ```
        """
        future = _LoopManager.get().run_async(
            cls._list_async(
                tags=tags,
                status=status,
                profile_ids=profile_ids,
                profile_names=profile_names,
                runner_ids=runner_ids,
                show_terminated=show_terminated,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
                poll_retry_budget_seconds=poll_retry_budget_seconds,
                poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
                data_plane_mode=data_plane_mode,
                volume_ids=volume_ids,
            )
        )
        return OperationRef(future)

    @classmethod
    def list_page(
        cls,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> OperationRef[SandboxPage]:
        """Fetch one page of existing sandboxes.

        Makes a single ListSandboxes call, unlike ``list()``, which follows
        every page. Use it to walk large result sets without holding them in
        memory. Filters match ``list()`` and are all applied by the server.
        Keep the same filters for every page of one walk.

        Args:
            page_size: Maximum sandboxes on the page. ``None`` uses the
                server default. The server may return fewer.
            page_token: ``next_page_token`` from the previous page. ``None``
                or ``""`` fetches the first page.
            tags: Filter by tags (sandboxes must have ALL specified tags)
            status: Filter by status ("running", "completed", "failed", etc.)
            runner_ids: Filter by runner IDs
            volume_ids: Filter to sandboxes attached to these registered Volume IDs
            show_terminated: If True, include terminal sandboxes (completed,
                failed, terminated). Defaults to False.
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default)
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s)
            poll_retry_budget_seconds: Applied to returned Sandbox instances,
                as in ``list()``.
            poll_rpc_timeout_seconds: Applied to returned Sandbox instances,
                as in ``list()``.
            data_plane_mode: Transport policy applied to returned sandboxes.

        Returns:
            OperationRef[SandboxPage]: Resolves to the page's sandboxes and
            the token for the next page (``None`` on the last page).

        Raises:
            ValueError: If ``page_size`` is not a positive integer.

        Examples:
            ```python
            token = None
            while True:
                page = Sandbox.list_page(
                    tags=["my-batch-job"], page_size=100, page_token=token
                ).result()
                for sb in page.sandboxes:
                    print(sb.sandbox_id)
                token = page.next_page_token
                if token is None:
                    break
            ```
        """
        future = _LoopManager.get().run_async(
            cls._list_page_async(
                page_size=page_size,
                page_token=page_token,
                tags=tags,
                status=status,
                runner_ids=runner_ids,
                show_terminated=show_terminated,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
                poll_retry_budget_seconds=poll_retry_budget_seconds,
                poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
                data_plane_mode=data_plane_mode,
                volume_ids=volume_ids,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _list_async(
        cls,
        *,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        profile_ids: builtins.list[str] | None = None,
        profile_names: builtins.list[str] | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> builtins.list[Sandbox]:
        """Internal async: List existing sandboxes with optional filters."""
        page = await cls._list_sandboxes_rpc(
            all_pages=True,
            tags=tags,
            status=status,
            profile_ids=profile_ids,
            profile_names=profile_names,
            runner_ids=runner_ids,
            show_terminated=show_terminated,
            base_url=base_url,
            auth=auth,
            timeout_seconds=timeout_seconds,
            poll_retry_budget_seconds=poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
            data_plane_mode=data_plane_mode,
            volume_ids=volume_ids,
        )
        return page.sandboxes

    @classmethod
    async def _list_page_async(
        cls,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> SandboxPage:
        """Internal async: Fetch one page of sandboxes."""
        if page_size is not None and (
            not isinstance(page_size, int) or isinstance(page_size, bool) or page_size < 1
        ):
            raise ValueError(f"page_size must be a positive integer, got {page_size!r}")
        return await cls._list_sandboxes_rpc(
            all_pages=False,
            page_size=page_size,
            page_token=page_token,
            tags=tags,
            status=status,
            runner_ids=runner_ids,
            show_terminated=show_terminated,
            base_url=base_url,
            auth=auth,
            timeout_seconds=timeout_seconds,
            poll_retry_budget_seconds=poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
            data_plane_mode=data_plane_mode,
            volume_ids=volume_ids,
        )

    @classmethod
    async def _list_sandboxes_rpc(
        cls,
        *,
        all_pages: bool,
        page_size: int | None = None,
        page_token: str | None = None,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        profile_ids: builtins.list[str] | None = None,
        profile_names: builtins.list[str] | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> SandboxPage:
        """Run ListSandboxes once, or across every page when ``all_pages``."""
        normalized_tags = _normalize_tags(tags)
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        effective_poll_retry_budget = (
            poll_retry_budget_seconds
            if poll_retry_budget_seconds is not None
            else DEFAULT_POLL_RETRY_BUDGET_SECONDS
        )
        effective_poll_rpc_timeout = (
            poll_rpc_timeout_seconds
            if poll_rpc_timeout_seconds is not None
            else DEFAULT_POLL_RPC_TIMEOUT_SECONDS
        )
        _validate_poll_config(effective_poll_retry_budget, effective_poll_rpc_timeout)

        status_enum = None
        if status is not None:
            status_enum = SandboxStatus(status)

        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)

        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]

        try:
            request_kwargs: dict[str, Any] = {}
            if normalized_tags:
                request_kwargs["tags"] = list(normalized_tags)
            if status_enum:
                request_kwargs["state"] = status_enum.to_proto()
            if profile_ids is not None or profile_names is not None:
                raise TypeError("profile_ids/profile_names were removed in cwsandbox 1.x")
            if runner_ids is not None:
                request_kwargs["runner_ids"] = runner_ids
            if volume_ids:
                request_kwargs["volume_ids"] = list(volume_ids)

            if show_terminated:
                request_kwargs["show_terminated"] = True
            if page_size is not None:
                request_kwargs["page_size"] = page_size
            if page_token:
                request_kwargs["page_token"] = page_token
            request = sandbox_pb2.ListSandboxesRequest(**request_kwargs)
            next_page_token: str | None = None
            try:
                if all_pages:
                    sandbox_infos = await paginate_async(
                        stub.ListSandboxes,
                        request,
                        "sandboxes",
                        auth_metadata,
                        timeout,
                        operation="List sandboxes",
                    )
                else:
                    response = await stub.ListSandboxes(
                        request, metadata=auth_metadata, timeout=timeout
                    )
                    sandbox_infos = list(response.sandboxes)
                    next_page_token = response.next_page_token or None
            except grpc.RpcError as e:
                raise _translate_rpc_error(e, operation="List sandboxes") from e

            sandboxes = [
                cls._from_sandbox_info(
                    _as_sandbox_view(sb),
                    base_url=effective_base_url,
                    timeout_seconds=timeout,
                    poll_retry_budget_seconds=effective_poll_retry_budget,
                    poll_rpc_timeout_seconds=effective_poll_rpc_timeout,
                    data_plane_mode=data_plane_mode,
                    auth=auth,
                    auth_metadata=auth_metadata,
                )
                for sb in sandbox_infos
            ]
            return SandboxPage(sandboxes=sandboxes, next_page_token=next_page_token)
        finally:
            await channel.close(grace=None)

    @classmethod
    def from_id(
        cls,
        sandbox_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
    ) -> OperationRef[Sandbox]:
        """Attach to an existing sandbox by ID or display name.

        Creates a Sandbox instance connected to an existing sandbox,
        allowing operations like exec(), stop(), get_status(), etc.

        A display name resolves active sandboxes only; look up a terminal
        sandbox by its ID. The returned handle uses the resolved
        ``sandbox_id`` for every later call, so it keeps pointing at the same
        sandbox even if the name is later reused.

        Args:
            sandbox_id: The ID or display name of the existing sandbox
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default)
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s)
            poll_retry_budget_seconds: Wall-clock budget for retrying transient
                errors on the sandbox-status poll loop (default: 30s). Set to 0
                to disable retry. Applied to the returned Sandbox instance.
            poll_rpc_timeout_seconds: Per-call timeout for poll Get RPCs
                (default: 15s). Separate from ``timeout_seconds``. Applied to
                the returned Sandbox instance.
            data_plane_mode: Transport policy applied to the returned sandbox.

        Returns:
            OperationRef[Sandbox]: Use .result() to block for the Sandbox instance,
            or await directly in async contexts.

        Raises:
            SandboxNotFoundError: If sandbox doesn't exist

        Examples:
            ```python
            # Sync usage
            sb = Sandbox.from_id("sandbox-abc123").result()
            result = sb.exec(["python", "-c", "print('hello')"]).result()
            sb.stop().result()

            # Async usage
            sb = await Sandbox.from_id("sandbox-abc123")
            result = await sb.exec(["python", "-c", "print('hello')"])

            # Look up an active sandbox by display name
            sb = Sandbox.from_id("build-worker-1").result()
            print(sb.sandbox_id)  # the UUID, used for later calls
            ```
        """
        future = _LoopManager.get().run_async(
            cls._from_id_async(
                sandbox_id,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
                poll_retry_budget_seconds=poll_retry_budget_seconds,
                poll_rpc_timeout_seconds=poll_rpc_timeout_seconds,
                data_plane_mode=data_plane_mode,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _from_id_async(
        cls,
        sandbox_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        poll_retry_budget_seconds: float | None = None,
        poll_rpc_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO,
    ) -> Sandbox:
        """Internal async: Attach to an existing sandbox by ID."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        effective_poll_retry_budget = (
            poll_retry_budget_seconds
            if poll_retry_budget_seconds is not None
            else DEFAULT_POLL_RETRY_BUDGET_SECONDS
        )
        effective_poll_rpc_timeout = (
            poll_rpc_timeout_seconds
            if poll_rpc_timeout_seconds is not None
            else DEFAULT_POLL_RPC_TIMEOUT_SECONDS
        )
        _validate_poll_config(effective_poll_retry_budget, effective_poll_rpc_timeout)

        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)

        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]

        try:
            request = sandbox_pb2.GetSandboxRequest(sandbox_id=sandbox_id)
            try:
                response = _as_sandbox_view(
                    await stub.GetSandbox(request, timeout=timeout, metadata=auth_metadata),
                    sandbox_id=sandbox_id,
                )
            except grpc.RpcError as e:
                raise _translate_rpc_error(e, sandbox_id=sandbox_id, operation="Get sandbox") from e

            return cls._from_sandbox_info(
                response,
                base_url=effective_base_url,
                timeout_seconds=timeout,
                poll_retry_budget_seconds=effective_poll_retry_budget,
                poll_rpc_timeout_seconds=effective_poll_rpc_timeout,
                data_plane_mode=data_plane_mode,
                auth=auth,
                auth_metadata=auth_metadata,
            )
        finally:
            await channel.close(grace=None)

    @classmethod
    def delete(
        cls,
        sandbox_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        missing_ok: bool = False,
    ) -> OperationRef[None]:
        """Delete a sandbox by ID without creating a Sandbox instance.

        This is a convenience method for cleanup scenarios where you
        don't need to perform other operations on the sandbox.

        When the server returns ``UNAVAILABLE`` with a ``RetryInfo`` delay,
        the delete is retried (up to 3 attempts, within ``timeout_seconds``);
        a not-found answer on a retry counts as deleted.

        Args:
            sandbox_id: The sandbox ID to delete
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default)
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s)
            missing_ok: If True, suppress SandboxNotFoundError when sandbox
                doesn't exist.
        Returns:
            OperationRef[None]: Use .result() to block until complete.
            Raises SandboxNotFoundError if not found (unless missing_ok=True),
            SandboxError if deletion failed.

        Raises:
            SandboxNotFoundError: If sandbox doesn't exist and missing_ok=False
            SandboxError: If deletion failed for other reasons

        Examples:
            ```python
            # Sync usage
            Sandbox.delete("sandbox-abc123").result()

            # Ignore if already deleted
            Sandbox.delete("sandbox-abc123", missing_ok=True).result()

            # Async usage
            await Sandbox.delete("sandbox-abc123")
            ```
        """
        future = _LoopManager.get().run_async(
            cls._delete_async(
                sandbox_id,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
                missing_ok=missing_ok,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _delete_async(
        cls,
        sandbox_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        missing_ok: bool = False,
    ) -> None:
        """Internal async: Delete a sandbox by ID."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )

        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)

        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]

        try:
            request = sandbox_pb2.DeleteSandboxRequest(sandbox_id=sandbox_id)
            attempts = 0

            async def _attempt(rpc_timeout: float) -> None:
                nonlocal attempts
                attempts += 1
                await stub.DeleteSandbox(request, timeout=rpc_timeout, metadata=auth_metadata)

            try:
                await _retry_transient_unavailable(
                    _attempt,
                    timeout=timeout,
                    operation="Delete sandbox",
                )
            except grpc.RpcError as e:
                parsed = parse_error_info(e)
                # NOT_FOUND after a transient failure means an earlier attempt
                # likely committed before its response was lost; the sandbox
                # is gone either way, which is what the caller asked for.
                if (missing_ok or attempts > 1) and is_not_found(
                    e, parsed, CWSANDBOX_SANDBOX_NOT_FOUND
                ):
                    return
                raise _translate_rpc_error(
                    e, sandbox_id=sandbox_id, operation="Delete sandbox"
                ) from e
        finally:
            await channel.close(grace=None)

    @classmethod
    def purge(
        cls,
        tags: builtins.list[str] | tuple[str, ...] | None = None,
        *,
        purge_all: bool = False,
        dry_run: bool = False,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationRef[PurgeResult]:
        """Stop every active sandbox that matches, in one server call.

        Pass exactly one selector: non-empty ``tags`` (a sandbox must carry
        all of them) or ``purge_all=True``. Passing neither or both raises
        ``ValueError`` before any request is sent.

        Scope matches ``Sandbox.list()``: active sandboxes in the caller's
        organization, limited to the caller's own sandboxes unless the
        caller has the ``sandbox_admin`` permission, which extends it to
        every user's sandboxes in the organization. Terminal sandboxes never
        match, and sandboxes that are already stopping are skipped and not
        counted.

        The call returns once the server has asked each matched sandbox to
        stop; each then passes through TERMINATING as with ``stop()``.
        Stopping is best effort, and sandboxes that could not be stopped are
        listed in the result. The SDK never retries a purge. If the call
        raises, some sandboxes may already be stopping and there is no
        partial result; calling again with the same selector picks up the
        rest.

        Warning:
            ``purge_all=True`` stops every active sandbox in scope. For a
            ``sandbox_admin`` caller that includes other people's sandboxes.
            Prefer tags unique to your workload, and run with
            ``dry_run=True`` first.

        Args:
            tags: Purge sandboxes that carry all of these tags. Required
                unless ``purge_all=True``.
            purge_all: Purge every active sandbox in scope. Must be the bool
                ``True`` and cannot be combined with ``tags``.
            dry_run: Count the sandboxes that would be purged and stop
                nothing. The count is a point-in-time estimate.
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default)
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s)

        Returns:
            OperationRef[PurgeResult]: Use .result() to block for the result,
            or await directly in async contexts.

        Raises:
            ValueError: If neither or both of ``tags`` and ``purge_all=True``
                are given.
            TypeError: If ``tags`` is a bare string or holds non-strings, or
                ``purge_all`` or ``dry_run`` is not a bool.

        Examples:
            ```python
            # Preview, then stop
            preview = Sandbox.purge(["my-batch-job"], dry_run=True).result()
            print(f"Would stop {preview.purge_count} sandboxes")
            result = Sandbox.purge(["my-batch-job"]).result()
            if result.retryable_failed_sandbox_ids:
                result = Sandbox.purge(["my-batch-job"]).result()

            # Async usage
            result = await Sandbox.purge(["my-batch-job"])
            ```
        """
        normalized_tags = _normalize_tags(tags)
        if not isinstance(purge_all, bool):
            raise TypeError("purge_all must be a bool")
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be a bool")
        if purge_all and normalized_tags:
            raise ValueError("purge() takes tags or purge_all=True, not both")
        if not purge_all and not normalized_tags:
            raise ValueError(
                "purge() needs non-empty tags, or purge_all=True to purge every "
                "active sandbox in scope"
            )
        future = _LoopManager.get().run_async(
            cls._purge_async(
                normalized_tags,
                purge_all=purge_all,
                dry_run=dry_run,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _purge_async(
        cls,
        tags: tuple[str, ...],
        *,
        purge_all: bool,
        dry_run: bool,
        base_url: str | None,
        auth: AuthConfig | None,
        timeout_seconds: float | None,
    ) -> PurgeResult:
        """Internal async: one PurgeSandboxes call, never retried."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )

        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)

        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]

        try:
            # request_id is reserved: the server rejects any non-empty value.
            request = sandbox_pb2.PurgeSandboxesRequest(
                tags=list(tags), dry_run=dry_run, purge_all=purge_all
            )
            try:
                response = await stub.PurgeSandboxes(
                    request, timeout=timeout, metadata=auth_metadata
                )
            except grpc.RpcError as e:
                raise _translate_rpc_error(e, operation="Purge sandboxes") from e
            return PurgeResult(
                purge_count=response.purge_count,
                failed_sandbox_ids=tuple(response.failed_sandbox_ids),
                retryable_failed_sandbox_ids=tuple(response.retryable_failed_sandbox_ids),
            )
        finally:
            await channel.close(grace=None)

    @classmethod
    def get_snapshot(
        cls,
        file_system_snapshot_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationRef[FileSystemSnapshot]:
        """Fetch a file-system snapshot (FSS) record by ID.

        A snapshot outside your visibility returns the same error as a
        missing snapshot.

        Args:
            file_system_snapshot_id: The snapshot ID to fetch.
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default).
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s).

        Returns:
            OperationRef[FileSystemSnapshot]: Use .result() to block or await.
            Raises SnapshotNotFoundError if the snapshot does not exist.

        Examples:
            ```python
            snap = Sandbox.get_snapshot("fss-abc123").result()
            print(snap.status, snap.size_bytes)
            ```
        """
        future = _LoopManager.get().run_async(
            cls._get_snapshot_async(
                file_system_snapshot_id,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _get_snapshot_async(
        cls,
        file_system_snapshot_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> FileSystemSnapshot:
        """Internal async: fetch a snapshot record by ID."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)
        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        try:
            return await _retry_transient_rpc(
                lambda: _get_snapshot_via_stub(
                    stub,
                    file_system_snapshot_id,
                    auth_metadata=auth_metadata,
                    timeout=timeout,
                ),
                budget_seconds=DEFAULT_FSS_RETRY_BUDGET_SECONDS,
                operation="Get file-system snapshot",
            )
        finally:
            await channel.close(grace=None)

    @classmethod
    def list_snapshots(
        cls,
        *,
        source_sandbox_id: str | None = None,
        status: FileSystemSnapshotStatus | str | None = None,
        scope: ResourceScope | str | None = None,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationRef[builtins.list[FileSystemSnapshot]]:
        """List all file-system snapshots visible to the caller.

        The SDK sends source and scope filters on every page, then checks
        them against the returned records. It also filters by ``status``
        locally.

        Args:
            source_sandbox_id: If set, only snapshots captured from this sandbox.
            scope: Filter by ``ResourceScope.USER`` or ``ResourceScope.TENANT_ORG``.
                Omit to include all visible scopes.
            status: If set, only snapshots in this status (FileSystemSnapshotStatus
                or its string value).
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default).
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s).

        Returns:
            OperationRef[list[FileSystemSnapshot]]: Use .result() to block or await.

        Examples:
            ```python
            # All ready snapshots from a given sandbox
            snaps = Sandbox.list_snapshots(
                source_sandbox_id=sb.sandbox_id,
                status=FileSystemSnapshotStatus.READY,
            ).result()
            ```
        """
        future = _LoopManager.get().run_async(
            cls._list_snapshots_async(
                source_sandbox_id=source_sandbox_id,
                scope=scope,
                status=status,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _list_snapshots_async(
        cls,
        *,
        source_sandbox_id: str | None = None,
        status: FileSystemSnapshotStatus | str | None = None,
        scope: ResourceScope | str | None = None,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> builtins.list[FileSystemSnapshot]:
        """Internal async: list snapshots, filtering by source and scope on the server."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        status_filter = FileSystemSnapshotStatus(status) if status is not None else None
        scope_filter = ResourceScope(scope) if scope is not None else ResourceScope.UNSPECIFIED
        proto_scope = _scope_to_proto(scope_filter)

        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)
        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        try:

            async def _attempt() -> builtins.list[Any]:
                # Build the request inside the attempt: paginate_async mutates
                # page_token in place, so a retry must start from a fresh
                # request (page 1) rather than resuming from the last token.
                # Page tokens are bound to both source_sandbox_id and scope.
                request = sandbox_pb2.ListFileSystemSnapshotsRequest(
                    source_sandbox_id=source_sandbox_id or "",
                    scope=proto_scope,
                )
                try:
                    return await paginate_async(
                        stub.ListFileSystemSnapshots,
                        request,
                        "file_system_snapshots",
                        auth_metadata,
                        timeout,
                        operation="List file-system snapshots",
                    )
                except grpc.RpcError as e:
                    raise _translate_rpc_error(e, operation="List file-system snapshots") from e

            protos = await _retry_transient_rpc(
                _attempt,
                budget_seconds=DEFAULT_FSS_RETRY_BUDGET_SECONDS,
                operation="List file-system snapshots",
            )

            snapshots = [_snapshot_from_proto(p) for p in protos]
        finally:
            await channel.close(grace=None)

        # Older gateways may ignore request filters or omit scope.
        if source_sandbox_id is not None:
            snapshots = [s for s in snapshots if s.source_sandbox_id == source_sandbox_id]
        if scope_filter != ResourceScope.UNSPECIFIED:
            snapshots = [s for s in snapshots if s.scope == scope_filter]
        if status_filter is not None:
            snapshots = [s for s in snapshots if s.status == status_filter]
        return snapshots

    @classmethod
    def delete_snapshot(
        cls,
        file_system_snapshot_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        missing_ok: bool = False,
    ) -> OperationRef[None]:
        """Delete a file-system snapshot (FSS) by ID.

        Deleting a snapshot does not affect sandboxes already restored from it.

        Args:
            file_system_snapshot_id: The snapshot ID to delete.
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default).
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s).
            missing_ok: If True, suppress SnapshotNotFoundError when the snapshot
                doesn't exist (already deleted).

        Returns:
            OperationRef[None]: Use .result() to block or await.
            Raises SnapshotNotFoundError if not found (unless missing_ok=True).

        Examples:
            ```python
            Sandbox.delete_snapshot("fss-abc123").result()
            Sandbox.delete_snapshot("fss-abc123", missing_ok=True).result()
            ```
        """
        future = _LoopManager.get().run_async(
            cls._delete_snapshot_async(
                file_system_snapshot_id,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
                missing_ok=missing_ok,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _delete_snapshot_async(
        cls,
        file_system_snapshot_id: str,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
        missing_ok: bool = False,
    ) -> None:
        """Internal async: delete a snapshot by ID."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)
        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        try:
            request = sandbox_pb2.DeleteFileSystemSnapshotRequest(
                file_system_snapshot_id=file_system_snapshot_id
            )
            attempts = {"n": 0}

            async def _attempt() -> None:
                attempts["n"] += 1
                try:
                    await stub.DeleteFileSystemSnapshot(
                        request, timeout=timeout, metadata=auth_metadata
                    )
                except grpc.RpcError as e:
                    parsed = parse_error_info(e)
                    # NOT_FOUND is success when missing_ok, or on a retry: an
                    # earlier attempt likely committed the delete before its
                    # response was lost to a transient failure. For DELETE the
                    # postcondition (snapshot gone) is satisfied either way.
                    if is_not_found(e, parsed, CWSANDBOX_FSS_NOT_FOUND) and (
                        missing_ok or attempts["n"] > 1
                    ):
                        return
                    raise _translate_rpc_error(
                        e,
                        operation="Delete file-system snapshot",
                        file_system_snapshot_id=file_system_snapshot_id,
                    ) from e
                # v1 returns the deleted FileSystemSnapshot resource (or empty
                # on allow_missing races handled above).

            await _retry_transient_rpc(
                _attempt,
                budget_seconds=DEFAULT_FSS_RETRY_BUDGET_SECONDS,
                operation="Delete file-system snapshot",
            )
        finally:
            await channel.close(grace=None)

    @classmethod
    def get_snapshot_bucket_config(
        cls,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationRef[FileSystemSnapshotBucketConfig]:
        """Fetch the organization's FSS object-storage bucket configuration.

        Args:
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default).
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s).

        Returns:
            OperationRef[FileSystemSnapshotBucketConfig]: Use .result() or await.

        Examples:
            ```python
            cfg = Sandbox.get_snapshot_bucket_config().result()
            print(cfg.mode, cfg.effective_bucket_name)
            ```
        """
        future = _LoopManager.get().run_async(
            cls._get_snapshot_bucket_config_async(
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _get_snapshot_bucket_config_async(
        cls,
        *,
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> FileSystemSnapshotBucketConfig:
        """Internal async: fetch the org's FSS bucket configuration."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)
        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = settings_pb2_grpc.SettingsServiceStub(channel)  # type: ignore[no-untyped-call]
        try:
            request = settings_pb2.GetFileSystemSnapshotBucketConfigRequest()

            async def _attempt() -> FileSystemSnapshotBucketConfig:
                try:
                    proto = await stub.GetFileSystemSnapshotBucketConfig(
                        request, timeout=timeout, metadata=auth_metadata
                    )
                except grpc.RpcError as e:
                    raise _translate_rpc_error(
                        e, operation="Get file-system snapshot bucket config"
                    ) from e
                return _bucket_config_from_proto(proto)

            return await _retry_transient_rpc(
                _attempt,
                budget_seconds=DEFAULT_FSS_RETRY_BUDGET_SECONDS,
                operation="Get file-system snapshot bucket config",
            )
        finally:
            await channel.close(grace=None)

    @classmethod
    def set_snapshot_bucket_config(
        cls,
        *,
        bucket_name: str,
        region: str = "",
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationRef[FileSystemSnapshotBucketConfig]:
        """Set the organization's FSS object-storage bucket configuration.

        Provide a ``bucket_name`` to use a bring-your-own bucket; pass an empty
        string to revert to the CoreWeave-managed bucket. This is an
        admin-gated operation.

        Args:
            bucket_name: Bucket to archive snapshots to. Empty string reverts to
                the CoreWeave-managed bucket.
            region: Bucket region (required by some providers for BYO buckets).
            base_url: Override API URL (default: CWSANDBOX_BASE_URL env or default).
            auth: Authentication strategy, resolved headers, or provider for this request.
            timeout_seconds: Request timeout (default: 300s).

        Returns:
            OperationRef[FileSystemSnapshotBucketConfig]: The updated config.

        Examples:
            ```python
            # Bring-your-own bucket
            Sandbox.set_snapshot_bucket_config(
                bucket_name="my-org-fss", region="us-east-1"
            ).result()

            # Revert to CoreWeave-managed
            Sandbox.set_snapshot_bucket_config(bucket_name="").result()
            ```
        """
        future = _LoopManager.get().run_async(
            cls._set_snapshot_bucket_config_async(
                bucket_name=bucket_name,
                region=region,
                base_url=base_url,
                auth=auth,
                timeout_seconds=timeout_seconds,
            )
        )
        return OperationRef(future)

    @classmethod
    async def _set_snapshot_bucket_config_async(
        cls,
        *,
        bucket_name: str,
        region: str = "",
        base_url: str | None = None,
        auth: AuthConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> FileSystemSnapshotBucketConfig:
        """Internal async: set the org's FSS bucket configuration."""
        effective_base_url = (
            base_url or os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        timeout = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_REQUEST_TIMEOUT_SECONDS
        )
        auth_metadata = resolve_auth_metadata(auth, base_url=effective_base_url)
        target, is_secure = parse_grpc_target(effective_base_url)
        channel = create_channel(target, is_secure)
        stub = settings_pb2_grpc.SettingsServiceStub(channel)  # type: ignore[no-untyped-call]
        try:
            request = settings_pb2.UpdateFileSystemSnapshotBucketConfigRequest(
                file_system_snapshot_bucket_config=settings_pb2.FileSystemSnapshotBucketConfig(
                    bucket_name=bucket_name,
                    region=region,
                ),
            )

            async def _attempt() -> FileSystemSnapshotBucketConfig:
                try:
                    proto = await stub.UpdateFileSystemSnapshotBucketConfig(
                        request, timeout=timeout, metadata=auth_metadata
                    )
                except grpc.RpcError as e:
                    raise _translate_rpc_error(
                        e, operation="Set file-system snapshot bucket config"
                    ) from e
                return _bucket_config_from_proto(proto)

            return await _retry_transient_rpc(
                _attempt,
                budget_seconds=DEFAULT_FSS_RETRY_BUDGET_SECONDS,
                operation="Set file-system snapshot bucket config",
            )
        finally:
            await channel.close(grace=None)

    @property
    def sandbox_id(self) -> str | None:
        """The unique sandbox ID, or None if not yet started."""
        if not isinstance(self._state, _NotStarted):
            return self._state.sandbox_id
        return self._sandbox_id

    @property
    def tags(self) -> tuple[str, ...]:
        """Tags from the latest create, get, or list response.

        Before creation, contains the requested tags, including defaults.
        The returned tuple cannot mutate the sandbox's tags.
        """
        return self._observed_tags

    @property
    def display_name(self) -> str | None:
        """Name from the latest create, get, or list response, or None if unnamed.

        Before creation, contains the requested name.
        """
        return self._display_name

    @property
    def created_at(self) -> datetime | None:
        """Server creation timestamp in UTC, distinct from container start time.

        Available after a create, get, or list response includes ``create_time``.
        None before creation or when the server omits the timestamp.
        """
        return self._created_at

    @property
    def returncode(self) -> int | None:
        """Exit code if sandbox has completed, None if still running.

        Use wait() to block until the sandbox completes.

        May be None even for a COMPLETED sandbox when the backend did not
        record an exit code: older gateways without exit-code support,
        containers that never started (e.g. image pull failures), and
        completions whose terminal status was recorded before the runner's
        exit-code report arrived.

        This is the container's real exit code: a sandbox stopped while its
        main process was still running reports the code produced by the
        stopping signal (typically 143/SIGTERM or 137/SIGKILL) unless the
        process handles SIGTERM and exits on its own.
        """
        if isinstance(self._state, _Terminal):
            return self._state.returncode
        return None

    @property
    def runner_id(self) -> str | None:
        """Runner where sandbox is running, or None if not started."""
        if isinstance(self._state, (_Running, _Stopping, _Terminal)):
            return self._state.runner_id
        return None

    @property
    def status(self) -> SandboxStatus | None:
        """Last known status of the sandbox.

        This is the cached status from the most recent API interaction.

        Returns None only for sandboxes that haven't been started yet.

        Note: This value may be stale. Check status_updated_at for when it
        was last fetched. For guaranteed fresh status, use
        `await sandbox.get_status()` which always hits the API.
        """
        match self._state:
            case _NotStarted():
                return None
            case (
                _Starting(status=s) | _Running(status=s) | _Stopping(status=s) | _Terminal(status=s)
            ):
                return s

    @property
    def status_updated_at(self) -> datetime | None:
        """Timestamp when status was last confirmed.

        For terminal sandboxes, this is updated on each get_status() call
        without an API round-trip since terminal states are immutable.

        Returns None only for sandboxes that haven't been started yet.
        """
        return self._status_updated_at

    @property
    def started_at(self) -> datetime | None:
        """Timestamp when the sandbox was started.

        Populated after start() completes or when obtained via list()/from_id().
        None only for sandboxes that haven't been started yet.
        """
        if isinstance(self._state, (_Running, _Stopping, _Terminal)):
            return self._state.started_at
        return None

    @property
    def runner_group_id(self) -> str | None:
        """Runner group ID where the sandbox is running."""
        if isinstance(self._state, (_Running, _Stopping, _Terminal)):
            return self._state.runner_group_id
        return None

    @property
    def service_urls(self) -> tuple[tuple[int, str, str], ...]:
        """Per-service URLs assigned by the backend.

        Each entry is ``(port, name, url)``. A URL can appear while CREATING
        or RUNNING. Empty until a URL is assigned, when none was requested, or
        after the sandbox stops. Assigned is not the same as the app listening.

        Custom-visibility services often have no URL from the API; the SDK
        does not invent one. Those services still appear in
        ``exposed_ports`` when visibility is not ``UNSPECIFIED``.

        With ``headless_services``, a non-endpoint URL is the sandbox's own
        address, reachable only from inside its cluster, and can change while
        RUNNING. Refresh with ``get_status()`` instead of caching it.
        """
        return self._service_urls

    @property
    def endpoint_share_token(self) -> EndpointShareToken | None:
        """Create-only share token for ``auth=SHARE_TOKEN`` HTTPS URLs.

        Present only on the create handle after CreateSandbox or
        CreateSandboxFromTemplate. ``""`` is treated as absent. Get, list, and
        ``from_id`` omit it. If the first create response omits the token, the
        client replays the same idempotent create request up to three times;
        calling ``start()`` again retries recovery without creating another
        sandbox. A live handle keeps a recovered value across ``wait()`` /
        ``get_status()``. String conversion and representation are redacted.
        Use ``as_headers()`` to authenticate requests.
        """
        return self._endpoint_share_token

    @property
    def service_endpoints(self) -> tuple[HttpsEndpointStatus, ...]:
        """HTTPS product endpoints echoed from create, Get, or list.

        Each entry includes the applied ``request_timeout_seconds`` (15 when
        create omitted or sent ``0``). ``url`` can be empty after the API
        suppresses it on a terminal sandbox; the timeout remains. Empty when
        no HTTPS product endpoint was requested or the response omitted one.
        Unspecified or unknown proto auth is omitted here; the matching URL
        can still appear on ``service_urls``.
        """
        return self._service_endpoints

    @property
    def service_addresses(self) -> tuple[TlsPassthroughEndpointStatus, ...]:
        """TLS passthrough endpoints echoed from create, Get, or list.

        Each entry is ``TlsPassthroughEndpointStatus`` with ``address`` as
        ``host:port``. Use the host as TLS SNI. The workload owns certs.

        Create, Get, list, and ``from_id`` fill this when the sandbox has
        a TLS passthrough endpoint. On a live handle, ``wait()`` /
        ``get_status()`` keep a cached address per ``(port, name)`` when
        proto state is CREATING or RUNNING, that service is still
        present, and Get omits the endpoint or address. A row
        disappears when the service is gone or proto state is not
        CREATING or RUNNING.
        """
        return self._service_addresses

    @property
    def containers(self) -> tuple[Container, ...]:
        """Create-time container spec echoed from the sandbox resource.

        Empty until create/Get/list populates it. ``primary=True`` is filled
        on the inferred primary so a clone of this list is a valid create,
        except on engine sandboxes (``control == CONTAINER_ENGINE``), which
        echo a single image-less ``cws-engine`` row.
        """
        return self._spec_containers

    @property
    def container_statuses(self) -> tuple[ContainerStatus, ...]:
        """Per-container observed state. Sandbox ``status`` stays primary-owned."""
        return self._container_statuses

    @property
    def status_reason(self) -> str | None:
        """Backend-reported reason for the current status, or None.

        Set on FAILED sandboxes (e.g. ``"ErrImagePull: ..."``) and, while
        CREATING, for actionable container errors such as ``ImagePullBackOff``.
        Cached from the last API response, like ``status``.
        """
        return self._status_reason

    @property
    def dns_egress_names(self) -> tuple[str, ...]:
        """Hostnames granted to the sandbox, echoed from ``status.effective_egress``.

        Empty until a create/Get/list response reports name rules, or when
        none were requested. Terminal sandboxes keep the last echoed names.
        """
        return self._dns_egress_names

    @property
    def effective_runtime_class(self) -> str | None:
        """Runtime class applied by the backend, echoed from status."""
        return self._effective_runtime_class

    @property
    def headless_services(self) -> bool | None:
        """Whether services have no dedicated virtual address.

        Echoed from the spec in the latest create, get, or list response.
        Before creation, contains the requested value (None when unset).
        When True, ``service_urls`` can change while RUNNING.
        """
        return self._observed_headless_services

    @property
    def control(self) -> SandboxControl | None:
        """Who controls the sandbox's containers, echoed from the backend.

        None until a create/Get/list response arrives. ``UNSPECIFIED`` and
        ``PLATFORM`` both mean platform control, so compare against
        ``SandboxControl.CONTAINER_ENGINE``.
        """
        return self._control

    @property
    def attached_volume_ids(self) -> tuple[str, ...]:
        """Registered Volume IDs attached to this sandbox, echoed from status."""
        return self._attached_volume_ids

    @property
    def effective_egress(self) -> tuple[EgressRule, ...]:
        """Effective egress rules echoed from ``status.effective_egress``."""
        return self._effective_egress

    @property
    def effective_ingress(self) -> tuple[IngressRule, ...]:
        """Effective ingress rules echoed from ``status.effective_ingress``."""
        return self._effective_ingress

    @property
    def effective_dns_egress(self) -> DNSEgressMode | None:
        """Port-53 DNS mode echoed from ``status.effective_dns_egress``.

        None until a create/Get/list response reports a mode.
        """
        return self._effective_dns_egress

    @property
    def network_config_id(self) -> str | None:
        """ID of the NetworkConfig bound to this sandbox.

        Echoed from create/Get/list. A sandbox created without
        ``network_config_id`` gets a platform-managed config (``nc-`` prefix)
        that is deleted when the sandbox ends. None until a response reports
        one, and for sandboxes created before NetworkConfig existed.
        """
        return self._network_config_id

    @property
    def exposed_ports(self) -> tuple[tuple[int, str], ...] | None:
        """Exposed ``(container_port, name)`` pairs derived from typed services.

        Populated from status service entries when URLs/ports are reported.
        ``None`` until the sandbox has reported services (or none were exposed).
        """
        return self._exposed_ports

    @property
    def resource_limits(self) -> dict[str, str] | None:
        """Resource limits from the start response, or None for discovered sandboxes."""
        return self._resource_limits

    @property
    def resource_requests(self) -> dict[str, str] | None:
        """Resource requests from the start response, or None for discovered sandboxes."""
        return self._resource_requests

    @property
    def resource_gpu(self) -> dict[str, Any] | None:
        """GPU config confirmed by the start response, or None for discovered sandboxes."""
        return self._resource_gpu

    @property
    def file_system_snapshot_id(self) -> str | None:
        """ID of the snapshot produced by ``stop(snapshot_on_stop=True)``.

        Populated once the stop OperationRef resolves and the backend reported a
        snapshot ID. None when no snapshot-on-stop was requested (or it produced
        none). Use ``snapshot()`` for mid-life snapshots, which return the record
        directly.
        """
        return self._stop_snapshots.ids[0] if self._stop_snapshots is not None else None

    @property
    def exec_stats(self) -> dict[str, int]:
        """Execution statistics for this sandbox.

        Returns:
            Dictionary with execution counts:

            - ``exec_count``: Total number of exec() calls
            - ``exec_completed_ok``: Execs that completed with returncode 0
            - ``exec_completed_nonzero``: Execs that completed with non-zero
              returncode (when check=False; with check=True, non-zero exits
              count as failures)
            - ``exec_failures``: Execs that failed with an exception (including
              SandboxExecutionError from check=True with non-zero exit)
        """
        with self._exec_stats_lock:
            return {
                "exec_count": self._exec_count,
                "exec_completed_ok": self._exec_completed_ok,
                "exec_completed_nonzero": self._exec_completed_nonzero,
                "exec_failures": self._exec_failures,
            }

    @property
    def _is_cancelled(self) -> bool:
        return isinstance(self._state, _NotStarted) and self._state.cancelled

    @property
    def _is_stopping(self) -> bool:
        """True when sandbox is in the TERMINATING grace period."""
        return isinstance(self._state, _Stopping)

    @property
    def _is_done(self) -> bool:
        """True when sandbox has reached a terminal state or was cancelled before start."""
        return isinstance(self._state, _Terminal) or self._is_cancelled

    def _failed_error(self, sandbox_id: str, verb: str) -> SandboxFailedError:
        """Build a SandboxFailedError carrying the backend-reported reason."""
        message = f"Sandbox {sandbox_id} {verb}"
        if self._status_reason:
            message = f"{message}: {self._status_reason}"
        return SandboxFailedError(message, sandbox_id=sandbox_id, status_reason=self._status_reason)

    def _raise_or_return_for_terminal(
        self, state: _Terminal, *, raise_on_termination: bool = True
    ) -> None:
        """Raise the appropriate error for FAILED/TERMINATED, or return for COMPLETED.

        Raises SandboxTerminatedError when raise_on_termination is True and either:
        - The backend reported legacy TERMINATED status (old backends), or
        - This client sent a successful Stop RPC (_stop_owned).

        Limitation: external kills (infrastructure, lifetime limits, other clients)
        that result in COMPLETED are not detectable as terminations until the
        backend provides termination_reason metadata.
        """
        if state.status == SandboxStatus.FAILED:
            raise self._failed_error(state.sandbox_id, "failed")
        if state.status == SandboxStatus.TERMINATED and raise_on_termination:
            raise SandboxTerminatedError(f"Sandbox {state.sandbox_id} was terminated")
        if self._stop_owned and raise_on_termination:
            raise SandboxTerminatedError(f"Sandbox {state.sandbox_id} was terminated")

    def _apply_sandbox_info(
        self,
        info: _SandboxInfoLike,
        source: Literal["poll", "query"] = "poll",
    ) -> _LifecycleState:
        """Compute a new lifecycle state from a sandbox info/response protobuf.

        Guards against regressing from terminal or cancelled states.

        Args:
            info: Protobuf response with sandbox_status, runner_id,
                runner_group_id, started_at_time, and optionally an exit_code
                field (proto3 optional; presence checked via HasField).
            source: Controls returncode behavior:
                "poll" - set returncode (polling observed the exit)
                "query" - omit returncode (get_status/list/from_id)

        Returns:
            The new _LifecycleState (does NOT mutate self._state).
        """
        if isinstance(self._state, _Terminal):
            return self._state
        if self._is_cancelled:
            return self._state

        info = _as_sandbox_view(info)
        if isinstance(info, _SandboxView):
            self._apply_status_echo(info)
        status = SandboxStatus.from_proto(info.sandbox_status)
        # Polling: UNSPECIFIED means the sandbox exited cleanly
        if source == "poll" and status == SandboxStatus.UNSPECIFIED:
            status = SandboxStatus.COMPLETED

        # Guard: once in _Stopping, only allow forward transitions to _Terminal.
        # Stale poll responses reporting RUNNING/_Starting are rejected.
        if isinstance(self._state, _Stopping) and status not in _TERMINAL_STATUSES:
            if status != SandboxStatus.TERMINATING:
                logger.debug(
                    "Rejecting stale %s while in _Stopping for sandbox %s",
                    status,
                    self._state.sandbox_id,
                )
            return self._state

        if not isinstance(self._state, _NotStarted):
            sandbox_id = self._state.sandbox_id
        else:
            sandbox_id = getattr(self, "_sandbox_id", None) or str(info.sandbox_id)
        started_at = (
            info.started_at_time.ToDatetime()
            if hasattr(info, "started_at_time") and info.started_at_time
            else None
        )
        # returncode is only meaningful for completed sandboxes observed via
        # polling.
        returncode = None
        if source == "poll" and status == SandboxStatus.COMPLETED:
            returncode = _exit_code_from_info(info)

        new_state = _lifecycle_state_from_info(
            sandbox_id=sandbox_id,
            status=status,
            runner_id=getattr(info, "runner_id", None) or None,
            runner_group_id=getattr(info, "runner_group_id", None) or None,
            started_at=started_at,
            returncode=returncode,
        )

        return new_state

    def _on_exec_complete(
        self,
        result: ProcessResult | TerminalResult | None,
        exception: BaseException | None,
    ) -> None:
        """Record exec completion outcome for metrics.

        Args:
            result: The ProcessResult or TerminalResult if execution completed, None on failure
            exception: The exception if execution failed, None on success
        """
        with self._exec_stats_lock:
            if exception is not None:
                self._exec_failures += 1
                outcome = ExecOutcome.FAILURE
            elif result is not None:
                if result.returncode == 0:
                    self._exec_completed_ok += 1
                    outcome = ExecOutcome.COMPLETED_OK
                else:
                    self._exec_completed_nonzero += 1
                    outcome = ExecOutcome.COMPLETED_NONZERO
            else:
                return

        if self._session is not None:
            self._session._record_exec_outcome(outcome, self._sandbox_id)

    def __repr__(self) -> str:
        status_val = self.status
        if status_val is not None:
            status_str = status_val.value
        elif isinstance(self._state, _NotStarted):
            status_str = "not_started"
        else:
            status_str = "unknown"
        return f"<Sandbox id={self.sandbox_id} status={status_str}>"

    async def _get_status_async(self) -> SandboxStatus:
        """Internal async: Get the current status from the backend."""
        if isinstance(self._state, _Terminal):
            self._status_updated_at = datetime.now(UTC)
            return self._state.status
        # _Stopping is mutable (will transition to _Terminal), so always fetch
        if isinstance(self._state, _NotStarted):
            if self._state.cancelled:
                raise SandboxNotRunningError("Sandbox was cancelled before starting")
            raise SandboxNotRunningError("Sandbox has not been started")

        await self._ensure_client()
        assert self._stub is not None

        request = sandbox_pb2.GetSandboxRequest(sandbox_id=self._sandbox_id)
        try:
            response = _as_sandbox_view(
                await self._stub.GetSandbox(
                    request,
                    timeout=self._poll_rpc_timeout_seconds,
                    metadata=self._auth_metadata,
                ),
                sandbox_id=self._sandbox_id,
            )
        except grpc.RpcError as e:
            raise _translate_rpc_error(
                e, sandbox_id=self._sandbox_id, operation="Get status"
            ) from e

        self._state = self._apply_sandbox_info(response, source="query")
        self._status_updated_at = datetime.now(UTC)

        assert not isinstance(self._state, _NotStarted)
        return self._state.status

    def get_status(self) -> SandboxStatus:
        """Get the current status of the sandbox.

        For terminal sandboxes (COMPLETED/FAILED/TERMINATED), returns the cached
        status without an API call. For active sandboxes, fetches from backend.

        Returns:
            SandboxStatus enum value

        Raises:
            SandboxNotRunningError: If sandbox has not been started

        Examples:
            ```python
            sb = Sandbox.run("sleep", "10")
            status = sb.get_status()
            print(f"Sandbox is {status}")  # SandboxStatus.PENDING or RUNNING
            ```
        """
        return self._loop_manager.run_sync(self._get_status_async())

    # Context managers

    def __enter__(self) -> Sandbox:
        """Enter sync context manager.

        If sandbox not started, starts it. Returns self for use in with statement.
        """
        if self._sandbox_id is None:
            self.start().result()
        return self

    async def _cleanup_channels_async(self, *, deregister: bool = True) -> None:
        """Close channels after a stop or context exit, retaining unowned sandboxes."""
        if deregister and self._session is not None:
            self._session._deregister_sandbox(self)
        await self._close_channels_async()

    async def _close_channels_async(self) -> None:
        await self._direct_data_plane.close()
        if self._streaming_channel is not None:
            await self._streaming_channel.close(grace=None)
            self._streaming_channel = None
        if self._channel is not None:
            await self._channel.close(grace=None)
            self._channel = None
            self._stub = None

    def _cleanup_channels(self) -> None:
        """Sync wrapper for _cleanup_channels_async."""
        self._loop_manager.run_sync(self._cleanup_channels_async())

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit sync context manager, stopping the sandbox.

        If an exception is in flight, suppresses stop errors to avoid masking
        the original exception. Stop errors are logged as warnings.
        """
        if self._sandbox_id is None:
            return
        if self._is_done:
            try:
                self._cleanup_channels()
            except Exception as cleanup_error:
                if exc_val is not None:
                    logger.warning(
                        "Failed to clean up sandbox %s during exception handling: %s",
                        self._sandbox_id,
                        cleanup_error,
                    )
                else:
                    raise
            return
        try:
            self.stop().result()
        except Exception as stop_error:
            if exc_val is not None:
                logger.warning(
                    "Failed to stop sandbox %s during exception handling: %s",
                    self._sandbox_id,
                    stop_error,
                )
            else:
                raise

    async def __aenter__(self) -> Sandbox:
        """Enter async context manager.

        If sandbox not started, starts it. Returns self for use in async with.
        """
        if self._sandbox_id is None:
            future = self._loop_manager.run_async(self._start_async())
            await asyncio.wrap_future(future)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit async context manager, stopping the sandbox.

        If an exception is in flight, suppresses stop errors to avoid masking
        the original exception. Stop errors are logged as warnings.
        """
        if self._sandbox_id is None:
            return
        if self._is_done:
            try:
                await self._cleanup_channels_async()
            except Exception as cleanup_error:
                if exc_val is not None:
                    logger.warning(
                        "Failed to clean up sandbox %s during exception handling: %s",
                        self._sandbox_id,
                        cleanup_error,
                    )
                else:
                    raise
            return
        try:
            await self.stop()
        except Exception as stop_error:
            if exc_val is not None:
                logger.warning(
                    "Failed to stop sandbox %s during exception handling: %s",
                    self._sandbox_id,
                    stop_error,
                )
            else:
                raise

    def __del__(self) -> None:
        """Warn if sandbox was not properly stopped."""
        if hasattr(self, "_state") and isinstance(self._state, (_Starting, _Running, _Stopping)):
            warnings.warn(
                f"Sandbox {self._state.sandbox_id} was not stopped. "
                "Use 'sandbox.stop().result()' or the context manager pattern.",
                ResourceWarning,
                stacklevel=2,
            )

    async def _ensure_client(self) -> None:
        """Ensure the gRPC channel and stub are initialized."""
        if self._channel is not None:
            return

        auth_metadata = (
            self._auth_metadata
            if self._auth_metadata_resolved
            else resolve_auth_metadata(self._auth, base_url=self._base_url)
        )
        target, is_secure = parse_grpc_target(self._base_url)
        channel = create_channel(target, is_secure)
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        self._channel = channel
        self._stub = stub
        self._auth_metadata = auth_metadata
        self._auth_metadata_resolved = True
        logger.debug("Initialized gRPC channel for %s", self._base_url)

    async def _get_or_create_streaming_channel(self) -> grpc.aio.Channel:
        """Get or create the cached streaming gRPC channel."""
        if self._streaming_channel is not None:
            return self._streaming_channel

        async with self._streaming_channel_lock:
            if self._streaming_channel is not None:
                return self._streaming_channel

            target, is_secure = parse_grpc_target(self._base_url)
            channel = create_channel(target, is_secure, streaming=True)

            try:
                await asyncio.wait_for(
                    channel.channel_ready(),
                    timeout=self._request_timeout_seconds,
                )
            except TimeoutError:
                await channel.close(grace=None)
                raise SandboxTimeoutError(
                    f"Timed out connecting to streaming service at {target}"
                ) from None

            self._streaming_channel = channel
            return channel

    async def _poll_until_stable(
        self,
        *,
        rpc_timeout_override: float | None = None,
    ) -> _SandboxView:
        """Poll sandbox status until a stable state is reached.

        Returns the response when sandbox reaches a stable state (RUNNING,
        PAUSED, COMPLETED, FAILED, TERMINATED, or UNSPECIFIED). Transient
        states like CREATING, PENDING, and PREPARING are polled through. Polls
        indefinitely, relying on external cancellation via stop() or
        asyncio.wait_for.

        Args:
            rpc_timeout_override: Per-call override for the Get RPC timeout.
                When set, used instead of ``self._poll_rpc_timeout_seconds``.
                ``_poll_with_retry`` passes this to clamp each retried RPC to
                the remaining retry budget so a large per-call timeout cannot
                exceed the overall budget.

        Returns:
            The GetSandboxResponse with a stable status
        """
        if self._is_done:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox ID available")

        await self._ensure_client()
        assert self._stub is not None

        poll_interval = DEFAULT_POLL_INTERVAL_SECONDS
        effective_rpc_timeout = (
            rpc_timeout_override
            if rpc_timeout_override is not None
            else self._poll_rpc_timeout_seconds
        )

        while True:
            if self._is_done or self._channel is None:
                raise SandboxNotRunningError(
                    f"Sandbox {self._sandbox_id} was stopped while polling"
                )

            request = sandbox_pb2.GetSandboxRequest(sandbox_id=self._sandbox_id)
            try:
                response = _as_sandbox_view(
                    await self._stub.GetSandbox(
                        request,
                        timeout=effective_rpc_timeout,
                        metadata=self._auth_metadata,
                    ),
                    sandbox_id=self._sandbox_id,
                )
            except grpc.RpcError as e:
                raise _translate_rpc_error(
                    e, sandbox_id=self._sandbox_id, operation="Poll sandbox status"
                ) from e

            logger.debug(
                "Sandbox %s status: %s",
                self._sandbox_id,
                response.sandbox_status,
            )

            # Stable states - return for caller to handle
            if response.sandbox_status in (
                sandbox_pb2.STATE_RUNNING,
                sandbox_pb2.STATE_PAUSED,
                sandbox_pb2.STATE_TERMINATING,
                sandbox_pb2.STATE_COMPLETED,
                sandbox_pb2.STATE_FAILED,
                sandbox_pb2.STATE_TERMINATED,
                sandbox_pb2.STATE_UNSPECIFIED,
            ):
                return response

            # Newly created sandboxes often become ready in a few seconds.
            # Avoid sleeping for up to two seconds after RUNNING is available,
            # but bound the extra Get traffic by the original create clock so
            # retries and delayed waiters cannot restart the faster window.
            sleep_interval = poll_interval
            if (
                isinstance(self._state, _Starting)
                and not self._stop_owned
                and self._start_accepted_at is not None
                and not self._startup_recorded
                and time.monotonic() - self._start_accepted_at < _STARTUP_POLL_WINDOW_SECONDS
            ):
                sleep_interval = min(sleep_interval, _STARTUP_POLL_MAX_INTERVAL_SECONDS)
            await asyncio.sleep(sleep_interval)
            poll_interval = min(
                poll_interval * DEFAULT_POLL_BACKOFF_FACTOR,
                DEFAULT_MAX_POLL_INTERVAL_SECONDS,
            )

    async def _poll_with_retry(self) -> _SandboxView:
        """Poll ``_poll_until_stable`` with bounded retry on transient errors.

        The retry budget (``poll_retry_budget_seconds``) caps wall-clock time
        spent retrying after a transient failure; it does not cap normal
        polling. See :attr:`SandboxDefaults.poll_retry_budget_seconds` for
        the full contract.

        Raises:
            SandboxNotFoundError: Fatal immediately; never retried.
            CWSandboxError: Any non-retryable exception from
                ``_poll_until_stable``. On budget exhaustion, the last
                translated exception is re-raised unchanged rather than
                wrapped.
        """
        # Retry state (deadline, prev sleep, attempts, last exception) is
        # local to this coroutine, not on ``self``. The shared _running_task
        # / _complete_task design lets multiple waiters await the same poll;
        # state on ``self`` would race between concurrent invocations and
        # leak budget across unrelated polls.
        #
        # Clamp the first RPC timeout to the retry budget so a single wedged
        # Get cannot stall longer than the budget ceiling. Do not start the
        # deadline timer yet: the budget is for retry bursts, and healthy
        # polling across transient states (CREATING, PENDING, PREPARING) must not
        # consume it. The timer starts on the first retryable failure below.
        rpc_timeout_override: float | None = None
        if self._poll_retry_budget_seconds > 0:
            rpc_timeout_override = min(
                self._poll_rpc_timeout_seconds,
                self._poll_retry_budget_seconds,
            )

        retry_deadline: float | None = None
        last_exc: CWSandboxError | None = None
        prev_sleep = DEFAULT_POLL_INTERVAL_SECONDS
        attempts = 0

        while True:
            try:
                return await self._poll_until_stable(
                    rpc_timeout_override=rpc_timeout_override,
                )
            except CWSandboxError as exc:
                last_exc = exc
                classification = _classify_poll_error(exc)
                if classification != "retryable":
                    raise
                if self._poll_retry_budget_seconds <= 0:
                    raise

                # First retryable failure: start the deadline timer.
                if retry_deadline is None:
                    retry_deadline = time.monotonic() + self._poll_retry_budget_seconds

                attempts += 1
                now = time.monotonic()
                if now >= retry_deadline:
                    logger.debug(
                        "poll retry budget exhausted for sandbox %s after %d attempt(s)",
                        self._sandbox_id,
                        attempts,
                    )
                    raise
                remaining = retry_deadline - now
                # AIP-193 RetryInfo hints are honored literally (the server
                # may already be jittering); otherwise use AWS-style
                # decorrelated jitter on the computed backoff to avoid
                # fleet-scale thundering herd during regional outages.
                hinted_delay = exc.retry_delay.total_seconds() if exc.retry_delay else None
                if hinted_delay is not None and hinted_delay > 0:
                    sleep_for = min(hinted_delay, remaining, MAX_POLL_RETRY_HINTED_DELAY_SECONDS)
                    source = "hinted"
                else:
                    base = DEFAULT_POLL_INTERVAL_SECONDS
                    cap = DEFAULT_MAX_POLL_INTERVAL_SECONDS
                    jitter_ceiling = max(
                        base,
                        min(cap, prev_sleep * DEFAULT_POLL_BACKOFF_FACTOR, remaining),
                    )
                    sleep_for = min(random.uniform(base, jitter_ceiling), remaining)
                    source = "computed-jittered"
                cause = exc.__cause__ if isinstance(exc.__cause__, grpc.RpcError) else None
                code = cause.code() if cause is not None else None
                logger.debug(
                    "poll retry for sandbox %s: code=%s sleep=%.2fs source=%s remaining=%.2fs",
                    self._sandbox_id,
                    code,
                    sleep_for,
                    source,
                    remaining,
                )
            await asyncio.sleep(sleep_for)
            prev_sleep = sleep_for
            # Re-check deadline after the sleep: a long hinted delay plus the
            # elapsed retry loop can exhaust the budget while we slept. Re-raise
            # the last translated exception rather than issuing an RPC that
            # would overrun the overall budget. The deadline is always set by
            # this point because the first retryable failure sets it above.
            assert retry_deadline is not None
            now = time.monotonic()
            if now >= retry_deadline:
                assert last_exc is not None
                raise last_exc
            # Clamp the next RPC timeout to whatever budget remains, so a
            # wedged Get cannot run past the overall ceiling. Floor at 0.1s
            # to avoid degenerate zero-timeout RPCs that would fail before
            # the gRPC stack even dispatches them.
            post_sleep_remaining = retry_deadline - now
            rpc_timeout_override = min(
                self._poll_rpc_timeout_seconds,
                max(0.1, post_sleep_remaining),
            )

    async def _ensure_started_async(self) -> None:
        """Ensure sandbox has been started, starting it if needed."""
        if self._sandbox_id is None:
            await self._start_async()

    async def _start_async(self) -> str:
        """Internal async: Send CreateSandbox to backend, return sandbox_id.

        Does NOT wait for RUNNING status. Idempotent - safe to call multiple times.
        Freezes one ``request_id`` across concurrent starts and ambiguous retries.
        """
        if self._sandbox_id is not None and (
            not self._endpoint_share_token_replay_pending or self._is_done
        ):
            return self._sandbox_id

        recover = False
        async with self._start_lock:
            if self._sandbox_id is not None:
                recover = self._endpoint_share_token_replay_pending and not self._is_done
                sandbox_id = self._sandbox_id
            else:
                if self._is_done:
                    raise SandboxNotRunningError("Sandbox has been stopped")

                await self._ensure_client()
                assert self._stub is not None

                if not self._create_request_id:
                    self._create_request_id = str(uuid.uuid4())

                template_id = self._start_kwargs.get("template_id") or self._template_id
                self._start_accepted_at = time.monotonic()

                if self._from_file is not None:
                    from_file_request = self._build_create_from_file_request(
                        request_id=self._create_request_id,
                    )
                    logger.debug(
                        "Creating sandbox from file (type=%s, control=%s, primary_service=%s)",
                        self._from_file.file_type,
                        self._from_file.control,
                        self._from_file.primary_service,
                    )
                    try:
                        response = await self._create_with_capacity_retry(
                            self._stub.CreateSandboxFromFile, from_file_request
                        )
                    except grpc.RpcError as e:
                        raise _translate_rpc_error(e, operation="Create sandbox from file") from e
                elif template_id:
                    kwargs = dict(self._start_kwargs)
                    kwargs.pop("template_id", None)
                    template_request = self._build_create_from_template_request(
                        template_id=template_id,
                        request_id=self._create_request_id,
                        overrides_kwargs=kwargs,
                    )
                    logger.debug("Creating sandbox from template %s", template_id)
                    try:
                        response = await self._create_with_capacity_retry(
                            self._stub.CreateSandboxFromTemplate, template_request
                        )
                    except grpc.RpcError as e:
                        raise _translate_rpc_error(
                            e, operation="Create sandbox from template"
                        ) from e
                    self._retain_accepted_create_request(
                        template_request, "CreateSandboxFromTemplate"
                    )
                else:
                    response = await self._create_with_optional_spillover()

                view = _SandboxView(response)
                sandbox_id = str(view.sandbox_id)
                self._sandbox_id = sandbox_id
                self._status_updated_at = datetime.now(UTC)
                self._state = _Starting(sandbox_id=sandbox_id)
                raw_share_token = view.endpoint_share_token
                self._endpoint_share_token = (
                    EndpointShareToken(raw_share_token) if raw_share_token is not None else None
                )
                self._endpoint_share_token_replay_pending = (
                    raw_share_token is None and self._create_uses_endpoint_share_token(view)
                )
                if not self._endpoint_share_token_replay_pending:
                    self._clear_accepted_create_request()
                self._apply_status_echo(view)
                recover = self._endpoint_share_token_replay_pending
                logger.debug("Sandbox %s created (pending)", sandbox_id)

        if recover:
            await self._await_endpoint_share_token_recovery()
        return sandbox_id

    def _create_uses_endpoint_share_token(self, view: _SandboxView) -> bool:
        if self._from_file is not None:
            return False
        if view.has_share_token_endpoint:
            return True
        for service in self._services or ():
            endpoint = service.endpoint
            if isinstance(endpoint, Endpoint):
                if (
                    endpoint.kind == EndpointKind.HTTPS
                    and endpoint.auth == EndpointAuth.SHARE_TOKEN
                ):
                    return True
        return False

    def _retain_accepted_create_request(self, request: Any, rpc: str) -> None:
        """Freeze the exact accepted create protobuf for idempotent replay."""
        self._accepted_create_rpc = rpc
        self._accepted_create_request_bytes = request.SerializeToString()

    def _clear_accepted_create_request(self) -> None:
        self._accepted_create_rpc = None
        self._accepted_create_request_bytes = None

    def _deserialize_accepted_create_request(self) -> Any:
        assert self._accepted_create_rpc is not None
        assert self._accepted_create_request_bytes is not None
        request = _ACCEPTED_CREATE_REQUEST_TYPES[self._accepted_create_rpc]()
        request.ParseFromString(self._accepted_create_request_bytes)
        return request

    async def _replay_create_for_endpoint_share_token(self, *, timeout: float) -> Any:
        """Replay the accepted create with the frozen request ID and body."""
        assert self._stub is not None
        assert self._from_file is None
        assert self._accepted_create_rpc is not None
        assert self._accepted_create_request_bytes is not None
        method = getattr(self._stub, self._accepted_create_rpc)
        return await method(
            self._deserialize_accepted_create_request(),
            timeout=timeout,
            metadata=self._auth_metadata,
        )

    async def _await_endpoint_share_token_recovery(self) -> None:
        """Join one in-flight recovery generation for this handle."""
        async with self._endpoint_share_token_recovery_lock:
            if not self._endpoint_share_token_replay_pending or self._is_done:
                return
            task = self._endpoint_share_token_recovery_task
            if task is None or task.done():
                task = asyncio.create_task(self._recover_endpoint_share_token())
                self._endpoint_share_token_recovery_task = task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if self._is_done or self._is_stopping or not self._endpoint_share_token_replay_pending:
                return
            raise

    def _stop_endpoint_share_token_recovery(self) -> None:
        """Stop further recovery after a terminal or cancelled lifecycle."""
        self._endpoint_share_token_replay_pending = False
        self._clear_accepted_create_request()
        task = self._endpoint_share_token_recovery_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _recover_endpoint_share_token(self) -> None:
        """Best-effort bounded recovery for an omitted create-time token."""
        assert self._sandbox_id is not None

        deadline = time.monotonic() + ENDPOINT_SHARE_TOKEN_REPLAY_BUDGET_SECONDS
        delay = ENDPOINT_SHARE_TOKEN_REPLAY_DELAY_SECONDS
        for attempt in range(1, ENDPOINT_SHARE_TOKEN_REPLAY_ATTEMPTS + 1):
            if self._is_done or self._is_stopping:
                self._endpoint_share_token_replay_pending = False
                self._clear_accepted_create_request()
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            retry_delay: float | None = None
            try:
                response = await self._replay_create_for_endpoint_share_token(
                    timeout=min(
                        ENDPOINT_SHARE_TOKEN_REPLAY_RPC_TIMEOUT_SECONDS,
                        self._request_timeout_seconds,
                        remaining,
                    )
                )
            except grpc.RpcError as error:
                translated = _translate_rpc_error(error, operation="Recover endpoint share token")
                if not _is_retryable_transient_error(translated):
                    logger.debug(
                        "Share-token create replay stopped for sandbox %s: %s",
                        self._sandbox_id,
                        type(translated).__name__,
                    )
                    return
                if translated.retry_delay is not None:
                    retry_delay = translated.retry_delay.total_seconds()
            else:
                view = _SandboxView(response)
                if str(view.sandbox_id) != self._sandbox_id:
                    logger.warning(
                        "Share-token create replay returned sandbox %s instead of %s",
                        view.sandbox_id,
                        self._sandbox_id,
                    )
                    self._endpoint_share_token_replay_pending = False
                    self._clear_accepted_create_request()
                    return
                status = SandboxStatus.from_proto(view.sandbox_status)
                if status in _TERMINAL_STATUSES:
                    self._state = self._apply_sandbox_info(view, source="poll")
                    self._endpoint_share_token_replay_pending = False
                    self._clear_accepted_create_request()
                    logger.debug(
                        "Share-token create replay stopped; sandbox %s is %s",
                        self._sandbox_id,
                        status,
                    )
                    return
                raw_share_token = view.endpoint_share_token
                if raw_share_token is not None:
                    self._endpoint_share_token = EndpointShareToken(raw_share_token)
                    self._endpoint_share_token_replay_pending = False
                    self._clear_accepted_create_request()
                    logger.debug("Recovered endpoint share token for sandbox %s", self._sandbox_id)
                    return

            if attempt == ENDPOINT_SHARE_TOKEN_REPLAY_ATTEMPTS:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sleep_for = min(
                retry_delay if retry_delay is not None and retry_delay > 0 else delay,
                ENDPOINT_SHARE_TOKEN_REPLAY_MAX_DELAY_SECONDS,
                remaining,
            )
            await asyncio.sleep(sleep_for)
            delay = min(delay * 2, ENDPOINT_SHARE_TOKEN_REPLAY_MAX_DELAY_SECONDS)

        logger.debug(
            "Share-token create replay exhausted for sandbox %s; start() can retry",
            self._sandbox_id,
        )

    async def _create_with_capacity_retry(
        self, rpc: Callable[..., Awaitable[Any]], request: Any
    ) -> Any:
        """Retry definite pool-busy rejections without changing the create body/key."""
        deadline: float | None = None
        delay = DEFAULT_POLL_INTERVAL_SECONDS
        timeout = self._request_timeout_seconds
        while True:
            # Capacity waits must not consume the post-create NOT_FOUND grace
            # period or inflate the startup time of the accepted attempt.
            if deadline is not None:
                self._start_accepted_at = time.monotonic()
            try:
                return await rpc(request, timeout=timeout, metadata=self._auth_metadata)
            except grpc.RpcError as exc:
                parsed = parse_error_info(exc)
                if (
                    self._create_retry_budget_seconds <= 0
                    or parsed is None
                    or parsed.domain != CWSANDBOX_ERROR_DOMAIN
                    or parsed.reason
                    not in {
                        CWSANDBOX_RUNNER_CAPACITY_EXHAUSTED,
                        CWSANDBOX_RUNNER_OVERLOADED,
                    }
                    or exc.code()
                    not in (grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.StatusCode.UNAVAILABLE)
                ):
                    raise
                if deadline is None:
                    deadline = time.monotonic() + self._create_retry_budget_seconds
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                translated = _translate_rpc_error(exc, operation="Create sandbox")
                hint = translated.retry_delay
                delay = (
                    min(hint.total_seconds(), MAX_POLL_RETRY_HINTED_DELAY_SECONDS)
                    if hint is not None and hint.total_seconds() > 0
                    else random.uniform(
                        DEFAULT_POLL_INTERVAL_SECONDS,
                        max(
                            DEFAULT_POLL_INTERVAL_SECONDS,
                            min(
                                DEFAULT_MAX_POLL_INTERVAL_SECONDS,
                                delay * DEFAULT_POLL_BACKOFF_FACTOR,
                            ),
                        ),
                    )
                )
                await asyncio.sleep(min(delay, remaining))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                timeout = min(self._request_timeout_seconds, remaining)

    async def _create_with_optional_spillover(self) -> Any:
        """CreateSandbox with at most one placement-mode spillover retry.

        On a spillable primary failure (and non-``STRICT`` spillover), mints a
        new ``request_id``, flips ``_placement_mode`` to the alternate, clears
        ``runner_ids`` when spilling to serverless, and retries once. A
        definite attempt-2 reject restores the primary placement and request
        id so a later ``start()`` retries the caller's original mode. An
        ambiguous attempt-2 error (timeout, unavailability, bare resource
        exhaustion) keeps the spilled id and mode so a retry cannot create a
        second sandbox. Successful spill keeps the flipped state. Attempt-2
        failures raise with ``__cause__`` set to the primary error.
        """
        assert self._stub is not None
        assert self._create_request_id is not None

        original_placement_mode = self._placement_mode
        original_runner_ids = self._runner_ids
        original_create_request_id = self._create_request_id

        primary_error: Exception | None = None
        for attempt in (1, 2):
            request = self._build_create_request(
                request_id=self._create_request_id,
                start_kwargs=dict(self._start_kwargs),
            )
            logger.debug(
                "Creating sandbox with image %s (placement_mode=%s, attempt=%s)",
                self._container_image,
                self._placement_mode,
                attempt,
            )
            try:
                response = await self._create_with_capacity_retry(self._stub.CreateSandbox, request)
            except grpc.RpcError as e:
                translated = _translate_rpc_error(e, operation="Create sandbox")
                if (
                    attempt == 1
                    and primary_error is None
                    and self._placement_spillover != PlacementSpillover.STRICT
                    and _is_spillover_eligible(e)
                ):
                    primary_error = translated
                    alternate = (
                        PlacementMode.SERVERLESS
                        if self._placement_spillover == PlacementSpillover.CKS_THEN_SERVERLESS
                        else PlacementMode.CKS
                    )
                    if alternate == self._placement_mode:
                        # Already on the alternate (later start() after an
                        # ambiguous spill). Do not mint a new request_id.
                        raise translated from e
                    logger.warning(
                        "CreateSandbox failed with reason %s; spilling placement_mode "
                        "%s -> %s (new request_id)",
                        getattr(translated, "reason", None) or e.code().name,
                        self._placement_mode,
                        alternate,
                    )
                    self._placement_mode = alternate
                    if alternate == PlacementMode.SERVERLESS:
                        self._runner_ids = None
                    self._create_request_id = str(uuid.uuid4())
                    continue
                if primary_error is not None:
                    if _create_attempt_definitely_rejected(e):
                        self._placement_mode = original_placement_mode
                        self._runner_ids = original_runner_ids
                        self._create_request_id = original_create_request_id
                    primary_reason = getattr(primary_error, "reason", None)
                    translated.add_note(
                        "Primary placement failed"
                        + (f" with {primary_reason}" if primary_reason else "")
                        + f": {primary_error}"
                    )
                    raise translated from primary_error
                raise translated from e
            self._retain_accepted_create_request(request, "CreateSandbox")
            return response
        raise AssertionError("unreachable: placement spillover loop exited without return")

    def _apply_resource_options(self, container: sandbox_pb2.Container, resources_opt: Any) -> None:
        if resources_opt is None:
            return
        if not isinstance(resources_opt, ResourceOptions):
            resources_opt = normalize_resources(resources_opt)
        if resources_opt is None:
            return
        reqs = self._resources_to_proto(resources_opt.requests, resources_opt.gpu)
        lims = self._resources_to_proto(resources_opt.limits, resources_opt.gpu)
        if reqs is not None or lims is not None:
            container.resource_requirements.CopyFrom(
                sandbox_pb2.ResourceRequirements(
                    requests=reqs or sandbox_pb2.Resources(),
                    limits=lims or sandbox_pb2.Resources(),
                )
            )

    @staticmethod
    def _apply_secrets(container: sandbox_pb2.Container, secrets: Any) -> None:
        if not secrets:
            return
        grouped: dict[str, list[dict[str, str]]] = {}
        for secret in secrets:
            if not isinstance(secret, Secret):
                secret = Secret(**secret)
            grouped.setdefault(secret.store, []).append(
                {
                    "path": secret.name,
                    "field": secret.field,
                    "env_var": secret.env_var or secret.name,
                }
            )
        for store, mappings in grouped.items():
            container.secret_stores.append(
                sandbox_pb2.SecretStoreReference(store_name=store, secrets=mappings)
            )

    @staticmethod
    def _image_pull_credentials_to_proto(
        ipc: ImagePullCredentials,
    ) -> sandbox_pb2.ImagePullCredentials:
        return sandbox_pb2.ImagePullCredentials(
            registry=ipc.registry,
            credentials=sandbox_pb2.SecretSource(
                store_name=ipc.store, path=ipc.name, field=ipc.field
            ),
        )

    @staticmethod
    def _apply_image_pull_credentials(container: sandbox_pb2.Container, ipc: Any) -> None:
        if ipc is None:
            return
        if isinstance(ipc, dict):
            ipc = ImagePullCredentials(**ipc)
        container.image_pull_credentials.CopyFrom(Sandbox._image_pull_credentials_to_proto(ipc))

    @staticmethod
    def _apply_mounted_files(container: sandbox_pb2.Container, mounted_files: Any) -> None:
        if not mounted_files:
            return
        entries = (
            (
                {"mount_path": path, "file_content": content}
                for path, content in mounted_files.items()
            )
            if isinstance(mounted_files, Mapping)
            else iter(mounted_files)
        )
        for entry in entries:
            path = entry["mount_path"]
            content = entry["file_content"]
            data = content if isinstance(content, (bytes, bytearray)) else str(content).encode()
            container.files.append(sandbox_pb2.FileMount(path=path, content=bytes(data)))

    @staticmethod
    def _volume_mount_to_proto(mount: VolumeMount) -> sandbox_pb2.VolumeMount:
        proto = sandbox_pb2.VolumeMount(volume=mount.volume, mount_path=mount.mount_path)
        if mount.read_only:
            proto.read_only = True
        if mount.sub_path:
            proto.sub_path = mount.sub_path
        return proto

    def _user_container_to_proto(self, row: Container) -> sandbox_pb2.Container:
        container = sandbox_pb2.Container(image=row.image)
        if row.name:
            container.name = row.name
        if row.command:
            container.command = row.command
        if row.args:
            container.args.extend(row.args)
        if row.environment_variables:
            container.environment_variables.update(row.environment_variables)
        if row.working_dir:
            container.working_dir = row.working_dir
        if row.primary:
            container.primary = True
        self._apply_resource_options(container, row.resources)
        self._apply_secrets(container, row.secrets)
        self._apply_image_pull_credentials(container, row.image_pull_credentials)
        self._apply_mounted_files(container, row.mounted_files)
        for mount in row.volume_mounts or ():
            container.volume_mounts.append(self._volume_mount_to_proto(_coerce_volume_mount(mount)))
        return container

    @staticmethod
    def _append_unique_mounts(
        container: sandbox_pb2.Container, mounts: Sequence[sandbox_pb2.VolumeMount]
    ) -> None:
        existing = {(mount.volume, mount.mount_path) for mount in container.volume_mounts}
        for mount in mounts:
            key = (mount.volume, mount.mount_path)
            if key not in existing:
                container.volume_mounts.append(mount)
                existing.add(key)

    @staticmethod
    def _primary_index(containers: Sequence[sandbox_pb2.Container]) -> int:
        for index, row in enumerate(containers):
            if row.HasField("primary") and row.primary:
                return index
        return 0

    @staticmethod
    def _container_to_partial(container: sandbox_pb2.Container) -> sandbox_pb2.PartialContainer:
        partial = sandbox_pb2.PartialContainer()
        partial.ParseFromString(container.SerializeToString())
        return partial

    def _build_create_request(
        self, *, request_id: str, start_kwargs: dict[str, Any]
    ) -> sandbox_pb2.CreateSandboxRequest:
        """Build a v1 CreateSandboxRequest from constructor/start kwargs."""
        user_containers = start_kwargs.pop("containers", None)
        proto_containers: list[sandbox_pb2.Container]
        if user_containers:
            proto_containers = [
                self._user_container_to_proto(_coerce_container(row)) for row in user_containers
            ]
            start_kwargs.pop("resources", None)
            start_kwargs.pop("secrets", None)
            start_kwargs.pop("mounted_files", None)
            start_kwargs.pop("image_pull_credentials", None)
        else:
            container = sandbox_pb2.Container(
                name="main",
                image=self._container_image,
                command=self._command,
                args=list(self._args or []),
            )
            if self._working_dir:
                container.working_dir = self._working_dir
            if self._security_context is not None:
                container.security_context.CopyFrom(
                    security_context_to_proto(self._security_context)
                )
            if self._environment_variables:
                container.environment_variables.update(self._environment_variables)
            self._apply_resource_options(container, start_kwargs.pop("resources", None))
            self._apply_secrets(container, start_kwargs.pop("secrets", None))
            self._apply_image_pull_credentials(
                container,
                start_kwargs.pop("image_pull_credentials", None) or self._image_pull_credentials,
            )
            self._apply_mounted_files(container, start_kwargs.pop("mounted_files", None))
            proto_containers = [container]

        volumes: list[sandbox_pb2.SandboxVolume] = []
        mounts: list[sandbox_pb2.VolumeMount] = []

        volumes_arg = start_kwargs.pop("volumes", None)
        if volumes_arg:
            volumes, mounts, scratch_names = volumes_to_proto(list(volumes_arg))
            self._scratch_volume_names = scratch_names

        fss_opts = start_kwargs.pop("file_system_snapshot", None)
        if fss_opts is not None:
            if not isinstance(fss_opts, FileSystemSnapshotOptions):
                fss_opts = FileSystemSnapshotOptions(**fss_opts)
            scratch_opts = fss_opts.to_scratch_volume()
            volumes.append(scratch_volume_to_proto(scratch_opts))
            if scratch_opts.mount_path:
                mounts.append(
                    volume_mount_to_proto(
                        scratch_opts.name,
                        scratch_opts.mount_path,
                        sub_path=scratch_opts.sub_path,
                        read_only=scratch_opts.read_only,
                    )
                )
            self._scratch_volume_names = tuple(
                list(self._scratch_volume_names) + [scratch_opts.name]
            )

        if proto_containers and mounts:
            self._append_unique_mounts(
                proto_containers[self._primary_index(proto_containers)], mounts
            )

        services_arg = start_kwargs.pop("services", None) or self._services
        services: list[sandbox_pb2.Service] = []
        if services_arg:
            for svc in services_arg:
                if isinstance(svc, dict):
                    svc = Service(**svc)
                if not isinstance(svc, Service):
                    raise TypeError(
                        f"services entries must be Service or dict, got {type(svc).__name__}"
                    )
                proto_svc = sandbox_pb2.Service(port=svc.port)
                if svc.name:
                    proto_svc.name = svc.name
                protocol = svc.protocol
                if isinstance(protocol, str):
                    protocol = ServiceProtocol(protocol.lower())
                if isinstance(protocol, ServiceProtocol):
                    proto_svc.protocol = cast(
                        sandbox_pb2.ServiceProtocol,
                        sandbox_pb2.ServiceProtocol.Value(f"SERVICE_PROTOCOL_{protocol.name}"),
                    )
                visibility = svc.visibility
                if isinstance(visibility, str):
                    visibility = ServiceVisibility(visibility.lower())
                if isinstance(visibility, ServiceVisibility):
                    proto_svc.visibility = cast(
                        sandbox_pb2.Visibility,
                        sandbox_pb2.Visibility.Value(f"VISIBILITY_{visibility.name}"),
                    )
                endpoint = svc.endpoint
                if isinstance(endpoint, dict):
                    endpoint = Endpoint(**endpoint)
                if isinstance(endpoint, Endpoint):
                    kind = endpoint.kind
                    auth = endpoint.auth
                    if isinstance(kind, str):
                        kind = EndpointKind(kind.lower())
                    if isinstance(auth, str):
                        auth = EndpointAuth(auth.lower())
                    proto_svc.endpoint.kind = cast(
                        sandbox_pb2.EndpointKind,
                        sandbox_pb2.EndpointKind.Value(f"ENDPOINT_KIND_{kind.name}"),
                    )
                    if auth is not None:
                        proto_svc.endpoint.auth = cast(
                            sandbox_pb2.EndpointAuth,
                            sandbox_pb2.EndpointAuth.Value(f"ENDPOINT_AUTH_{auth.name}"),
                        )
                    if endpoint.request_timeout_seconds:
                        proto_svc.endpoint.request_timeout_seconds = (
                            endpoint.request_timeout_seconds
                        )
                services.append(proto_svc)

        network = start_kwargs.pop("network", None)
        network_proto = None
        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            if not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )
            network_proto = network_to_proto(network)

        # Reject removed kwargs loudly.
        for removed in ("s3_mount", "max_timeout_seconds", "profile_ids", "profile_names", "ports"):
            if removed in start_kwargs:
                raise TypeError(
                    f"{removed!r} is not supported in cwsandbox 1.x; see the v1 migration notes"
                )

        placement = start_kwargs.pop("placement_mode", None) or self._placement_mode
        mode = sandbox_pb2.SANDBOX_MODE_UNSPECIFIED
        if placement is not None:
            if isinstance(placement, str):
                placement = PlacementMode(placement.lower())
            if placement == PlacementMode.SERVERLESS:
                mode = sandbox_pb2.SANDBOX_MODE_SERVERLESS
            elif placement == PlacementMode.CKS:
                mode = sandbox_pb2.SANDBOX_MODE_CKS

        runner_ids = self._runner_ids
        if runner_ids and mode == sandbox_pb2.SANDBOX_MODE_SERVERLESS:
            raise ValueError("runner_ids requires placement_mode=CKS")
        if runner_ids and mode == sandbox_pb2.SANDBOX_MODE_UNSPECIFIED:
            # Explicit CKS required by v1 when pinning runners.
            mode = sandbox_pb2.SANDBOX_MODE_CKS

        spec = sandbox_pb2.SandboxSpec(
            containers=proto_containers,
            volumes=volumes,
            services=services,
            tags=list(self._tags or []),
            mode=mode,
        )
        if self._max_lifetime_seconds is not None:
            spec.max_lifetime_seconds = int(self._max_lifetime_seconds)
        if runner_ids:
            spec.runner_ids.extend(runner_ids)
        if self._annotations:
            spec.annotations.update(self._annotations)
        if network_proto is not None:
            spec.network.CopyFrom(network_proto)
        if self._requested_network_config_id:
            spec.network_config_id = self._requested_network_config_id
        if self._runtime_class:
            spec.runtime_class = self._runtime_class
        if self._headless_services is not None:
            spec.headless_services = self._headless_services
        if self._object_storage_access is not None:
            spec.object_storage_access.CopyFrom(
                object_storage_to_proto(self._object_storage_access)
            )

        # Ignore unknown leftover keys that were consumed above; warn on leftovers.
        start_kwargs.pop("ports", None)
        if start_kwargs:
            logger.debug("Ignoring unhandled start kwargs: %s", sorted(start_kwargs))

        return sandbox_pb2.CreateSandboxRequest(
            sandbox=sandbox_pb2.Sandbox(spec=spec, display_name=self._display_name or ""),
            request_id=request_id,
        )

    def _build_create_from_template_request(
        self,
        *,
        template_id: str,
        request_id: str,
        overrides_kwargs: dict[str, Any],
    ) -> sandbox_pb2.CreateSandboxFromTemplateRequest:
        """Build CreateSandboxFromTemplate with replace-on-presence overrides."""
        explicit_keys = set(overrides_kwargs)
        create_req = self._build_create_request(
            request_id=request_id, start_kwargs=dict(overrides_kwargs)
        )
        spec = create_req.sandbox.spec
        source_container = spec.containers[0] if spec.containers else sandbox_pb2.Container()
        containers_override = "containers" in explicit_keys
        container_field_overrides = (
            self._command is not None
            or self._args is not None
            or bool(self._environment_variables)
            or "mounted_files" in explicit_keys
            or bool({"volumes", "file_system_snapshot"} & explicit_keys)
            or "secrets" in explicit_keys
            or "resources" in explicit_keys
            or self._image_pull_credentials is not None
            or self._security_context is not None
            or self._working_dir is not None
            or containers_override
        )
        if container_field_overrides and self._container_image is None and not containers_override:
            raise TypeError(
                "replace-on-presence container overrides require container_image; "
                "the API replaces the whole container list and rejects sparse patches"
            )
        if containers_override:
            override_containers = [self._container_to_partial(row) for row in spec.containers]
        elif self._container_image is not None:
            container = sandbox_pb2.PartialContainer(
                name="main",
                image=self._container_image,
            )
            if self._command is not None:
                container.command = self._command
            if self._args is not None:
                container.args.extend(self._args)
            if self._environment_variables:
                container.environment_variables.update(self._environment_variables)
            if "mounted_files" in explicit_keys:
                container.files.extend(source_container.files)
            if {"volumes", "file_system_snapshot"} & explicit_keys:
                container.volume_mounts.extend(source_container.volume_mounts)
            if "secrets" in explicit_keys:
                container.secret_stores.extend(source_container.secret_stores)
            if "resources" in explicit_keys and source_container.HasField("resource_requirements"):
                container.resource_requirements.CopyFrom(source_container.resource_requirements)
            if source_container.HasField("image_pull_credentials"):
                container.image_pull_credentials.CopyFrom(source_container.image_pull_credentials)
            if self._working_dir:
                container.working_dir = self._working_dir
            if self._security_context is not None:
                container.security_context.CopyFrom(
                    security_context_to_proto(self._security_context)
                )
            override_containers = [container]
        else:
            override_containers = []

        overrides = sandbox_pb2.PartialSandboxSpec()
        if override_containers:
            overrides.containers.extend(override_containers)
        if {"volumes", "file_system_snapshot"} & explicit_keys:
            overrides.volumes.extend(spec.volumes)
        if self._services:
            overrides.services.extend(spec.services)
        if self._max_lifetime_seconds is not None:
            overrides.max_lifetime_seconds = int(self._max_lifetime_seconds)
        if self._tags:
            overrides.tags.extend(self._tags)
        if self._runner_ids:
            overrides.runner_ids.extend(self._runner_ids)
        if self._annotations:
            overrides.annotations.update(self._annotations)
        if spec.mode != sandbox_pb2.SANDBOX_MODE_UNSPECIFIED:
            overrides.mode = spec.mode
        if "network" in explicit_keys and spec.HasField("network"):
            overrides.network.CopyFrom(spec.network)
        if self._requested_network_config_id:
            overrides.network_config_id = self._requested_network_config_id
        if self._runtime_class:
            overrides.runtime_class = self._runtime_class
        if self._headless_services is not None:
            overrides.headless_services = self._headless_services
        if self._object_storage_access is not None:
            overrides.object_storage_access.CopyFrom(spec.object_storage_access)
        return sandbox_pb2.CreateSandboxFromTemplateRequest(
            template_id=template_id,
            overrides=overrides,
            request_id=request_id,
            display_name=self._display_name or "",
        )

    def _build_create_from_file_request(
        self,
        *,
        request_id: str,
    ) -> sandbox_pb2.CreateSandboxFromFileRequest:
        """Build CreateSandboxFromFileRequest. Does not set build_contexts or network_ids."""
        spec = self._from_file
        if spec is None:
            raise RuntimeError("create-from-file request built without a file payload")

        placement = self._placement_mode
        mode = sandbox_pb2.SANDBOX_MODE_UNSPECIFIED
        if placement is not None:
            if isinstance(placement, str):
                placement = PlacementMode(placement.lower())
            if placement == PlacementMode.SERVERLESS:
                mode = sandbox_pb2.SANDBOX_MODE_SERVERLESS
            elif placement == PlacementMode.CKS:
                mode = sandbox_pb2.SANDBOX_MODE_CKS

        runner_ids = self._runner_ids
        if runner_ids and mode == sandbox_pb2.SANDBOX_MODE_SERVERLESS:
            raise ValueError("runner_ids requires placement_mode=CKS")
        if runner_ids and mode == sandbox_pb2.SANDBOX_MODE_UNSPECIFIED:
            mode = sandbox_pb2.SANDBOX_MODE_CKS

        proto_type = sandbox_pb2.SandboxFileType.Value(f"SANDBOX_FILE_TYPE_{spec.file_type.name}")
        request = sandbox_pb2.CreateSandboxFromFileRequest(
            type=cast(sandbox_pb2.SandboxFileType, proto_type),
            contents=spec.contents,
            request_id=request_id,
            display_name=self._display_name or "",
        )
        if spec.primary_service:
            request.primary_service = spec.primary_service
        if spec.control != SandboxControl.UNSPECIFIED:
            proto_control = sandbox_pb2.Control.Value(f"CONTROL_{spec.control.name}")
            request.control = cast(sandbox_pb2.Control, proto_control)
        request.image_pull_credentials.extend(
            self._image_pull_credentials_to_proto(c) for c in spec.image_pull_credentials
        )
        if spec.image_overrides:
            request.image_overrides.update(spec.image_overrides)
        if spec.default_resources is not None:
            reqs = self._resources_to_proto(spec.default_resources.requests, None)
            lims = self._resources_to_proto(spec.default_resources.limits, None)
            if reqs is not None or lims is not None:
                request.default_resources.CopyFrom(
                    sandbox_pb2.ResourceRequirements(
                        requests=reqs or sandbox_pb2.Resources(),
                        limits=lims or sandbox_pb2.Resources(),
                    )
                )
        if mode != sandbox_pb2.SANDBOX_MODE_UNSPECIFIED:
            request.mode = mode
        if self._max_lifetime_seconds is not None:
            request.max_lifetime_seconds = int(self._max_lifetime_seconds)
        if self._tags:
            request.tags.extend(self._tags)
        network = self._start_kwargs.get("network")
        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            if not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )
            request.network.CopyFrom(network_to_proto(network))
        if self._object_storage_access is not None:
            request.object_storage_access.CopyFrom(
                object_storage_to_proto(self._object_storage_access)
            )
        if self._annotations:
            request.annotations.update(self._annotations)
        if runner_ids:
            request.runner_ids.extend(runner_ids)
        return request

    @staticmethod
    def _resources_to_proto(
        cpu_mem: dict[str, str] | None, gpu: dict[str, Any] | None
    ) -> sandbox_pb2.Resources | None:
        if not cpu_mem and not gpu:
            return None
        kwargs: dict[str, Any] = {}
        if cpu_mem:
            if "cpu" in cpu_mem:
                kwargs["cpu"] = cpu_mem["cpu"]
            if "memory" in cpu_mem:
                kwargs["memory"] = cpu_mem["memory"]
        if gpu:
            g: dict[str, Any] = {}
            if "count" in gpu:
                g["count"] = int(gpu["count"])
            if "type" in gpu:
                g["type"] = gpu["type"]
            if "memory_gb" in gpu:
                g["memory_gb"] = int(gpu["memory_gb"])
            if g:
                kwargs["gpu"] = g
        return sandbox_pb2.Resources(**kwargs) if kwargs else None

    def _apply_status_echo(self, view: _SandboxView) -> None:
        """Refresh property echoes from a v1 Sandbox resource (create/Get/list)."""
        self._observed_tags = tuple(view._sandbox.spec.tags)
        self._display_name = view._sandbox.display_name or None
        self._created_at = _proto_timestamp_to_datetime(view._sandbox.status, "create_time")
        self._scratch_volume_names = tuple(
            volume.name
            for volume in view._sandbox.spec.volumes
            if _volume_source_is_scratch(volume)
        )
        status = view._sandbox.status
        self._status_reason = status.state_reason or None
        service_urls: list[tuple[int, str, str]] = []
        service_endpoints: list[HttpsEndpointStatus] = []
        tls_rows: list[tuple[int, str, str]] = []
        for s in status.services:
            has_endpoint = s.HasField("endpoint")
            kind = s.endpoint.kind if has_endpoint else None
            if has_endpoint and kind == sandbox_pb2.ENDPOINT_KIND_HTTPS:
                if s.endpoint.url:
                    service_urls.append((s.port, s.name, s.endpoint.url))
                if s.endpoint.request_timeout_seconds > 0:
                    auth = _https_endpoint_auth(s.endpoint.auth)
                    if auth is not None:
                        service_endpoints.append(
                            HttpsEndpointStatus(
                                port=s.port,
                                name=s.name,
                                kind=EndpointKind.HTTPS,
                                auth=auth,
                                url=s.endpoint.url,
                                request_timeout_seconds=s.endpoint.request_timeout_seconds,
                            )
                        )
            elif has_endpoint and kind == sandbox_pb2.ENDPOINT_KIND_TLS_PASSTHROUGH:
                tls_rows.append((s.port, s.name, s.endpoint.address))
            elif not has_endpoint and s.url:
                service_urls.append((s.port, s.name, s.url))
        self._service_urls = tuple(service_urls)
        self._service_endpoints = tuple(service_endpoints)
        if status.state in (
            sandbox_pb2.STATE_CREATING,
            sandbox_pb2.STATE_RUNNING,
        ):
            live = {(service.port, service.name) for service in status.services}
            cached = {(entry.port, entry.name): entry for entry in self._service_addresses}
            by_key = {key: entry for key, entry in cached.items() if key in live}
            for port, name, address in tls_rows:
                if address:
                    by_key[(port, name)] = TlsPassthroughEndpointStatus(
                        port=port,
                        name=name,
                        kind=EndpointKind.TLS_PASSTHROUGH,
                        address=address,
                    )
            merged: list[TlsPassthroughEndpointStatus] = []
            seen: set[tuple[int, str]] = set()
            for service in status.services:
                key = (service.port, service.name)
                if key in by_key and key not in seen:
                    merged.append(by_key[key])
                    seen.add(key)
            self._service_addresses = tuple(merged)
        else:
            self._service_addresses = ()
        self._dns_egress_names = tuple(
            rule.https_hostname for rule in status.effective_egress if rule.https_hostname
        )
        self._effective_runtime_class = status.effective_runtime_class or None
        self._observed_headless_services = view._sandbox.spec.headless_services
        self._control = _SANDBOX_CONTROL_FROM_PROTO.get(
            view._sandbox.control, SandboxControl.UNSPECIFIED
        )
        self._attached_volume_ids = tuple(status.attached_volume_ids)
        egress_rules: list[EgressRule] = []
        for egress_proto in status.effective_egress:
            try:
                egress_rules.append(egress_rule_from_proto(egress_proto))
            except ValueError:
                continue
        self._effective_egress = tuple(egress_rules)
        ingress_rules: list[IngressRule] = []
        for ingress_proto in status.effective_ingress:
            try:
                ingress_rules.append(ingress_rule_from_proto(ingress_proto))
            except ValueError:
                continue
        self._effective_ingress = tuple(ingress_rules)
        if view._sandbox.spec.network_config_id:
            self._network_config_id = view._sandbox.spec.network_config_id
        dns_mode = dns_egress_from_proto(status.effective_dns_egress)
        self._effective_dns_egress = None if dns_mode == DNSEgressMode.UNSPECIFIED else dns_mode
        if status.services:
            self._exposed_ports = tuple(
                (s.port, s.name)
                for s in status.services
                if s.visibility != sandbox_pb2.VISIBILITY_UNSPECIFIED
            )
        if status.HasField("effective_resource_requirements"):
            err = status.effective_resource_requirements
            gpu: dict[str, Any] | None = None
            if err.HasField("limits"):
                self._resource_limits = self._resources_from_proto(err.limits)
                gpu = self._gpu_from_proto(err.limits)
            if err.HasField("requests"):
                self._resource_requests = self._resources_from_proto(err.requests)
                if gpu is None:
                    gpu = self._gpu_from_proto(err.requests)
            self._resource_gpu = gpu
        elif status.HasField("effective_resources"):
            self._resource_limits = self._resources_from_proto(status.effective_resources)
            self._resource_requests = self._resource_limits
            self._resource_gpu = self._gpu_from_proto(status.effective_resources)
        echoed = tuple(self._container_from_proto(row) for row in view._sandbox.spec.containers)
        if echoed and not any(row.primary for row in echoed):
            echoed = (replace(echoed[0], primary=True),) + echoed[1:]
        self._spec_containers = echoed
        statuses: list[ContainerStatus] = []
        for row in status.container_statuses:
            state = SandboxStatus.from_proto(row.state)
            statuses.append(
                ContainerStatus(
                    name=row.name,
                    state=state,
                    exit_code=row.exit_code if state in _TERMINAL_STATUSES else None,
                    restart_count=row.restart_count,
                )
            )
        self._container_statuses = tuple(statuses)

    def _container_from_proto(self, proto: sandbox_pb2.Container) -> Container:
        resources: ResourceOptions | None = None
        if proto.HasField("resource_requirements"):
            rr = proto.resource_requirements
            gpu = None
            requests = self._resources_from_proto(rr.requests) if rr.HasField("requests") else None
            limits = self._resources_from_proto(rr.limits) if rr.HasField("limits") else None
            if rr.HasField("requests"):
                gpu = self._gpu_from_proto(rr.requests)
            if gpu is None and rr.HasField("limits"):
                gpu = self._gpu_from_proto(rr.limits)
            if requests or limits or gpu:
                resources = ResourceOptions(requests=requests, limits=limits, gpu=gpu)
        elif proto.HasField("resources"):
            cpu_mem = self._resources_from_proto(proto.resources)
            gpu = self._gpu_from_proto(proto.resources)
            if cpu_mem or gpu:
                resources = ResourceOptions(requests=cpu_mem, limits=cpu_mem, gpu=gpu)
        secrets = tuple(
            Secret(
                store=store.store_name,
                name=mapping.path,
                field=mapping.field,
                env_var=mapping.env_var or None,
            )
            for store in proto.secret_stores
            for mapping in store.secrets
        )
        mounts = tuple(
            VolumeMount(
                volume=mount.volume,
                mount_path=mount.mount_path,
                read_only=mount.read_only,
                sub_path=mount.sub_path or None,
            )
            for mount in proto.volume_mounts
        )
        files = tuple(
            {"mount_path": file_mount.path, "file_content": bytes(file_mount.content)}
            for file_mount in proto.files
        )
        ipc = None
        if proto.HasField("image_pull_credentials"):
            creds = proto.image_pull_credentials
            ipc = ImagePullCredentials(
                registry=creds.registry,
                store=creds.credentials.store_name,
                name=creds.credentials.path,
                field=creds.credentials.field,
            )
        return Container._from_observed(
            image=proto.image,
            name=proto.name or None,
            command=proto.command or None,
            args=tuple(proto.args) or None,
            environment_variables=dict(proto.environment_variables) or None,
            resources=resources,
            mounted_files=files or None,
            volume_mounts=mounts or None,
            secrets=secrets or None,
            working_dir=proto.working_dir or None,
            image_pull_credentials=ipc,
            primary=proto.HasField("primary") and proto.primary,
        )

    @staticmethod
    def _resources_from_proto(res: sandbox_pb2.Resources) -> dict[str, str] | None:
        d: dict[str, str] = {}
        if res.cpu:
            d["cpu"] = res.cpu
        if res.memory:
            d["memory"] = res.memory
        return d or None

    @staticmethod
    def _gpu_from_proto(res: sandbox_pb2.Resources) -> dict[str, Any] | None:
        if not res.HasField("gpu"):
            return None
        gpu = res.gpu
        d: dict[str, Any] = {}
        if gpu.count:
            d["count"] = gpu.count
        if gpu.type:
            d["type"] = gpu.type
        if gpu.memory_gb:
            d["memory_gb"] = gpu.memory_gb
        return d or None

    async def _get_sandbox_once(self, *, rpc_timeout: float) -> _SandboxView:
        """One Get RPC with error translation: no retries, no status loop."""
        await self._ensure_client()
        assert self._stub is not None
        request = sandbox_pb2.GetSandboxRequest(sandbox_id=self._sandbox_id)
        try:
            response: _SandboxView = _as_sandbox_view(
                await self._stub.GetSandbox(
                    request, timeout=rpc_timeout, metadata=self._auth_metadata
                ),
                sandbox_id=self._sandbox_id,
            )
            return response
        except grpc.RpcError as e:
            raise _translate_rpc_error(
                e, sandbox_id=self._sandbox_id, operation="Poll sandbox status"
            ) from e

    async def _grace_repoll_for_exit_code(self, response: _SandboxView) -> _SandboxView:
        """Briefly re-poll a COMPLETED response that lacks an exit code.

        Covers the runner's batch-flush lag: a Get can observe COMPLETED
        before the runner's terminal report carrying the exit code reaches
        the backend. The caller is about to latch the terminal state (which
        freezes returncode), so take up to EXIT_CODE_GRACE_POLLS extra polls
        first, returning early as soon as a code appears.

        Skipped when this client initiated the stop: gateway-initiated stops
        never stamp an exit code, so re-polling would only delay stop().

        Note: the grace gate deliberately keys on the raw proto COMPLETED.
        Poll-source UNSPECIFIED (mapped to COMPLETED by _apply_sandbox_info)
        is only emitted by backends that predate exit codes, so a grace
        window for it could never produce one.
        """
        published: _SandboxView | None = None
        try:
            for _ in range(EXIT_CODE_GRACE_POLLS):
                if response.sandbox_status != sandbox_pb2.STATE_COMPLETED:
                    return response
                if self._stop_owned or self._is_stopping or self._is_done:
                    return response
                if _exit_code_from_info(response) is not None:
                    return response
                logger.debug(
                    "Sandbox %s COMPLETED without exit code; grace re-poll",
                    self._sandbox_id,
                )
                # Publish the in-hand terminal response for the duration of
                # the window: a waiter whose asyncio.wait_for deadline expires
                # mid-grace latches this instead of raising a spurious
                # SandboxTimeoutError for a completion we already observed.
                self._grace_pending_response = published = response
                await asyncio.sleep(EXIT_CODE_GRACE_POLL_INTERVAL_SECONDS)
                # Re-check after the sleep: a concurrent stop() or a terminal
                # latch by another coroutine (get_status, a timed-out waiter)
                # during the window makes the re-poll a pointless RPC.
                if self._stop_owned or self._is_stopping or self._is_done:
                    return response
                try:
                    # Literally one unretried Get on a short timeout: a bonus
                    # poll must not borrow the primary poll's retry budget or
                    # its transient-status loop and stall a wait whose answer
                    # is already in hand.
                    bonus = await self._get_sandbox_once(
                        rpc_timeout=EXIT_CODE_GRACE_RPC_TIMEOUT_SECONDS
                    )
                except CWSandboxError as e:
                    # Best-effort enrichment: the caller already holds a
                    # terminal response, so a failed bonus poll (e.g. a
                    # concurrent delete returning NOT_FOUND) must not fail
                    # the wait.
                    logger.debug(
                        "Sandbox %s grace re-poll failed (%s); keeping in-hand terminal response",
                        self._sandbox_id,
                        type(e).__name__,
                    )
                    return response
                # Adopt the bonus response only when it corrects the terminal
                # status or delivers a code. A stale non-terminal read must
                # not un-observe an already-observed completion.
                if (
                    bonus.sandbox_status
                    in (
                        sandbox_pb2.STATE_COMPLETED,
                        sandbox_pb2.STATE_FAILED,
                        sandbox_pb2.STATE_TERMINATED,
                    )
                    or _exit_code_from_info(bonus) is not None
                ):
                    response = bonus
            return response
        finally:
            # Clear only this loop's own publication: a cancelled sibling
            # grace window (e.g. stop() cancelling _running_task) must not
            # wipe the response the other shared poll task published.
            if published is not None and self._grace_pending_response is published:
                self._grace_pending_response = None

    async def _do_poll_running(self) -> None:
        """Poll until sandbox reaches a stable state and update instance fields.

        Used as the body of the shared _running_task so multiple concurrent
        waiters share a single polling loop instead of each hitting the API.
        Polls indefinitely, relying on external cancellation via stop() for
        termination. Per-waiter timeouts allow individual waiters to give up
        without killing the shared poll (asyncio.shield protects the task).

        Raises directly on FAILED/TERMINATED so all waiters see the same
        exception. This differs from _do_poll_complete which returns
        SandboxStatus for per-waiter raise_on_termination control.
        """
        assert self._sandbox_id is not None
        response = await self._poll_with_retry()
        response = await self._grace_repoll_for_exit_code(response)

        self._state = self._apply_sandbox_info(response, source="poll")
        self._status_updated_at = datetime.now(UTC)

        if isinstance(self._state, _Running):
            if not self._startup_recorded and self._start_accepted_at is not None:
                startup_time = time.monotonic() - self._start_accepted_at
                self._startup_recorded = True
                if self._session is not None:
                    self._session._record_startup_time(startup_time)
            logger.debug("Sandbox %s is running", self._sandbox_id)
        elif isinstance(self._state, _Stopping):
            logger.info(
                "Sandbox %s entered TERMINATING during startup, draining to terminal",
                self._sandbox_id,
            )
        elif isinstance(self._state, _Terminal):
            if self._state.status == SandboxStatus.FAILED:
                raise self._failed_error(self._sandbox_id, "failed to start")
            if self._state.status == SandboxStatus.TERMINATED:
                raise SandboxTerminatedError(f"Sandbox {self._sandbox_id} was terminated")
            logger.info("Sandbox %s completed during startup", self._sandbox_id)
        else:
            raise SandboxError(f"Unexpected sandbox status: {response.sandbox_status}")

    def _on_poll_task_done(self, task: asyncio.Task[None]) -> None:
        """Callback when _running_task completes.

        Retrieves and logs exceptions to prevent 'Task exception was never
        retrieved' warnings. Always clears the task reference so future
        waiters start a fresh poll instead of seeing a stale completed task.
        """
        exc = task.exception() if not task.cancelled() else None
        if exc is not None:
            logger.debug(
                "Polling task for sandbox %s failed: %s",
                self._sandbox_id,
                exc,
            )
        if self._running_task is task:
            self._running_task = None

    async def _wait_until_running_async(self, timeout: float | None = None) -> None:
        """Internal async: Wait until sandbox reaches RUNNING status.

        Multiple concurrent callers share a single polling task to avoid
        redundant GetSandbox API calls. asyncio.shield() prevents one
        caller's cancellation/timeout from killing the poll for others.

        Terminal states are handled without polling:
        - COMPLETED returns immediately (sandbox ran and finished).
        - FAILED raises SandboxFailedError.
        - TERMINATED raises SandboxTerminatedError.
        """
        if isinstance(self._state, _Terminal):
            self._raise_or_return_for_terminal(self._state)
            return
        if self._is_cancelled:
            raise SandboxNotRunningError(
                f"Sandbox {self._sandbox_id} was cancelled before starting"
            )
        if isinstance(self._state, _Running):
            return

        await self._ensure_started_async()
        effective_timeout = timeout if timeout is not None else self._request_timeout_seconds

        async with self._running_lock:
            if isinstance(self._state, _Terminal):
                self._raise_or_return_for_terminal(self._state)
                return
            if self._is_cancelled:
                raise SandboxNotRunningError(
                    f"Sandbox {self._sandbox_id} was cancelled before starting"
                )
            # Re-check after lock acquisition: another coroutine may have
            # completed polling between our first check and acquiring the lock.
            if isinstance(self._state, _Running):
                return
            if self._running_task is None:
                self._running_task = asyncio.create_task(self._do_poll_running())
                self._running_task.add_done_callback(self._on_poll_task_done)
            task = self._running_task

        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=effective_timeout)
        except TimeoutError:
            # The shared poll task may be holding an already-observed terminal
            # response while the exit-code grace re-poll defers the latch. A
            # deadline expiring inside that window must not convert an
            # observed completion into a timeout: latch the in-hand response
            # and resolve through the normal terminal policy.
            pending = self._grace_pending_response
            if pending is not None:
                self._state = self._apply_sandbox_info(pending, source="poll")
                self._status_updated_at = datetime.now(UTC)
            if isinstance(self._state, _Terminal):
                self._raise_or_return_for_terminal(self._state)
                return
            raise SandboxTimeoutError(
                f"Sandbox {self._sandbox_id} did not become ready within {effective_timeout}s"
            ) from None
        except asyncio.CancelledError:
            if self._stop_owned:
                raise SandboxNotRunningError(
                    f"Sandbox {self._sandbox_id} has been stopped"
                ) from None
            if (
                isinstance(self._state, _Terminal)
                and self._state.status == SandboxStatus.TERMINATED
            ):
                raise SandboxNotRunningError(
                    f"Sandbox {self._sandbox_id} has been stopped"
                ) from None
            raise

    async def _retry_post_stop_not_found(self) -> _SandboxView:
        """Retry ``Get`` for a bounded budget after a post-stop NOT_FOUND.

        Raises:
            SandboxTerminalStateUnavailableError: NOT_FOUND persists past
                the retry budget.
        """
        sandbox_id = self._sandbox_id
        deadline = time.monotonic() + NOT_FOUND_AFTER_STOP_RETRY_BUDGET_SECONDS
        retry_interval = DEFAULT_POLL_INTERVAL_SECONDS
        while True:
            now = time.monotonic()
            if now >= deadline:
                logger.info(
                    "Sandbox %s: NOT_FOUND past %.1fs retry budget; "
                    "surfacing terminal-state ambiguity to caller",
                    sandbox_id,
                    NOT_FOUND_AFTER_STOP_RETRY_BUDGET_SECONDS,
                )
                raise SandboxTerminalStateUnavailableError(
                    f"Stop succeeded for sandbox {sandbox_id}, but backend "
                    f"did not report terminal state within "
                    f"{NOT_FOUND_AFTER_STOP_RETRY_BUDGET_SECONDS:.1f}s. "
                    f"The terminal outcome (COMPLETED or FAILED) is not "
                    f"observable from the client."
                )
            # Sleep the retry interval, clamped by the remaining budget.
            await asyncio.sleep(min(retry_interval, deadline - now))
            try:
                return await self._poll_with_retry()
            except SandboxNotFoundError:
                retry_interval = min(
                    retry_interval * DEFAULT_POLL_BACKOFF_FACTOR,
                    DEFAULT_MAX_POLL_INTERVAL_SECONDS,
                )
                continue

    async def _do_poll_complete(self) -> SandboxStatus:
        """Poll until sandbox reaches terminal state and return the status.

        Used as the body of the shared _complete_task so multiple concurrent
        waiters share a single polling loop instead of each hitting the API.
        Returns SandboxStatus instead of raising, so each waiter can apply
        its own raise_on_termination policy. Since all waiters share a single
        shielded task, raising here would force all to see the same exception,
        preventing per-waiter raise_on_termination control.

        Polls indefinitely, relying on external cancellation via stop() for
        termination. Per-waiter timeouts allow individual waiters to give up
        without killing the shared poll (asyncio.shield protects the task).
        """
        assert self._sandbox_id is not None
        poll_interval = DEFAULT_POLL_INTERVAL_SECONDS
        while True:
            try:
                response = await self._poll_with_retry()
            except SandboxNotFoundError:
                # Post-stop NOT_FOUND is a narrow race: the backend persists
                # terminal state for stopped sandboxes, but its DB write may
                # not have committed yet when we poll. Retry briefly so the
                # backend can report its authoritative state.
                if not (self._stop_owned or (self._is_stopping and self._missing_ok_observe)):
                    raise
                # Defensive: if we somehow already hold a terminal state,
                # preserve it rather than let a transient NOT_FOUND replace
                # it. In the normal flow this cannot happen because the
                # outer loop returns on terminal states, but Stop-path code
                # may mutate self._state concurrently.
                if isinstance(self._state, _Terminal) and self._state.status in _TERMINAL_STATUSES:
                    return self._state.status
                response = await self._retry_post_stop_not_found()

            response = await self._grace_repoll_for_exit_code(response)
            self._state = self._apply_sandbox_info(response, source="poll")
            self._status_updated_at = datetime.now(UTC)

            if isinstance(self._state, _Terminal):
                status = self._state.status
                if status == SandboxStatus.COMPLETED:
                    logger.info("Sandbox %s completed", self._sandbox_id)
                elif status == SandboxStatus.TERMINATED:
                    logger.info("Sandbox %s was terminated", self._sandbox_id)
                return status

            # Still running - keep polling
            await asyncio.sleep(poll_interval)
            poll_interval = min(
                poll_interval * DEFAULT_POLL_BACKOFF_FACTOR,
                DEFAULT_MAX_POLL_INTERVAL_SECONDS,
            )

    def _on_complete_task_done(self, task: asyncio.Task[SandboxStatus]) -> None:
        """Callback when _complete_task completes.

        Retrieves and logs exceptions to prevent 'Task exception was never
        retrieved' warnings. Always clears the task reference so future
        waiters start a fresh poll instead of seeing a stale completed task.
        """
        exc = task.exception() if not task.cancelled() else None
        if exc is not None:
            logger.debug(
                "Complete-polling task for sandbox %s failed: %s",
                self._sandbox_id,
                exc,
            )
        if self._complete_task is task:
            self._complete_task = None

    async def _wait_until_complete_async(
        self,
        timeout: float | None = None,
        raise_on_termination: bool = True,
    ) -> None:
        """Internal async: Poll until sandbox reaches terminal state.

        Multiple concurrent callers share a single polling task to avoid
        redundant GetSandbox API calls. asyncio.shield() prevents one
        caller's cancellation/timeout from killing the poll for others.
        """
        await self._ensure_started_async()
        if self._is_cancelled:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")

        # Already terminal - apply raise policy and return
        if isinstance(self._state, _Terminal):
            self._raise_or_return_for_terminal(
                self._state, raise_on_termination=raise_on_termination
            )
            return

        effective_timeout = timeout if timeout is not None else self._request_timeout_seconds

        async with self._complete_lock:
            if self._is_cancelled:
                raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
            # Re-check after lock: another coroutine may have reached terminal.
            if isinstance(self._state, _Terminal):
                self._raise_or_return_for_terminal(
                    self._state, raise_on_termination=raise_on_termination
                )
                return
            if self._complete_task is None:
                self._complete_task = asyncio.create_task(self._do_poll_complete())
                self._complete_task.add_done_callback(self._on_complete_task_done)
            task = self._complete_task

        sandbox_id = self._sandbox_id
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=effective_timeout)
        except TimeoutError:
            # See the TimeoutError handler in _wait_until_running_async: a
            # deadline expiring inside the exit-code grace window latches the
            # in-hand terminal response instead of raising a spurious timeout.
            pending = self._grace_pending_response
            if pending is not None:
                self._state = self._apply_sandbox_info(pending, source="poll")
                self._status_updated_at = datetime.now(UTC)
            if isinstance(self._state, _Terminal):
                return self._raise_or_return_for_terminal(
                    self._state, raise_on_termination=raise_on_termination
                )
            raise SandboxTimeoutError(f"Timed out waiting for sandbox {sandbox_id}") from None
        except asyncio.CancelledError:
            # Stop can establish a terminal result while this shared poll
            # sleeps. Apply each waiter's own policy to that result.
            if task.cancelled() and isinstance(self._state, _Terminal):
                return self._raise_or_return_for_terminal(
                    self._state, raise_on_termination=raise_on_termination
                )
            if self._stop_owned:
                raise SandboxNotRunningError(f"Sandbox {sandbox_id} has been stopped") from None
            raise

        assert isinstance(self._state, _Terminal)
        self._raise_or_return_for_terminal(self._state, raise_on_termination=raise_on_termination)

    # Lifecycle methods

    def start(self) -> OperationRef[None]:
        """Send StartSandbox to backend, return OperationRef immediately.

        Does NOT wait for RUNNING status. Use wait() to block until ready.
        Call .result() to block until the start request is accepted and any
        needed share-token recovery finishes (15s overall, up to 5s per
        replay). A later call retries recovery on the same idempotent request
        without creating another sandbox.

        Returns:
            OperationRef[None]: Use .result() to block until acceptance and
                any needed share-token recovery finish.

        Examples:
            ```python
            sandbox = Sandbox(command="sleep", args=["infinity"])
            sandbox.start().result()
            print(f"Started sandbox: {sandbox.sandbox_id}")
            sandbox.wait()  # Block until RUNNING
            ```
        """

        async def _start_and_discard() -> None:
            await self._start_async()

        future = self._loop_manager.run_async(_start_and_discard())
        return OperationRef(future)

    def wait(self, timeout: float | None = None) -> Sandbox:
        """Wait for startup status.

        For example, this method can return normally when the sandbox is ``RUNNING``,
        ``TERMINATING``, or has already completed (``COMPLETED`` or ``UNSPECIFIED``).
        Before you start an operation that requires a running sandbox, check that
        ``status`` is ``SandboxStatus.RUNNING``.
        A normal return doesn't guarantee readiness.

        Args:
            timeout: Maximum seconds to wait. None means use default timeout.

        Returns:
            Self for method chaining. Check ``status`` to determine the current state.

        Raises:
            SandboxFailedError: If sandbox fails to start
            SandboxTerminatedError: If sandbox was terminated externally
            SandboxTimeoutError: If timeout expires

        Examples:
            ```python
            from cwsandbox import Sandbox, SandboxStatus

            sb = Sandbox.run("sleep", "infinity").wait()
            if sb.status == SandboxStatus.RUNNING:
                result = sb.exec(["echo", "ready"]).result()
            ```
        """
        self._loop_manager.run_sync(self._wait_until_running_async(timeout))
        return self

    def wait_until_complete(
        self,
        timeout: float | None = None,
        *,
        raise_on_termination: bool = True,
    ) -> OperationRef[Sandbox]:
        """Wait until sandbox reaches terminal state (COMPLETED/FAILED/TERMINATED).

        Returns an OperationRef that resolves when the sandbox reaches a terminal state.
        After resolving, returncode will be available when the backend
        recorded one (see the ``returncode`` property for the cases where it
        stays None).

        Args:
            timeout: Maximum seconds to wait. None means use default timeout.
            raise_on_termination: If True (default), raises SandboxTerminatedError
                when this client called stop() or the backend reports legacy
                TERMINATED status. External kills (infrastructure, lifetime limits,
                other clients) that result in COMPLETED are not detectable until
                the backend provides termination_reason metadata.
                Set to False to suppress SandboxTerminatedError entirely.

        Returns:
            OperationRef[Sandbox]: Use .result() to block or await in async contexts.

        Raises:
            SandboxTimeoutError: If timeout expires
            SandboxTerminatedError: If sandbox was stopped by this client or
                reported as TERMINATED by backend (and raise_on_termination=True)
            SandboxFailedError: If sandbox failed

        Note:
            ``poll_retry_budget_seconds`` is a hard sub-timeout inside the
            user's ``timeout`` parameter. A 30s retry budget with a 300s user
            timeout can surface budget-exhaustion errors around 30s. Callers
            that want longer retry should configure
            ``poll_retry_budget_seconds`` accordingly.

        Examples:
            ```python
            sb = Sandbox.run("python", "-c", "print('done')")
            sb.wait_until_complete().result()
            print(f"Exit code: {sb.returncode}")
            ```
        """

        async def _wait() -> Sandbox:
            await self._wait_until_complete_async(timeout, raise_on_termination)
            return self

        future = self._loop_manager.run_async(_wait())
        return OperationRef(future)

    def __await__(self) -> Generator[Any, None, Sandbox]:
        """Make sandbox awaitable - await sandbox waits until RUNNING.

        Routes through _loop_manager to avoid cross-event-loop issues.
        Auto-starts if not already started.

        Examples:
            ```python
            sb = Sandbox.run("sleep", "infinity")
            await sb  # Wait until RUNNING
            result = await sb.exec(["echo", "hello"])
            ```
        """

        async def _await_running() -> Sandbox:
            await self._ensure_started_async()
            await self._wait_until_running_async()
            return self

        future = self._loop_manager.run_async(_await_running())
        return asyncio.wrap_future(future).__await__()

    async def _await_terminal_after_stop(self) -> None:
        """Ensure a complete-polling task is running and wait for terminal state.

        Shared by both the Stop-RPC path and the already-stopping path so that
        stop().result() always resolves only after the sandbox reaches a
        terminal state (COMPLETED or FAILED).
        """
        async with self._complete_lock:
            if isinstance(self._state, _Terminal):
                return
            if self._complete_task is None:
                self._complete_task = asyncio.create_task(self._do_poll_complete())
                self._complete_task.add_done_callback(self._on_complete_task_done)
            task = self._complete_task

        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            pass

    async def _wait_for_stop_snapshots(self) -> None:
        """Confirm the remaining IDs under _start_lock, without replaying the stop."""
        snapshots = self._stop_snapshots
        if snapshots is None:
            return
        if snapshots.failed is not None:
            raise _snapshot_failure(snapshots.failed)
        for snapshot_id in snapshots.pending:
            await self._ensure_client()
            assert self._stub is not None
            settled = await _wait_for_snapshot_via_stub(
                self._stub,
                snapshot_id,
                auth_metadata=self._auth_metadata,
                timeout=DEFAULT_FSS_STOP_TIMEOUT_SECONDS,
            )
            if settled.status == FileSystemSnapshotStatus.FAILED:
                self._stop_snapshots = replace(snapshots, failed=settled)
                raise _snapshot_failure(settled)
            snapshots = replace(snapshots, ready_count=snapshots.ready_count + 1)
            self._stop_snapshots = snapshots

    async def _do_stop(
        self,
        *,
        snapshot_on_stop: bool = False,
        snapshot_scope: ResourceScope | None = None,
        graceful_shutdown_seconds: float = DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
        missing_ok: bool = False,
        wait_for_ready: bool = True,
        request_id: str | None = None,
    ) -> None:
        """Body of the shared _stop_task: send Stop RPC, poll to terminal, cleanup.

        Only the first caller's parameters (snapshot_on_stop, snapshot_scope,
        graceful_shutdown_seconds, wait_for_ready, request_id) are used.
        Later stop() calls join the existing task.
        """
        sent_rpc = False
        self._stop_endpoint_share_token_recovery()

        # Acquire _start_lock to serialize with startup, not in-flight recovery.
        async with self._start_lock:
            if self._is_done:
                return
            if self._is_stopping:
                # Already draining (e.g. background poll saw TERMINATING).
                # Skip the Stop RPC but fall through to await terminal.
                logger.debug(
                    "Sandbox %s already stopping, waiting for terminal",
                    self._sandbox_id,
                )
                if missing_ok:
                    # Widen the NOT_FOUND retry gate in _do_poll_complete so
                    # the observe-only waiter treats NOT_FOUND as a race and
                    # retries briefly for an authoritative terminal state,
                    # rather than propagating SandboxNotFoundError.
                    self._missing_ok_observe = True
            elif self._sandbox_id is None:
                self._state = _NotStarted(cancelled=True)
                return
            else:
                sandbox_id = self._sandbox_id
                prev = self._state

                await self._ensure_client()
                assert self._stub is not None

                # The backend runs a snapshot-on-stop in two sequential phases:
                # it archives the mount (bounded by max_timeout_seconds, the FSS
                # default) and THEN deletes the pod (bounded by
                # graceful_shutdown_seconds). max_timeout_seconds bounds only the
                # archive; the client deadline must cover BOTH phases, so it is
                # the sum (see client_deadline below) — not max_timeout alone.
                # A plain stop has no archive phase and stays bounded by graceful
                # shutdown.
                grace_seconds = (
                    math.ceil(graceful_shutdown_seconds)
                    if graceful_shutdown_seconds > 0
                    else int(graceful_shutdown_seconds)
                )
                if snapshot_on_stop:
                    max_timeout = int(DEFAULT_FSS_STOP_TIMEOUT_SECONDS)
                    client_deadline = (
                        max_timeout + grace_seconds + int(DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS)
                    )
                else:
                    max_timeout = grace_seconds + int(DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS)
                    client_deadline = max_timeout + int(DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS)
                # The renamed proto field is file_system_snapshot_on_stop;
                # wait_for_ready/request_id are only valid alongside it,
                # so only send them when a snapshot is requested.
                snapshot_volumes: list[str] = []
                if snapshot_on_stop:
                    if not self._scratch_volume_names:
                        raise SandboxSnapshotError(
                            "Cannot snapshot on stop: sandbox has no known scratch volumes",
                            file_system_snapshot_id=None,
                        )
                    snapshot_volumes = list(self._scratch_volume_names)
                request = sandbox_pb2.DeleteSandboxRequest(
                    sandbox_id=sandbox_id,
                    grace_period_seconds=grace_seconds,
                    snapshot_volumes=snapshot_volumes,
                    snapshot_scope=_scope_to_proto(snapshot_scope),
                    allow_missing=bool(missing_ok),
                )
                if snapshot_on_stop and request_id:
                    request.request_id = request_id

                # Send Stop RPC first, then update state on success. A plain
                # stop retries transient UNAVAILABLE; a snapshot-on-stop never
                # does (replaying it could archive twice or lose the IDs).
                stub = self._stub
                attempts = 0

                async def _attempt(rpc_timeout: float) -> Any:
                    nonlocal attempts
                    attempts += 1
                    return await stub.DeleteSandbox(
                        request,
                        timeout=rpc_timeout,
                        metadata=self._auth_metadata,
                    )

                def _finish_terminal_stop() -> None:
                    # Both a confirmed exit and accepted absence finish this
                    # stop. Only synthesize TERMINATED if no poll saw an exit.
                    self._stop_owned = True
                    if not self._is_done:
                        self._state = _Terminal(
                            sandbox_id=sandbox_id,
                            status=SandboxStatus.TERMINATED,
                            runner_id=(prev.runner_id if isinstance(prev, (_Running,)) else None),
                            runner_group_id=(
                                prev.runner_group_id if isinstance(prev, (_Running,)) else None
                            ),
                            started_at=(prev.started_at if isinstance(prev, (_Running,)) else None),
                        )
                    if self._complete_task is not None and not self._complete_task.done():
                        self._complete_task.cancel()
                    if self._running_task is not None and not self._running_task.done():
                        self._running_task.cancel()

                async def _reconcile(remaining: float) -> sandbox_pb2.DeleteSandboxResponse | None:
                    # A broken socket can lose the reply after the delete committed.
                    # Retry only if a fresh read confirms an active sandbox.
                    if self._is_done:
                        return sandbox_pb2.DeleteSandboxResponse()
                    try:
                        info = await self._get_sandbox_once(
                            rpc_timeout=min(self._poll_rpc_timeout_seconds, remaining)
                        )
                    except SandboxNotFoundError:
                        # A missing read is not a second delete. A concurrent
                        # poll may already have the authoritative exit.
                        if self._is_done or missing_ok:
                            return sandbox_pb2.DeleteSandboxResponse()
                        raise
                    state = SandboxStatus.from_proto(info.sandbox_status)
                    if state == SandboxStatus.UNSPECIFIED:
                        raise SandboxProtocolError(
                            "Cannot confirm sandbox state after lost stop reply"
                        )
                    if state in _TERMINAL_STATUSES:
                        self._state = self._apply_sandbox_info(info)
                        self._status_updated_at = datetime.now(UTC)
                    if self._is_done or self._is_stopping or state == SandboxStatus.TERMINATING:
                        return sandbox_pb2.DeleteSandboxResponse(sandbox=info._sandbox)
                    return None

                try:
                    response = await _retry_transient_unavailable(
                        _attempt,
                        timeout=client_deadline,
                        reconcile=None if snapshot_on_stop else _reconcile,
                        operation="Stop sandbox",
                        enabled=not snapshot_on_stop,
                        # Never retry on a channel replaced during backoff.
                        still_valid=lambda: self._stub is stub,
                    )
                except grpc.RpcError as e:
                    parsed = parse_error_info(e)
                    # NOT_FOUND on a retry: an earlier attempt likely stopped it
                    # before its response was lost. Treat as stopped, exactly
                    # like missing_ok=True.
                    if (missing_ok or attempts > 1) and is_not_found(
                        e, parsed, CWSANDBOX_SANDBOX_NOT_FOUND
                    ):
                        if snapshot_on_stop:
                            raise SnapshotOnStopConflictError(
                                "Cannot snapshot on stop: sandbox was not found.",
                                file_system_snapshot_id=None,
                            ) from e
                        logger.debug(
                            "Sandbox %s not found during stop (missing_ok=%s, attempt=%d)",
                            sandbox_id,
                            missing_ok,
                            attempts,
                        )
                        _finish_terminal_stop()
                        return
                    if (
                        snapshot_on_stop
                        and parsed is not None
                        and parsed.domain == CWSANDBOX_ERROR_DOMAIN
                        and parsed.reason == CWSANDBOX_INVALID_REQUEST
                    ):
                        raise SnapshotOnStopConflictError(
                            "Cannot snapshot on stop: the server rejected "
                            "allow_missing together with snapshot_volumes "
                            "(sandbox missing, or the combination is invalid).",
                            file_system_snapshot_id=None,
                            reason=parsed.reason,
                        ) from e
                    raise _translate_rpc_error(
                        e, sandbox_id=sandbox_id, operation="Stop sandbox"
                    ) from e

                # A recovery read or concurrent poll can confirm an exit
                # while the stop is pending. Wake shared waiters before
                # closing their channel, keeping that terminal state intact.
                if not snapshot_on_stop and self._is_done:
                    _finish_terminal_stop()
                    return

                # Capture snapshot IDs produced by snapshot-on-delete, if any.
                snapshot_ids = tuple(getattr(response, "file_system_snapshot_ids", ()) or ())
                if snapshot_ids:
                    self._stop_snapshots = _StopSnapshots(
                        snapshot_ids, _effective_snapshot_scope(snapshot_scope)
                    )

                response_has_sandbox = hasattr(response, "HasField") and response.HasField(
                    "sandbox"
                )
                if missing_ok and not response_has_sandbox and not snapshot_ids:
                    if snapshot_on_stop:
                        raise SnapshotOnStopConflictError(
                            "Cannot snapshot on stop: sandbox was not found.",
                            file_system_snapshot_id=None,
                        )
                    _finish_terminal_stop()
                    logger.debug(
                        "Sandbox %s already absent during stop (missing_ok=True)",
                        sandbox_id,
                    )
                    return

                self._state = _Stopping(
                    sandbox_id=sandbox_id,
                    runner_id=(prev.runner_id if isinstance(prev, (_Running,)) else None),
                    runner_group_id=(
                        prev.runner_group_id if isinstance(prev, (_Running,)) else None
                    ),
                    started_at=(prev.started_at if isinstance(prev, (_Running,)) else None),
                )
                self._stop_owned = True
                sent_rpc = True
                logger.info("Sandbox %s stop accepted, draining", sandbox_id)
                if snapshot_on_stop and wait_for_ready:
                    await self._wait_for_stop_snapshots()

        # Cancel the running poll only when we sent the Stop RPC.
        # In the observe-only path (_is_stopping), the poll already
        # completed naturally when the background poller saw TERMINATING.
        if sent_rpc and self._running_task is not None and not self._running_task.done():
            self._running_task.cancel()
            self._running_task = None

        await self._await_terminal_after_stop()

    def _on_stop_task_done(self, task: asyncio.Task[None]) -> None:
        """Clear _stop_task reference when task completes."""
        exc = task.exception() if not task.cancelled() else None
        if exc is not None:
            logger.debug(
                "Stop task for sandbox %s failed: %s",
                self._sandbox_id,
                exc,
            )
        if self._stop_task is task:
            self._stop_task = None
            self._stop_snapshot_scope = None

    def _reject_unsatisfiable_snapshot_on_stop(
        self, scope: ResourceScope = ResourceScope.TENANT_ORG
    ) -> None:
        """Raise if a ``snapshot_on_stop=True`` request cannot be honored.

        Must be called while holding ``_stop_lock``. ``stop()`` coalesces
        callers onto one shared stop task, so a snapshot-on-stop is honorable
        only when this caller will own a fresh stop (creating the task) or when
        it joins a stop that is itself a snapshot-on-stop. Every other state
        means the sandbox is, or is about to be, torn down without archiving
        the mount: joining would silently drop the snapshot. A sandbox that
        was never started has no mount to archive, so it is left to the normal
        no-op path rather than raising here.
        """
        if self._is_done:
            if self._is_cancelled:
                return
            if self._stop_snapshots is None:
                raise SnapshotOnStopConflictError(
                    "Cannot snapshot on stop: sandbox has already stopped."
                )
            # Cleanup can finish after an archive fails. Termination alone
            # says nothing about the outcome of that archive.
            existing_scope = self._stop_snapshots.scope
            if existing_scope == scope and self._stop_snapshots.failed is not None:
                raise _snapshot_failure(self._stop_snapshots.failed)
        elif self._stop_task is not None and not self._stop_task.done():
            if self._stop_snapshot_scope is None:
                raise SnapshotOnStopConflictError(
                    "Cannot snapshot on stop: a plain stop is already in progress for this sandbox."
                )
            existing_scope = self._stop_snapshot_scope
        elif self._is_stopping:
            raise SnapshotOnStopConflictError(
                "Cannot snapshot on stop: sandbox is already terminating."
            )
        else:
            return

        if existing_scope != scope:
            raise SnapshotOnStopConflictError(
                "Cannot snapshot on stop: a stop with a different snapshot scope already started."
            )

    async def _stop_async(
        self,
        *,
        snapshot_on_stop: bool = False,
        snapshot_scope: ResourceScope | None = None,
        graceful_shutdown_seconds: float = DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
        missing_ok: bool = False,
        wait_for_ready: bool = True,
        request_id: str | None = None,
    ) -> None:
        """Internal async: Stop the sandbox using shared _stop_task pattern.

        First caller creates the task; later callers join it.
        """

        async def run_stop() -> None:
            # The task owns its channels. A previous caller must not close a
            # new stop's channel after its own task has already finished.
            try:
                await self._do_stop(
                    snapshot_on_stop=snapshot_on_stop,
                    snapshot_scope=snapshot_scope,
                    graceful_shutdown_seconds=graceful_shutdown_seconds,
                    missing_ok=missing_ok,
                    wait_for_ready=wait_for_ready,
                    request_id=request_id,
                )
            finally:
                await self._cleanup_channels_async(deregister=self._stop_owned)

        async with self._stop_lock:
            effective_scope = (
                _effective_snapshot_scope(snapshot_scope) if snapshot_on_stop else None
            )
            if effective_scope is not None:
                self._reject_unsatisfiable_snapshot_on_stop(effective_scope)
            if self._sandbox_id is None and not self._is_stopping:
                self._state = _NotStarted(cancelled=True)
                return

            task = self._stop_task
            if task is None or task.done():
                if self._is_done:
                    task = None
                else:
                    self._stop_snapshot_scope = effective_scope
                    task = asyncio.create_task(run_stop())
                    self._stop_task = task
                    task.add_done_callback(self._on_stop_task_done)

        if task is not None:
            try:
                await asyncio.shield(task)
            except SandboxNotFoundError:
                # A joiner can opt into missing_ok even if the owner did not.
                if missing_ok:
                    return
                raise

        # A previous wait may have timed out, or the caller that started
        # this stop may have opted out of waiting for the archives.
        if (
            snapshot_on_stop
            and wait_for_ready
            and self._stop_snapshots
            and self._stop_snapshots.pending
        ):
            async with self._start_lock:
                try:
                    await self._wait_for_stop_snapshots()
                finally:
                    await self._close_channels_async()

    def stop(
        self,
        *,
        snapshot_on_stop: bool = False,
        snapshot_scope: ResourceScope | str | None = None,
        graceful_shutdown_seconds: float = DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
        missing_ok: bool = False,
        wait_for_ready: bool = True,
        request_id: str | None = None,
    ) -> OperationRef[None]:
        """Stop sandbox, return OperationRef immediately.

        The sandbox transitions through TERMINATING (grace period draining)
        before reaching a terminal state (COMPLETED or FAILED). The returned
        OperationRef resolves when the backend confirms a terminal state, not
        just when the stop RPC succeeds.

        Multiple callers share the same underlying stop task: the first caller
        creates it, subsequent callers join it. A ``snapshot_on_stop=True``
        request that would join (or observe) a stop that is not capturing a
        snapshot, because the sandbox is already stopping, already stopped, or
        a plain ``stop()`` is already in flight, raises
        ``SnapshotOnStopConflictError`` instead of silently completing without
        an archive. Plain stops always coalesce.

        Cancelling one caller leaves the shared stop running. The shared
        task closes its channels and deregisters the sandbox from its
        session when this client owns the stop.

        Args:
            snapshot_on_stop: If True, capture a file-system snapshot (FSS) of
                the configured mount before shutdown. The resulting snapshot ID
                is available via the ``file_system_snapshot_id`` property after
                the returned OperationRef resolves. Requires the sandbox to have
                been started with a ``file_system_snapshot`` mount and the org to
                be enabled for FSS. Raises ``SnapshotOnStopConflictError`` if a
                stop is already in progress that will not capture a snapshot.
            snapshot_scope: Visibility for all snapshots taken on stop. Requires
                ``snapshot_on_stop=True``. Defaults to ``tenant_org``, even after
                restoring a private snapshot. Only the sandbox owner can request
                ``user``. Joining a stop with a different scope raises
                ``SnapshotOnStopConflictError``.
            graceful_shutdown_seconds: Time to wait for graceful shutdown. With
                ``snapshot_on_stop=True`` this is the post-archive pod-delete
                grace, applied *after* the snapshot completes, so the client
                deadline covers the archive budget plus this grace. In v1,
                ``grace_period_seconds=0`` means immediate termination (no
                backend grace substitute). The backend caps this at 300s for
                snapshot-on-stop.
            missing_ok: If True, suppress SandboxNotFoundError when the
                sandbox does not exist. With ``snapshot_on_stop=True`` the
                flag is still sent as ``allow_missing``; a missing sandbox
                or a server reject of that combination raises
                ``SnapshotOnStopConflictError`` rather than succeeding
                with no archive.
            wait_for_ready: When ``snapshot_on_stop`` is True, block until the
                snapshots reach READY or one fails. After the sandbox stops,
                retrying with the same scope resumes any unfinished wait
                without requesting another snapshot. Ignored when
                ``snapshot_on_stop`` is False.
            request_id: Optional client-supplied key to deduplicate the
                snapshot-on-stop request on retries. Ignored when
                ``snapshot_on_stop`` is False.

        Returns:
            OperationRef[None]: Use .result() to block until terminal.
            Raises SandboxError on failure, SandboxNotFoundError if not found
            (unless missing_ok=True).

        Examples:
            ```python
            sb.stop().result()  # Block until terminal (COMPLETED/FAILED)

            # Ignore if already deleted
            sb.stop(missing_ok=True).result()

            # Snapshot the configured mount on stop, then read the ID
            sb.stop(snapshot_on_stop=True).result()
            file_system_snapshot_id = sb.file_system_snapshot_id

            # wait_until_complete() after stop() resolves when terminal
            sb.stop()
            sb.wait_until_complete().result()  # Polls through TERMINATING
            ```
        """
        if snapshot_scope is not None and not snapshot_on_stop:
            raise ValueError("snapshot_scope requires snapshot_on_stop=True")
        scope = ResourceScope(snapshot_scope) if snapshot_scope is not None else None
        future = self._loop_manager.run_async(
            self._stop_async(
                snapshot_on_stop=snapshot_on_stop,
                snapshot_scope=scope,
                graceful_shutdown_seconds=graceful_shutdown_seconds,
                missing_ok=missing_ok,
                wait_for_ready=wait_for_ready,
                request_id=request_id,
            )
        )
        return OperationRef(future)

    async def _snapshot_async(
        self,
        *,
        wait_for_ready: bool,
        request_id: str | None,
        scope: ResourceScope | str | None = None,
        retry_budget_seconds: float | None = None,
    ) -> FileSystemSnapshot:
        """Internal async: create a mid-life snapshot and return its record."""
        proto_scope = _scope_to_proto(scope)
        await self._ensure_started_async()
        # Snapshotting requires a running sandbox (the backend archives the live
        # mount), so wait for RUNNING like exec/read_file/write_file do; calling
        # on a just-started sandbox would otherwise race startup.
        await self._wait_until_running_async()
        await self._ensure_client()
        assert self._stub is not None
        assert self._sandbox_id is not None
        stub = self._stub
        sandbox_id = self._sandbox_id

        # wait_for_ready blocks on the runner archive, so the client deadline
        # must be generous; otherwise the create RPC returns promptly.
        create_timeout = (
            DEFAULT_FSS_STOP_TIMEOUT_SECONDS + DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS
            if wait_for_ready
            else self._request_timeout_seconds
        )
        # When blocking on the archive, also bound the server-side wait (mirror
        # snapshot-on-stop) so the backend's own default request ceiling cannot
        # cut a large snapshot short before the client's FSS deadline.
        # Generate an idempotency key when the caller didn't supply one so a
        # retried create (after a transient failure that may have already
        # committed server-side) dedups instead of creating a second snapshot.
        names = self._scratch_volume_names
        if len(names) > 1:
            raise SandboxSnapshotError(
                "snapshot() cannot choose among multiple scratch volumes "
                f"({', '.join(names)}); start the sandbox with a single volume",
                file_system_snapshot_id=None,
            )
        effective_request_id = request_id or uuid.uuid4().hex
        return await _retry_transient_rpc(
            lambda: _create_snapshot_via_stub(
                stub,
                sandbox_id,
                request_id=effective_request_id,
                wait_for_ready=wait_for_ready,
                auth_metadata=self._auth_metadata,
                timeout=create_timeout,
                scratch_volume_name=names[0] if names else None,
                scope=proto_scope,
            ),
            budget_seconds=(
                DEFAULT_FSS_RETRY_BUDGET_SECONDS
                if retry_budget_seconds is None
                else retry_budget_seconds
            ),
            operation="Create file-system snapshot",
            # The create timeout is the snapshot's ceiling (it blocks on the
            # archive), so a client DEADLINE_EXCEEDED is the ceiling being hit,
            # not a transient blip. Treat it as terminal — retrying would run a
            # second full-length attempt and overrun the ceiling (~2x). Genuine
            # transients (unavailability/resource-exhaustion/throttle) still
            # retry. The snapshot may still finish server-side; the caller can
            # poll get_snapshot().
            non_retryable=(SandboxRequestTimeoutError,),
        )

    def snapshot(
        self,
        *,
        wait_for_ready: bool = True,
        request_id: str | None = None,
        scope: ResourceScope | str | None = None,
        retry_budget_seconds: float | None = None,
    ) -> OperationRef[str]:
        """Capture a file-system snapshot (FSS) of the configured mount.

        Snapshots the directory configured via ``file_system_snapshot`` on the
        running sandbox, without stopping it. Starts the sandbox first if it has
        not been started. Restore the snapshot into a new sandbox via
        ``Sandbox.run(file_system_snapshot=FileSystemSnapshotOptions(...,
        file_system_snapshot_id=<id>))``.

        Requires the sandbox to have been started with a ``file_system_snapshot``
        mount and the organization to be enabled for FSS.

        Prefer ``create_snapshot()`` in new code: it takes the same arguments
        and returns the full ``FileSystemSnapshot`` record instead of the ID.

        Args:
            scope: Defaults to ``tenant_org``, even after restoring a private
                snapshot. Only the sandbox owner can request ``user`` to restrict
                restore to their identity. Reuse the same scope on retries.
            wait_for_ready: Block until the snapshot reaches READY (or FAILED)
                before returning. When False, returns once the snapshot is
                created (likely still CREATING).
            request_id: Optional client-supplied key to deduplicate the
                request on retries. Reuse it when retrying an ambiguous failure.
            retry_budget_seconds: Budget for retrying transient RPC failures,
                in seconds. Defaults to 30; zero disables retries. Must be
                finite and nonnegative. This is separate from the archive
                timeout: an in-flight snapshot can outlive the retry budget.

        Returns:
            OperationRef[str]: Use .result() to block (or await) for the new
            snapshot's ID. Use ``create_snapshot()`` to get the full record
            (status, size, timestamps) from the same call.

        Raises:
            SandboxSnapshotError: If the snapshot fails (see subclasses for
                ``NOT_SUPPORTED`` when the org is not enabled, quota/size, etc.).

        Examples:
            ```python
            with Sandbox.run(
                file_system_snapshot=FileSystemSnapshotOptions(mount_path="/workspace"),
            ) as sb:
                sb.exec(["sh", "-c", "echo hi > /workspace/note.txt"]).result()
                snapshot_id = sb.snapshot().result()
            ```
        """
        _validate_snapshot_retry_budget(retry_budget_seconds)

        async def _snapshot_id() -> str:
            snap = await self._snapshot_async(
                scope=scope,
                wait_for_ready=wait_for_ready,
                request_id=request_id,
                retry_budget_seconds=retry_budget_seconds,
            )
            return snap.file_system_snapshot_id

        return OperationRef(self._loop_manager.run_async(_snapshot_id()))

    def create_snapshot(
        self,
        *,
        wait_for_ready: bool = True,
        request_id: str | None = None,
        scope: ResourceScope | str | None = None,
        retry_budget_seconds: float | None = None,
    ) -> OperationRef[FileSystemSnapshot]:
        """Capture a file-system snapshot (FSS) and return its record.

        Snapshots the configured scratch volume (``volumes=`` or
        ``file_system_snapshot``) on the running sandbox, without stopping it.
        Starts the sandbox first if it has not been started. Restore the
        snapshot into a new sandbox via
        ``Sandbox.run(file_system_snapshot=FileSystemSnapshotOptions(...,
        file_system_snapshot_id=<id>))``.

        Requires the sandbox to have been started with a single scratch volume
        and the organization to be enabled for FSS.

        Args:
            scope: Defaults to ``tenant_org``, even after restoring a private
                snapshot. Only the sandbox owner can request ``user`` to restrict
                restore to their identity. Reuse the same scope on retries.
            wait_for_ready: Block until the snapshot reaches READY (or FAILED)
                before returning. When True, returns the READY record. When
                False, returns the record from the create call (likely still
                CREATING); poll ``Sandbox.get_snapshot(id)`` for later status.
            request_id: Optional client-supplied key to deduplicate the
                request on retries. Reuse it when retrying an ambiguous failure.
            retry_budget_seconds: Budget for retrying transient RPC failures,
                in seconds. Defaults to 30; zero disables retries. Must be
                finite and nonnegative. This is separate from the archive
                timeout: an in-flight snapshot can outlive the retry budget.

        Returns:
            OperationRef[FileSystemSnapshot]: Use .result() to block (or await)
            for the snapshot record (ID, status, size, source sandbox,
            timestamps).

        Raises:
            SandboxSnapshotError: If the snapshot fails (see subclasses for
                ``NOT_SUPPORTED`` when the org is not enabled, quota/size, etc.).

        Examples:
            ```python
            with Sandbox.run(
                file_system_snapshot=FileSystemSnapshotOptions(mount_path="/workspace"),
            ) as sb:
                sb.exec(["sh", "-c", "echo hi > /workspace/note.txt"]).result()
                snap = sb.create_snapshot().result()
                print(snap.file_system_snapshot_id, snap.status, snap.size_bytes)
            ```
        """
        _validate_snapshot_retry_budget(retry_budget_seconds)
        future = self._loop_manager.run_async(
            self._snapshot_async(
                scope=scope,
                wait_for_ready=wait_for_ready,
                request_id=request_id,
                retry_budget_seconds=retry_budget_seconds,
            )
        )
        return OperationRef(future)

    async def _update_network_async(
        self,
        network: NetworkOptions | Mapping[str, Any],
        *,
        update_mask: Sequence[str] | None,
        etag: str | None,
    ) -> NetworkConfig:
        """Internal async: update the bound NetworkConfig, then refresh status."""
        await self._ensure_started_async()
        await self._wait_until_running_async()
        if self._network_config_id is None:
            await self._get_status_async()
        if self._network_config_id is None:
            raise SandboxError(
                f"Sandbox {self._sandbox_id} has no NetworkConfig, so its network "
                "cannot be changed live (the backend did not report one)"
            )
        config = await _update_network_config_async(
            self._network_config_id,
            network,
            update_mask=update_mask,
            etag=etag,
            base_url=self._base_url,
            timeout_seconds=self._request_timeout_seconds,
            auth=self._auth,
        )
        # The update already succeeded; a failed echo refresh must not hide
        # that. effective_* catches up on the next get_status().
        try:
            await self._get_status_async()
        except CWSandboxError as exc:
            logger.debug("Status refresh after network update failed: %s", exc)
        return config

    def update_network(
        self,
        network: NetworkOptions | Mapping[str, Any],
        *,
        update_mask: Sequence[str] | None = None,
        etag: str | None = None,
    ) -> OperationRef[NetworkConfig]:
        """Change this sandbox's network policy while it runs.

        Updates the sandbox's bound ``NetworkConfig`` and returns once the
        runner has applied it. Starts the sandbox first if needed and waits
        for RUNNING. Then refreshes ``effective_egress`` / ``effective_ingress``
        / ``effective_dns_egress`` / ``dns_egress_names`` from the backend.

        Only the fields in the update mask change. By default that is every
        field set (not None) on ``network``: ``NetworkOptions(egress=[])``
        clears egress to the policy default and leaves ingress alone. Leave
        ``dns_egress`` as None to keep the current DNS mode.

        Args:
            network: Fields to write (``NetworkOptions`` or dict).
            update_mask: Explicit paths (``"egress"``, ``"ingress"``,
                ``"deny_egress"``, ``"deny_ingress"``, ``"dns_egress"``, or
                ``"*"`` for all five). ``[]`` is a no-op.
            etag: Reject the update if the config changed since this etag was
                read (``NetworkConfigEtagMismatchError``). Get it from
                ``NetworkConfig.get(sb.network_config_id)``.

        Returns:
            OperationRef[NetworkConfig]: the stored document after the update.

        Raises:
            NetworkConfigError: Update rejected (see subclasses).
            DNSEgressUnavailableError: A new hostname cannot be served yet;
                retried within the transient budget first.
            SandboxError: ``CWSANDBOX_INVALID_REQUEST`` when the change is
                outside the runner policy, adds the first hostname to a sandbox
                that cannot add one live, or the runner cannot update networks
                live (``SandboxValidationError`` when the backend names fields).
                The stored config is left unchanged.

        Examples:
            ```python
            with Sandbox.run() as sb:
                sb.update_network(
                    NetworkOptions(egress=[EgressRule(dns_name="pypi.org")])
                ).result()
                sb.exec(["pip", "install", "requests"]).result()
                sb.update_network(NetworkOptions(egress=[])).result()
            ```
        """
        future = self._loop_manager.run_async(
            self._update_network_async(network, update_mask=update_mask, etag=etag)
        )
        return OperationRef(future)

    async def _stream_logs_async(
        self,
        output_queue: asyncio.Queue[str | Exception | None],
        *,
        follow: bool = False,
        tail_lines: int | None = None,
        since_time: datetime | None = None,
        timestamps: bool = False,
        timeout_seconds: float | None = None,
        container: str | None = None,
        resume: LogCursor | None = None,
    ) -> None:
        """Stream PID-1 logs via v1 unary StreamLogs → LogEntry server stream."""
        inner_exit_clean = False
        try:
            await self._ensure_started_async()
            if self._sandbox_id is None:
                raise SandboxNotRunningError("No sandbox is running")
            if (self._is_stopping or self._is_done) and follow:
                raise SandboxNotRunningError(
                    f"Sandbox {self._sandbox_id} is terminating"
                    " (follow=True requires a running sandbox)"
                )
            if not self._is_done and not self._is_stopping:
                await self._wait_until_running_async()

            sandbox_id = self._sandbox_id
            assert sandbox_id is not None

            if since_time is not None and since_time.tzinfo is None:
                raise ValueError("since_time must be timezone-aware; naive datetimes are rejected")

            session_id = resume.session_id if resume is not None else ""
            last_offset = resume.offset if resume is not None else 0
            # A stream started from a caller cursor never re-inits fresh: that
            # would drop the original timestamps/container and replay or skip
            # lines, so session loss is raised as SandboxLogResumeError.
            caller_resumed = resume is not None
            # Cursor of the last line handed to the reader (reader.cursor).
            # Resume errors carry it so the two always match.
            last_line_cursor = resume
            pending = bytearray()
            attempt = 0
            done = False
            last_transport_error: grpc.aio.AioRpcError | None = None
            delivered_any = False

            while not done and attempt < STREAMING_RESUME_MAX_ATTEMPTS:
                is_resume = bool(session_id)
                prepared = await self._prepare_data_plane_call(
                    sandbox_pb2.SANDBOX_DATA_PERMISSION_STREAM_LOGS,
                    streaming=True,
                    allow_terminal=True,
                )
                stub = prepared.stub

                request = sandbox_pb2.StreamLogsRequest(
                    sandbox_id=sandbox_id,
                    follow=follow,
                )
                _set_request_container(request, container)
                if is_resume:
                    request.resume_log_session_id = session_id
                    request.resume_log_offset = last_offset
                else:
                    # Fresh init on a stream started without resume (first
                    # attempt or after SESSION_NOT_FOUND / REPLAY_GAP /
                    # runner loss). Re-send timestamps so
                    # formatting survives a session reset. Re-send the
                    # caller window until any data arrives; after that,
                    # follow mode advances since_time to now to avoid
                    # replaying hours of logs (a small gap is accepted).
                    request.timestamps = timestamps
                    if tail_lines is not None:
                        request.tail_lines = tail_lines
                    if since_time is not None:
                        ts = timestamp_pb2.Timestamp()
                        ts.FromDatetime(since_time)
                        request.since_time.CopyFrom(ts)

                grpc_timeout = timeout_seconds if not follow else None
                try:
                    call = stub.StreamLogs(
                        request,
                        metadata=prepared.metadata,
                        **({"timeout": grpc_timeout} if grpc_timeout is not None else {}),
                    )
                except BaseException:
                    await prepared.release(discard=True)
                    raise
                prepared.release_when_done(call)

                try:
                    try:
                        async for entry in _data_plane_responses(call, prepared):
                            if entry.HasField("error") and entry.error.code:
                                code = entry.error.code
                                msg = entry.error.message or code
                                if caller_resumed and (
                                    code in _STREAMING_FRESH_REINIT_CODES
                                    or code == _STREAMING_INVALID_RESUME_OFFSET
                                ):
                                    error_cls = (
                                        SandboxLogReplayGapError
                                        if code == _STREAMING_REPLAY_GAP
                                        else SandboxLogResumeError
                                    )
                                    raise error_cls(
                                        f"Log stream error: {msg}",
                                        cursor=last_line_cursor,
                                        stream_code=code,
                                    )
                                if code in _STREAMING_FRESH_REINIT_CODES:
                                    if not follow:
                                        raise SandboxError(f"Log stream error: {msg}")
                                    session_id = ""
                                    last_offset = 0
                                    pending.clear()
                                    break
                                if code == _STREAMING_INTERRUPTED:
                                    if not follow:
                                        raise SandboxError(f"Log stream error: {msg}")
                                    break
                                if code == STREAM_TRUNCATED:
                                    raise SandboxStreamTruncatedError(msg)
                                raise SandboxError(f"Log stream error: {msg}")
                            if entry.log_session_id:
                                session_id = entry.log_session_id
                            if entry.next_log_offset:
                                last_offset = int(entry.next_log_offset)
                            data = entry.data
                            if not data:
                                continue
                            if follow:
                                attempt = 0
                                last_transport_error = None
                            delivered_any = True
                            # next_log_offset is the offset just past this
                            # entry, so each line's cursor is the entry start
                            # plus the line's end within the entry.
                            entry_start = int(entry.next_log_offset) - len(data)
                            start = 0
                            while (newline := data.find(b"\n", start)) >= 0:
                                pending += data[start : newline + 1]
                                if len(pending) > MAX_LINE_BUFFER_BYTES:
                                    raise SandboxStreamTruncatedError(
                                        f"Log line exceeded {MAX_LINE_BUFFER_BYTES} bytes"
                                    )
                                line_cursor = (
                                    LogCursor(entry.log_session_id, entry_start + newline + 1)
                                    if follow and entry.log_session_id
                                    else None
                                )
                                line = pending.decode("utf-8", errors="replace")
                                pending.clear()
                                if line_cursor is not None:
                                    last_line_cursor = line_cursor
                                await output_queue.put(_LogLine(line, line_cursor))
                                start = newline + 1
                            pending += data[start:]
                            if len(pending) > MAX_LINE_BUFFER_BYTES:
                                raise SandboxStreamTruncatedError(
                                    f"Log line exceeded {MAX_LINE_BUFFER_BYTES} bytes"
                                )
                        else:
                            if pending:
                                line_cursor = (
                                    LogCursor(session_id, last_offset)
                                    if follow and session_id
                                    else None
                                )
                                line = pending.decode("utf-8", errors="replace")
                                pending.clear()
                                if line_cursor is not None:
                                    last_line_cursor = line_cursor
                                await output_queue.put(_LogLine(line, line_cursor))
                            done = True
                    except grpc.aio.AioRpcError as exc:
                        last_transport_error = exc
                        direct_unavailable = prepared.is_direct and _is_unavailable_rpc_error(exc)
                        if direct_unavailable:
                            await prepared.discard()
                            # A new connection can land on the owner shard,
                            # so a caller cursor keeps its session and retries.
                            if (
                                is_resume
                                and not caller_resumed
                                and _is_log_session_wrong_shard_error(exc)
                            ):
                                session_id = ""
                                last_offset = 0
                                pending.clear()
                        if prepared.is_direct and _is_runner_shard_retiring_error(exc):
                            pass
                        elif not (_is_resumable_transport_error(exc) and follow):
                            raise _translate_rpc_error(
                                exc, sandbox_id=sandbox_id, operation="Stream logs"
                            ) from exc
                finally:
                    with contextlib.suppress(Exception):
                        call.cancel()
                    await prepared.release()

                if done:
                    break
                if follow and delivered_any and not session_id:
                    since_time = datetime.now(UTC)
                    tail_lines = None
                attempt += 1
                await asyncio.sleep(
                    min(
                        STREAMING_RESUME_BACKOFF_SECONDS * (2 ** max(attempt - 1, 0)),
                        STREAMING_RESUME_MAX_BACKOFF_SECONDS,
                    )
                )

            if not done:
                if (
                    caller_resumed
                    and last_transport_error is not None
                    and _is_log_session_wrong_shard_error(last_transport_error)
                ):
                    raise SandboxLogResumeError(
                        f"Log stream for sandbox {sandbox_id} could not"
                        " resume: the log session is on another shard",
                        cursor=last_line_cursor,
                    ) from last_transport_error
                if last_transport_error is not None:
                    raise SandboxUnavailableError(
                        f"Log stream for sandbox {sandbox_id} could not be resumed"
                    ) from last_transport_error
                raise SandboxUnavailableError(
                    f"Log stream for sandbox {sandbox_id} could not be resumed"
                )
            inner_exit_clean = True
        except Exception as e:
            # Same guaranteed-delivery pattern as read_file streaming: a
            # bounded output_queue is often full exactly when a terminal
            # stream error arrives. Dropping on QueueFull leaves the
            # consumer hung on the next get().
            try:
                output_queue.put_nowait(e)
            except asyncio.QueueFull:
                asyncio.create_task(output_queue.put(e))
        finally:
            if inner_exit_clean:
                await output_queue.put(None)

    async def _prepare_data_plane_call(
        self,
        permission: int,
        *,
        streaming: bool,
        allow_terminal: bool = False,
    ) -> _PreparedDataPlaneCall:
        """Select direct mTLS or the gateway for one sandbox data operation."""
        await self._ensure_started_async()
        if (self._is_done or self._is_stopping) and not allow_terminal:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")
        if not self._is_done and not self._is_stopping:
            await self._wait_until_running_async()
        await self._ensure_client()
        assert self._stub is not None
        assert self._sandbox_id is not None

        if self._data_plane_mode != DataPlaneMode.GATEWAY:
            try:
                lease = await self._direct_data_plane.acquire(
                    control_stub=self._stub,
                    sandbox_id=self._sandbox_id,
                    auth_metadata=self._auth_metadata,
                    permission=permission,
                    request_timeout=self._request_timeout_seconds,
                    strict=self._data_plane_mode == DataPlaneMode.DIRECT,
                )
                return _PreparedDataPlaneCall(
                    stub=lease.stub,
                    metadata=(),
                    direct_lease=lease,
                    invalidate_credential=lambda: self._direct_data_plane.discard_credential(lease),
                )
            except (DirectDataPlaneUnavailable, DirectDataPlanePermissionUnavailable) as exc:
                if self._data_plane_mode == DataPlaneMode.DIRECT:
                    raise SandboxUnavailableError(
                        f"Direct data-plane access is unavailable for sandbox {self._sandbox_id}: "
                        f"{exc}"
                    ) from exc
                logger.debug(
                    "Direct data-plane access unavailable for sandbox %s; using gateway: %s",
                    self._sandbox_id,
                    exc,
                )
            except grpc.RpcError as exc:
                raise _translate_rpc_error(
                    exc,
                    sandbox_id=self._sandbox_id,
                    operation="Connect to sandbox data plane",
                ) from exc

        if streaming:
            channel = await self._get_or_create_streaming_channel()
            stub: Any = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        else:
            stub = self._stub
        return _PreparedDataPlaneCall(stub=stub, metadata=self._auth_metadata)

    async def _prepare_streaming_call(self) -> _PreparedDataPlaneCall:
        """Shared StreamExec preamble and transport selection."""
        return await self._prepare_data_plane_call(
            sandbox_pb2.SANDBOX_DATA_PERMISSION_STREAM_EXEC,
            streaming=True,
        )

    async def _exec_streaming_tty_async(
        self,
        command: Sequence[str],
        output_queue: asyncio.Queue[bytes | Exception | None],
        *,
        stdin_queue: asyncio.Queue[bytes | None],
        stdin_writer: StreamWriter,
        resize_queue: asyncio.Queue[tuple[int, int] | None],
        tty_width: int | None = None,
        tty_height: int | None = None,
        container: str | None = None,
    ) -> TerminalResult:
        """Internal async: Execute TTY command, push raw bytes to output queue.

        Unlike _exec_streaming_async, this method:
        - Does not accumulate stdout/stderr into a final in-memory buffer
          (output is streamed via queues and must be consumed by the caller)
        - Pushes raw bytes to the output queue (no UTF-8 decode)
        - Returns TerminalResult (exit code only)
        - Always operates in TTY mode
        - No client-side timeout (interactive sessions are open-ended)
        """
        if not command:
            raise ValueError("Command cannot be empty")

        prepared: _PreparedDataPlaneCall | None = None
        try:
            prepared = await self._prepare_streaming_call()
            stub = prepared.stub
            auth_metadata = prepared.metadata
            # Narrow for closure capture: _prepare_streaming_call() raised if
            # _sandbox_id was None, but mypy cannot propagate that narrowing
            # into the request_generator closure below.
            sandbox_id = self._sandbox_id
            assert sandbox_id is not None

            logger.debug(
                "Opening TTY session in sandbox %s: %s",
                sandbox_id,
                shlex.join(command),
            )

            exit_code: int | None = None
            shutdown_event = asyncio.Event()
            ready_event = asyncio.Event()
            request_error: Exception | None = None
            exec_start_time = time.monotonic()

            async def request_generator() -> AsyncIterator[sandbox_pb2.ExecStreamRequest]:
                """Generate request messages for the TTY bidirectional stream."""
                init_msg = sandbox_pb2.ExecStreamInit(
                    sandbox_id=sandbox_id,
                    command=list(command),
                    tty=True,
                )
                _set_request_container(init_msg, container)
                if tty_width is not None:
                    init_msg.tty_width = tty_width
                if tty_height is not None:
                    init_msg.tty_height = tty_height
                yield sandbox_pb2.ExecStreamRequest(init=init_msg)

                nonlocal request_error
                ready_timeout = 5.0
                try:
                    await asyncio.wait_for(ready_event.wait(), timeout=ready_timeout)
                except TimeoutError:
                    request_error = SandboxTimeoutError(
                        "stdin ready signal not received within timeout"
                    )
                    shutdown_event.set()
                    raise request_error from None

                # Multiplex stdin + resize.  Reuse tasks across iterations;
                # only recreate a task after its result has been consumed.
                shutdown_task = asyncio.create_task(shutdown_event.wait())
                get_task: asyncio.Task[bytes | None] = asyncio.create_task(stdin_queue.get())
                resize_task: asyncio.Task[tuple[int, int] | None] = asyncio.create_task(
                    resize_queue.get()
                )

                while not shutdown_event.is_set():
                    try:
                        done, _pending = await asyncio.wait(
                            [get_task, shutdown_task, resize_task],
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        if shutdown_task in done:
                            remaining: list[asyncio.Task[Any]] = [get_task, resize_task]
                            for t in remaining:
                                if not t.done():
                                    t.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await t
                            return

                        if resize_task in done:
                            dims = resize_task.result()
                            resize_task = asyncio.create_task(resize_queue.get())
                            if dims is not None:
                                w, h = dims
                                yield sandbox_pb2.ExecStreamRequest(
                                    resize=sandbox_pb2.ExecStreamResize(width=w, height=h)
                                )
                            if get_task not in done:
                                continue

                        if get_task in done:
                            data = get_task.result()
                            if data is None:
                                yield sandbox_pb2.ExecStreamRequest(
                                    close=sandbox_pb2.ExecStreamClose()
                                )
                                to_cancel: list[asyncio.Task[Any]] = [resize_task, shutdown_task]
                                for t in to_cancel:
                                    if not t.done():
                                        t.cancel()
                                        with contextlib.suppress(asyncio.CancelledError):
                                            await t
                                return

                            get_task = asyncio.create_task(stdin_queue.get())
                            for i in range(0, len(data), STDIN_CHUNK_SIZE):
                                chunk = data[i : i + STDIN_CHUNK_SIZE]
                                yield sandbox_pb2.ExecStreamRequest(stdin=chunk)
                    except asyncio.CancelledError:
                        cleanup: list[asyncio.Task[Any]] = [get_task, resize_task, shutdown_task]
                        for t in cleanup:
                            if not t.done():
                                t.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await t
                        return

            # No client-side timeout for interactive sessions
            call: grpc.aio.StreamStreamCall[
                sandbox_pb2.ExecStreamRequest, sandbox_pb2.ExecStreamResponse
            ] = stub.StreamExec(
                request_iterator=request_generator(),
                timeout=None,
                metadata=auth_metadata,
            )
            prepared.release_when_done(call)

            # Bounded queue propagates backpressure to gRPC reads — when the
            # consumer is slow, collect_responses() blocks on put(), stopping
            # reads from gRPC.  Without this bound, long-lived TTY sessions
            # can accumulate unlimited protobuf messages in memory.
            response_queue: asyncio.Queue[sandbox_pb2.ExecStreamResponse | Exception | None] = (
                asyncio.Queue(maxsize=STREAMING_RESPONSE_QUEUE_SIZE)
            )

            async def collect_responses() -> None:
                """Collect responses from gRPC streaming call into queue."""
                try:
                    async for response in _data_plane_responses(call, prepared):
                        await response_queue.put(response)
                        if response.HasField("exit") or response.HasField("error"):
                            return
                except grpc.aio.AioRpcError as e:
                    await response_queue.put(e)
                except Exception as e:
                    await response_queue.put(e)
                finally:
                    await response_queue.put(None)

            collect_task = asyncio.create_task(collect_responses())

            try:
                while True:
                    item = await response_queue.get()
                    if item is None:
                        break
                    if isinstance(item, grpc.aio.AioRpcError):
                        raise _translate_rpc_error(
                            item,
                            sandbox_id=self._sandbox_id,
                            operation="TTY exec",
                            exec_stream=True,
                        ) from item
                    if isinstance(item, Exception):
                        raise item

                    response = item
                    if response.HasField("ready"):
                        ready_latency = time.monotonic() - exec_start_time
                        logger.debug(
                            "TTY stdin ready signal received",
                            extra={
                                "sandbox_id": self._sandbox_id,
                                "ready_latency_ms": ready_latency * 1000,
                                "ready_at": response.ready.ready_time.ToDatetime().isoformat(),
                            },
                        )
                        ready_event.set()

                    elif response.HasField("output"):
                        # Raw bytes — no decode, no buffer
                        await output_queue.put(response.output.data)

                    elif response.HasField("exit"):
                        ready_event.set()
                        exit_code = response.exit.exit_code
                        break

                    elif response.HasField("error"):
                        ready_event.set()
                        raise _exec_stream_error(response.error.message, response.error.code)
            except asyncio.CancelledError:
                raise
            finally:
                ready_event.set()
                shutdown_event.set()
                with contextlib.suppress(Exception):
                    call.cancel()
                collect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await collect_task
                stdin_writer.set_exception(SandboxExecutionError("Terminal session has ended"))
                await output_queue.put(None)

            if request_error is not None:
                raise request_error

            return TerminalResult(
                returncode=exit_code if exit_code is not None else -1,
                command=list(command),
            )
        except Exception as exc:
            # Early failures (before the inner try/finally) must propagate to
            # the consumer so it doesn't hang waiting on a sentinel that never
            # arrives.  StreamReader stops iteration on Exception, so no
            # trailing None sentinel is needed.
            try:
                output_queue.put_nowait(exc)
            except asyncio.QueueFull:
                asyncio.create_task(output_queue.put(exc))
            raise
        finally:
            if prepared is not None:
                await prepared.release()

    async def _exec_streaming_async(
        self,
        command: Sequence[str],
        stdout_queue: asyncio.Queue[str | Exception | None],
        stderr_queue: asyncio.Queue[str | Exception | None],
        *,
        cwd: str | None = None,
        check: bool = False,
        timeout_seconds: float | None = None,
        stdin_queue: asyncio.Queue[bytes | None] | None = None,
        stdin_writer: StreamWriter | None = None,
        container: str | None = None,
    ) -> ProcessResult:
        """Own stream completion across preparation, execution, and retries."""
        try:
            return await self._exec_streaming_attempt_async(
                command,
                stdout_queue,
                stderr_queue,
                cwd=cwd,
                check=check,
                timeout_seconds=timeout_seconds,
                stdin_queue=stdin_queue,
                container=container,
            )
        finally:
            if stdin_writer is not None:
                stdin_writer.set_exception(SandboxExecutionError("Process has exited"))
            # These queues are unbounded. Finish both even if preparation or
            # retry cleanup fails, before callers attempt to consume the result.
            stdout_queue.put_nowait(None)
            stderr_queue.put_nowait(None)

    async def _exec_streaming_attempt_async(
        self,
        command: Sequence[str],
        stdout_queue: asyncio.Queue[str | Exception | None],
        stderr_queue: asyncio.Queue[str | Exception | None],
        *,
        cwd: str | None = None,
        check: bool = False,
        timeout_seconds: float | None = None,
        stdin_queue: asyncio.Queue[bytes | None] | None = None,
        container: str | None = None,
        _retry_transient: bool = True,
        _deadline: float | None = None,
    ) -> ProcessResult:
        """Internal async: Execute command using StreamExec RPC, push output to queues.

        Uses gRPC bidirectional streaming to receive stdout/stderr as they arrive.
        Buffers output while also pushing to queues for real-time streaming.
        The caller owns end-of-stream signaling across all attempts.

        When stdin_queue is provided, data from it is sent to the process's stdin.
        None in stdin_queue signals EOF. Uses done_writing() for proper half-close.
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds

        if not command:
            raise ValueError("Command cannot be empty")

        # The first readiness wait is outside the execution budget. A retry
        # must reuse that budget, including time spent reconnecting.
        if _deadline is None:
            prepared = await self._prepare_streaming_call()
            if timeout is not None:
                _deadline = time.monotonic() + timeout
        else:
            try:
                prepared = await asyncio.wait_for(
                    self._prepare_streaming_call(), timeout=self._remaining_budget(_deadline)
                )
            except TimeoutError as exc:
                raise SandboxTimeoutError("Command timed out while reconnecting") from exc
        stub = prepared.stub
        auth_metadata = prepared.metadata
        # Narrow for closure capture: _prepare_streaming_call() raised if
        # _sandbox_id was None, but mypy cannot propagate that narrowing
        # into the request_generator closure below.
        sandbox_id = self._sandbox_id
        assert sandbox_id is not None

        # Wrap command with cwd if provided
        rpc_command = _wrap_command_with_cwd(command, cwd) if cwd else list(command)

        logger.debug(
            "Executing command (streaming) in sandbox %s: %s",
            sandbox_id,
            shlex.join(command),
        )

        stdout_buffer: list[bytes] = []
        stderr_buffer: list[bytes] = []
        # A frame can end inside a multi-byte character, so each stream keeps
        # its own decoder, which holds those bytes until the next frame.
        stdout_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        exit_code: int | None = None

        # Shutdown event signals request generator to stop when process exits/times out
        shutdown_event = asyncio.Event()
        # Ready event signals that server is ready to receive stdin data
        ready_event = asyncio.Event()
        # Capture exceptions from request_generator (gRPC swallows them otherwise)
        request_error: Exception | None = None
        # Once grpcio takes the init, a lost first reply cannot prove the
        # command never ran. Only an explicit pre-execution rejection can.
        init_submitted = False
        exec_start_time = time.monotonic()

        async def request_generator() -> AsyncIterator[sandbox_pb2.ExecStreamRequest]:
            """Generate request messages for the bidirectional stream.

            Yields init message, then stdin data if enabled, then returns.
            The generator naturally completes when all messages are sent,
            which signals gRPC to half-close the send direction.
            """
            nonlocal init_submitted
            init_msg = sandbox_pb2.ExecStreamInit(
                sandbox_id=sandbox_id,
                command=rpc_command,
            )
            _set_request_container(init_msg, container)
            init_submitted = True
            yield sandbox_pb2.ExecStreamRequest(init=init_msg)

            # If stdin is enabled, wait for ready signal before sending data
            if stdin_queue is not None:
                nonlocal request_error
                # Wait for ready signal with timeout
                ready_timeout = min(5.0, timeout) if timeout is not None else 5.0
                try:
                    await asyncio.wait_for(ready_event.wait(), timeout=ready_timeout)
                except TimeoutError:
                    # Capture error for propagation (gRPC swallows generator exceptions)
                    request_error = SandboxTimeoutError(
                        "stdin ready signal not received within timeout"
                    )
                    shutdown_event.set()
                    raise request_error from None

                # Now safe to send stdin data.  Cache the shutdown task across
                # iterations since it only completes once.
                shutdown_task = asyncio.create_task(shutdown_event.wait())
                get_task: asyncio.Task[bytes | None] | None = None
                try:
                    while not shutdown_event.is_set():
                        get_task = asyncio.create_task(stdin_queue.get())
                        done, _ = await asyncio.wait(
                            [get_task, shutdown_task],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if shutdown_task in done:
                            return

                        data = get_task.result()
                        get_task = None
                        if data is None:  # EOF sentinel - close stdin
                            yield sandbox_pb2.ExecStreamRequest(close=sandbox_pb2.ExecStreamClose())
                            return

                        # Chunk large data into 64KB pieces
                        for i in range(0, len(data), STDIN_CHUNK_SIZE):
                            chunk = data[i : i + STDIN_CHUNK_SIZE]
                            yield sandbox_pb2.ExecStreamRequest(stdin=chunk)
                finally:
                    # RPC cancellation also cancels this generator. Its child
                    # tasks must not survive and consume stdin after shutdown.
                    tasks = [task for task in (shutdown_task, get_task) if task is not None]
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

        # Create the bidirectional streaming call with request iterator
        # StreamExec has no separate server-side execution timer: its RPC
        # deadline is the command deadline, with no additional grace buffer.
        call_timeout = self._remaining_budget(_deadline)
        try:
            call: grpc.aio.StreamStreamCall[
                sandbox_pb2.ExecStreamRequest, sandbox_pb2.ExecStreamResponse
            ] = stub.StreamExec(
                request_iterator=request_generator(),
                timeout=call_timeout,
                metadata=auth_metadata,
            )
        except BaseException:
            await prepared.release(discard=True)
            raise
        prepared.release_when_done(call)

        # Queue decouples stream iteration from our processing.
        # Without this, processing suspends the stream and can cause issues.
        response_queue: asyncio.Queue[sandbox_pb2.ExecStreamResponse | Exception | None] = (
            asyncio.Queue()
        )

        async def collect_responses() -> None:
            """Collect responses from gRPC streaming call into queue."""
            try:
                async for response in _data_plane_responses(call, prepared):
                    await response_queue.put(response)
                    if response.HasField("exit") or response.HasField("error"):
                        return
            except grpc.aio.AioRpcError as e:
                if e.code() == grpc.StatusCode.DEADLINE_EXCEEDED or _exec_deadline_passed(
                    _deadline
                ):
                    parsed = parse_error_info(e)
                    await response_queue.put(
                        SandboxTimeoutError(
                            f"Command {shlex.join(command)} timed out after {timeout}s",
                            reason=parsed.reason if parsed is not None else None,
                            metadata=parsed.metadata if parsed is not None else None,
                            retry_delay=parsed.retry_delay if parsed is not None else None,
                        )
                    )
                else:
                    error = _translate_rpc_error(
                        e,
                        sandbox_id=self._sandbox_id,
                        operation="Execute command",
                        exec_stream=True,
                    )
                    if (
                        prepared.is_direct
                        and init_submitted
                        and _is_retryable_transient_error(error)
                        and not _is_runner_shard_retiring_error(e)
                    ):
                        error = SandboxStreamInterruptedError(
                            f"{error}. The command outcome is unknown.",
                            reason=error.reason,
                            metadata=error.metadata,
                            retry_delay=error.retry_delay,
                        )
                    error.__cause__ = e
                    await response_queue.put(error)
            except Exception as e:
                await response_queue.put(e)
            finally:
                await response_queue.put(None)  # Sentinel

        # Start collector task (sender is handled by gRPC via the request_iterator)
        collect_task = asyncio.create_task(collect_responses())
        received_response = False
        retry_error: CWSandboxError | None = None
        retry_timeout: float | None = None

        try:
            while True:
                item = await response_queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    if (
                        prepared.is_direct
                        and _retry_transient
                        and not received_response
                        and isinstance(item, CWSandboxError)
                        and _is_retryable_transient_error(item)
                    ):
                        retry_timeout = self._remaining_budget(_deadline)
                        if retry_timeout is None or retry_timeout > 0:
                            retry_error = item
                            break
                    raise item

                response = item
                received_response = True
                if response.HasField("ready"):
                    # Server ready to receive stdin data
                    # Log latency only when stdin is enabled (no overhead when stdin=False)
                    if stdin_queue is not None:
                        ready_latency = time.monotonic() - exec_start_time
                        logger.debug(
                            "stdin ready signal received",
                            extra={
                                "sandbox_id": self._sandbox_id,
                                "ready_latency_ms": ready_latency * 1000,
                                "ready_at": response.ready.ready_time.ToDatetime().isoformat(),
                            },
                        )
                    ready_event.set()

                elif response.HasField("output"):
                    data = response.output.data
                    stream_type = response.output.stream

                    if stream_type == sandbox_pb2.ExecStreamOutput.STREAM_STDOUT:
                        stdout_buffer.append(data)
                        text, queue = stdout_decoder.decode(data), stdout_queue
                    elif stream_type == sandbox_pb2.ExecStreamOutput.STREAM_STDERR:
                        stderr_buffer.append(data)
                        text, queue = stderr_decoder.decode(data), stderr_queue
                    else:
                        logger.warning(
                            "Received output with unexpected stream %s, treating as stdout",
                            stream_type,
                        )
                        stdout_buffer.append(data)
                        text, queue = stdout_decoder.decode(data), stdout_queue
                    if text:
                        await queue.put(text)

                elif response.HasField("exit"):
                    ready_event.set()  # Unblock stdin sender on terminal message
                    exit_code = response.exit.exit_code
                    break

                elif response.HasField("error"):
                    ready_event.set()  # Unblock stdin sender on terminal message
                    raise _exec_stream_error(response.error.message, response.error.code)
        finally:
            # Unblock stdin sender if still waiting for ready signal
            ready_event.set()
            # Signal request generator to stop consuming stdin queue
            shutdown_event.set()
            # Cancel collector task
            with contextlib.suppress(Exception):
                call.cancel()
            collect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await collect_task
            # A character still incomplete at the end becomes U+FFFD, as in
            # the decoded result.
            for decoder, queue in ((stdout_decoder, stdout_queue), (stderr_decoder, stderr_queue)):
                if tail := decoder.decode(b"", final=True):
                    await queue.put(tail)

        if retry_error is not None:
            # The init was never submitted or the shard rejected it before
            # execution. Drop the direct lease so the next preparation resolves
            # the sandbox's current endpoint instead of reusing a stale channel.
            await prepared.discard()
            await prepared.release(discard=True)
            return await self._exec_streaming_attempt_async(
                command,
                stdout_queue,
                stderr_queue,
                cwd=cwd,
                check=check,
                timeout_seconds=retry_timeout,
                stdin_queue=stdin_queue,
                container=container,
                _retry_transient=False,
                _deadline=_deadline,
            )

        # Propagate any error from request_generator (gRPC swallows generator exceptions)
        if request_error is not None:
            raise request_error

        # Combine buffers into final output
        stdout_bytes = b"".join(stdout_buffer)
        stderr_bytes = b"".join(stderr_buffer)

        # A stream that closes without an exit or error frame leaves the
        # command's outcome unknown. Reporting 0 would turn an interrupted
        # command into a success.
        if exit_code is None:
            raise SandboxStreamInterruptedError(
                f"Command {shlex.join(command)} ended without an exit status from the "
                "sandbox; it may not have finished"
            )

        logger.debug("Command completed with exit code %d", exit_code)

        result = ProcessResult(
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stderr=stderr_bytes.decode("utf-8", errors="replace"),
            returncode=exit_code,
            stdout_bytes=stdout_bytes,
            stderr_bytes=stderr_bytes,
            command=list(command),
        )

        if check and result.returncode != 0:
            raise SandboxExecutionError(
                f"Command {shlex.join(command)} failed with exit code {result.returncode}",
                exec_result=result,
            )

        return result

    def exec(
        self,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        check: bool = False,
        timeout_seconds: float | None = None,
        stdin: bool = False,
        container: str | None = None,
    ) -> Process:
        """Execute command, return Process immediately.

        Note: If sandbox is not yet RUNNING, this method waits for it first.
        The timeout_seconds parameter only applies to command execution, not to
        the initial wait for RUNNING status.

        Args:
            command: Command and arguments to execute
            cwd: Working directory for command execution. Must be an absolute path.
                When specified, the command is wrapped with a shell cd.
            check: If True, raise SandboxExecutionError on non-zero returncode
            timeout_seconds: Timeout for command execution (after sandbox is RUNNING).
                Does not include time waiting for sandbox to reach RUNNING status.
            stdin: If True, enable stdin streaming. Process.stdin will be a
                StreamWriter that can send input to the command. If False (default),
                stdin is closed immediately and Process.stdin is None.
            container: Container name to exec into. Empty/None targets the primary.

        Returns:
            Process handle with streaming stdout/stderr. Call .result() to block
            for the final ProcessResult, or iterate over .stdout/.stderr for
            real-time output. When stdin=True, Process.stdin is a StreamWriter.

        Raises:
            ValueError: If command is empty or cwd is invalid (empty or relative path)

        Examples:
            ```python
            # Get result directly
            process = sb.exec(["echo", "hello"])
            result = process.result()
            print(result.stdout)

            # With working directory
            result = sb.exec(["ls", "-la"], cwd="/app").result()

            # Stream output in real-time
            process = sb.exec(["python", "script.py"])
            for line in process.stdout:
                print(line)
            result = process.result()

            # With stdin streaming
            process = sb.exec(["cat"], stdin=True)
            process.stdin.write(b"hello world").result()
            process.stdin.close().result()
            result = process.result()

            # Async usage
            result = await sb.exec(["echo", "hello"])
            ```
        """
        if not command:
            raise ValueError("Command cannot be empty")
        _validate_cwd(cwd)

        # Track exec count for metrics
        with self._exec_stats_lock:
            self._exec_count += 1

        # Unbounded queues prevent data loss when producer fills queue before consumer iterates.
        # Bounded queues caused race conditions with HTTP/2 stream buffering.
        stdout_queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        stderr_queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        # Stdin queue is bounded to provide backpressure
        stdin_queue: asyncio.Queue[bytes | None] | None = None
        stdin_writer: StreamWriter | None = None
        if stdin:
            stdin_queue = asyncio.Queue(maxsize=StreamWriter.QUEUE_SIZE)
            stdin_writer = StreamWriter(stdin_queue, self._loop_manager)

        process_future = self._loop_manager.run_async(
            self._exec_streaming_async(
                command,
                stdout_queue,
                stderr_queue,
                cwd=cwd,
                check=check,
                timeout_seconds=timeout_seconds,
                stdin_queue=stdin_queue,
                stdin_writer=stdin_writer,
                container=container,
            )
        )

        return Process(
            future=process_future,
            command=list(command),
            stdout=StreamReader(stdout_queue, self._loop_manager),
            stderr=StreamReader(stderr_queue, self._loop_manager),
            stdin=stdin_writer,
            stats_callback=self._on_exec_complete,
        )

    def shell(
        self,
        command: Sequence[str] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        container: str | None = None,
    ) -> TerminalSession:
        """Start an interactive TTY session in the sandbox.

        Returns a TerminalSession optimized for interactive terminal use:
        raw byte output (no decode/re-encode), no output buffering, and
        fire-and-forget stdin.

        Args:
            command: Shell command to execute. Defaults to ["/bin/bash"].
                Accepts a sequence like ["/bin/sh"] or ["/usr/bin/python3"].
            width: Initial terminal width in columns.
            height: Initial terminal height in rows.
            container: Container name for the TTY session. Empty/None targets
                the primary.

        Returns:
            TerminalSession handle with .output (StreamReader[bytes]),
            .stdin (StreamWriter), and .resize(w, h).

        Raises:
            ValueError: If command is explicitly empty.

        Example:
            ```python
            session = sandbox.shell(width=80, height=24)
            session.stdin.writeline("echo hello").result()
            for chunk in session.output:
                sys.stdout.buffer.write(chunk)
            exit_code = session.wait()
            ```
        """
        if command is None:
            command = ["/bin/bash"]
        if not command:
            raise ValueError("Command cannot be empty")

        with self._exec_stats_lock:
            self._exec_count += 1

        # Bounded queue provides backpressure for potentially unbounded TTY output
        # (interactive shells can run indefinitely). Contrast with exec stdout/stderr
        # queues which are unbounded because exec output is finite.
        output_queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(
            maxsize=STREAMING_OUTPUT_QUEUE_SIZE
        )

        stdin_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=StreamWriter.QUEUE_SIZE)
        stdin_writer = StreamWriter(stdin_queue, self._loop_manager)

        resize_queue: asyncio.Queue[tuple[int, int] | None] = asyncio.Queue()

        session_future = self._loop_manager.run_async(
            self._exec_streaming_tty_async(
                command=command,
                output_queue=output_queue,
                stdin_queue=stdin_queue,
                stdin_writer=stdin_writer,
                resize_queue=resize_queue,
                tty_width=width,
                tty_height=height,
                container=container,
            )
        )

        def _on_tty_complete(fut: concurrent.futures.Future[TerminalResult]) -> None:
            try:
                tty_result = fut.result()
                self._on_exec_complete(tty_result, None)
            except BaseException as exc:
                self._on_exec_complete(None, exc)

        session_future.add_done_callback(_on_tty_complete)

        return TerminalSession(
            future=session_future,
            command=list(command),
            output=StreamReader(output_queue, self._loop_manager, cancel=session_future.cancel),
            stdin=stdin_writer,
            resize_queue=resize_queue,
        )

    async def _exec_streaming_binary_async(
        self,
        command: Sequence[str],
        *,
        stdin: bytes | AsyncIterable[bytes] | None = None,
        timeout_seconds: float | None = None,
        operation: str,
        filepath: str | None = None,
        _retry_retiring: bool = True,
        container: str | None = None,
        _deadline: float | None = None,
    ) -> tuple[int, bytes, bytes]:
        """Run one non-TTY StreamExec and return raw stdout/stderr bytes.

        See also ``_exec_streaming_async``, the queue-driven public variant;
        keep handshake/timeout/error-translation in sync between the two.
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        deadline = _deadline
        if deadline is None and timeout is not None:
            deadline = time.monotonic() + timeout

        if not command:
            raise ValueError("Command cannot be empty")

        try:
            prepared = await asyncio.wait_for(
                self._prepare_streaming_call(), timeout=self._remaining_budget(deadline)
            )
        except TimeoutError as exc:
            raise SandboxTimeoutError(f"{operation} timed out while connecting") from exc
        stub = prepared.stub
        # Narrow for closure capture: _prepare_streaming_call() raised if
        # _sandbox_id was None, but mypy cannot propagate that narrowing
        # into the request_generator closure below.
        sandbox_id = self._sandbox_id
        assert sandbox_id is not None

        # Cap stderr buffering to defend against runaway error output driving the
        # client to OOM. Stdout is uncapped because the read fallback needs the
        # full file body.
        stderr_cap_bytes = 16384
        stdout_buffer = bytearray()
        stderr_buffer: list[bytes] = []
        stderr_total_bytes = 0
        stderr_truncated = False
        exit_code: int | None = None
        ready_event = asyncio.Event()
        shutdown_event = asyncio.Event()
        request_error: Exception | None = None

        async def request_generator() -> AsyncIterator[sandbox_pb2.ExecStreamRequest]:
            init_msg = sandbox_pb2.ExecStreamInit(
                sandbox_id=sandbox_id,
                command=list(command),
            )
            _set_request_container(init_msg, container)
            yield sandbox_pb2.ExecStreamRequest(init=init_msg)

            if stdin is None:
                return

            nonlocal request_error
            ready_timeout = min(5.0, timeout) if timeout is not None else 5.0
            try:
                await asyncio.wait_for(ready_event.wait(), timeout=ready_timeout)
            except TimeoutError:
                request_error = SandboxTimeoutError(
                    "stdin ready signal not received within timeout"
                )
                shutdown_event.set()
                raise request_error from None

            if shutdown_event.is_set():
                return

            if isinstance(stdin, (bytes, bytearray, memoryview)):
                buf = bytes(stdin)
                for i in range(0, len(buf), STDIN_CHUNK_SIZE):
                    if shutdown_event.is_set():
                        return
                    chunk = buf[i : i + STDIN_CHUNK_SIZE]
                    yield sandbox_pb2.ExecStreamRequest(stdin=chunk)
            else:
                async for chunk in stdin:
                    if shutdown_event.is_set():
                        return
                    if not chunk:
                        continue
                    data = _coerce_bytes_chunk(chunk)
                    for i in range(0, len(data), STDIN_CHUNK_SIZE):
                        if shutdown_event.is_set():
                            return
                        yield sandbox_pb2.ExecStreamRequest(stdin=data[i : i + STDIN_CHUNK_SIZE])

            yield sandbox_pb2.ExecStreamRequest(close=sandbox_pb2.ExecStreamClose())

        call_timeout = self._remaining_budget(deadline)
        try:
            call: grpc.aio.StreamStreamCall[
                sandbox_pb2.ExecStreamRequest, sandbox_pb2.ExecStreamResponse
            ] = stub.StreamExec(
                request_iterator=request_generator(),
                timeout=call_timeout,
                metadata=prepared.metadata,
            )
        except BaseException:
            await prepared.release(discard=True)
            raise
        prepared.release_when_done(call)

        retiring_error: grpc.RpcError | None = None
        try:
            async for response in _data_plane_responses(call, prepared):
                if response.HasField("ready"):
                    ready_event.set()
                elif response.HasField("output"):
                    data = response.output.data
                    stream_type = response.output.stream
                    if stream_type == sandbox_pb2.ExecStreamOutput.STREAM_STDERR:
                        if not stderr_truncated:
                            remaining = stderr_cap_bytes - stderr_total_bytes
                            if remaining >= len(data):
                                stderr_buffer.append(data)
                                stderr_total_bytes += len(data)
                            else:
                                if remaining > 0:
                                    stderr_buffer.append(bytes(data[:remaining]))
                                    stderr_total_bytes += remaining
                                stderr_buffer.append(b"... [stderr truncated]")
                                stderr_truncated = True
                    else:
                        stdout_buffer.extend(data)
                elif response.HasField("exit"):
                    ready_event.set()
                    exit_code = response.exit.exit_code
                    break
                elif response.HasField("error"):
                    ready_event.set()
                    raise _exec_stream_error(response.error.message, response.error.code)
        except grpc.RpcError as e:
            # Surface the specific stdin-ready timeout message instead of a
            # generic CANCELLED translation when grpcio masks request_error
            # by cancelling the receiver side.
            if request_error is not None:
                raise request_error from e
            if prepared.is_direct and _is_unavailable_rpc_error(e):
                await prepared.discard()
            if e.code() != grpc.StatusCode.DEADLINE_EXCEEDED and _exec_deadline_passed(deadline):
                raise SandboxRequestTimeoutError(f"{operation} timed out") from e
            replayable_stdin = stdin is None or isinstance(stdin, bytes)
            if (
                prepared.is_direct
                and _retry_retiring
                and replayable_stdin
                and _is_runner_shard_retiring_error(e)
            ):
                retiring_error = e
            else:
                raise _translate_rpc_error(
                    e,
                    sandbox_id=self._sandbox_id,
                    operation=operation,
                    filepath=filepath,
                    exec_stream=True,
                ) from e
        finally:
            ready_event.set()
            shutdown_event.set()
            with contextlib.suppress(Exception):
                call.cancel()

        if retiring_error is not None:
            await prepared.release(discard=True)
            retry_timeout = self._remaining_budget(deadline)
            if retry_timeout is not None and retry_timeout <= 0:
                raise SandboxTimeoutError(f"{operation} timed out") from retiring_error
            return await self._exec_streaming_binary_async(
                command,
                stdin=stdin,
                timeout_seconds=retry_timeout,
                operation=operation,
                filepath=filepath,
                _retry_retiring=False,
                _deadline=deadline,
                container=container,
            )

        if request_error is not None:
            raise request_error

        if exit_code is None:
            raise SandboxFileError(
                f"{operation} ended without exit status from sandbox",
                filepath=filepath,
            )

        return (
            exit_code,
            bytes(stdout_buffer),
            b"".join(stderr_buffer),
        )

    async def _read_file_unary_async(
        self, filepath: str, timeout: float, *, container: str | None = None
    ) -> bytes:
        request = sandbox_pb2.ReadFileRequest(
            sandbox_id=self._sandbox_id,
            path=filepath,
        )
        _set_request_container(request, container)
        # Each pass gets the full timeout, as before; the gateway path also
        # retries transient UNAVAILABLE within the remaining attempts (3 total).
        for attempt in range(2):
            prepared = await self._prepare_data_plane_call(
                sandbox_pb2.SANDBOX_DATA_PERMISSION_READ_FILE,
                streaming=False,
            )
            discard = False
            try:
                if prepared.is_direct:
                    response = await prepared.stub.ReadFile(
                        request, timeout=timeout, metadata=prepared.metadata
                    )
                else:
                    response = await self._read_file_gateway_async(
                        prepared,
                        request,
                        timeout=timeout,
                        max_attempts=TRANSIENT_UNAVAILABLE_MAX_ATTEMPTS - attempt,
                    )
                return bytes(response.content)
            except grpc.RpcError as e:
                await prepared.discard_stale_credential(e)
                discard = prepared.is_direct and _is_unavailable_rpc_error(e)
                if discard:
                    await prepared.discard()
                if prepared.is_direct and attempt == 0 and _is_runner_shard_retiring_error(e):
                    continue
                raise _translate_rpc_error(
                    e,
                    sandbox_id=self._sandbox_id,
                    operation="Read file",
                    filepath=filepath,
                ) from e
            finally:
                await prepared.release(discard=discard)
        raise AssertionError("unreachable")

    async def _read_file_gateway_async(
        self,
        prepared: _PreparedDataPlaneCall,
        request: Any,
        *,
        timeout: float,
        max_attempts: int,
    ) -> Any:
        """Gateway ReadFile, retried on transient UNAVAILABLE; raw RpcError escapes."""
        stub = prepared.stub

        async def _attempt(rpc_timeout: float) -> Any:
            return await stub.ReadFile(request, timeout=rpc_timeout, metadata=prepared.metadata)

        return await _retry_transient_unavailable(
            _attempt,
            timeout=timeout,
            operation="Read file",
            max_attempts=max_attempts,
            # A concurrent stop closes the channel and clears _stub.
            still_valid=lambda: self._stub is stub,
        )

    async def _read_file_via_exec_streaming(
        self,
        filepath: str,
        timeout: float,
        *,
        expected_size: int | None = None,
        container: str | None = None,
    ) -> bytes:
        script = (
            "path=$1\n"
            'if [ ! -e "$path" ]; then\n'
            '  printf "%s\\n" "File not found: $path" >&2\n'
            "  exit 2\n"
            "fi\n"
            'if [ -d "$path" ]; then\n'
            '  printf "%s\\n" "Path is a directory: $path" >&2\n'
            "  exit 3\n"
            "fi\n"
            'cat < "$path"\n'
        )
        returncode, stdout, stderr = await self._exec_streaming_binary_async(
            ["/bin/sh", "-c", script, "cwsandbox-read-file", filepath],
            timeout_seconds=timeout,
            operation="Read file",
            filepath=filepath,
            container=container,
        )
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            if not detail:
                detail = f"fallback command exited with status {returncode}"
            # Map fallback script exit codes onto the same AIP-193 reasons the
            # unary path returns, so callers can switch on ``reason`` without
            # caring which path produced the error.
            if returncode == 2:
                raise SandboxFileError(
                    f"File operation failed ({CWSANDBOX_FILE_NOT_FOUND}): {detail}",
                    filepath=filepath,
                    reason=CWSANDBOX_FILE_NOT_FOUND,
                )
            if returncode == 3:
                raise SandboxFileError(
                    f"File operation failed ({CWSANDBOX_FILE_IS_DIRECTORY}): {detail}",
                    filepath=filepath,
                    reason=CWSANDBOX_FILE_IS_DIRECTORY,
                )
            raise SandboxFileError(
                f"Failed to read file '{filepath}' via exec-stream fallback: {detail}",
                filepath=filepath,
                reason=CWSANDBOX_FILE_IO_FAILED,
            )
        # Integrity check (shared with read_file_streaming): detect a silently
        # truncated read and surface it as a typed CWSANDBOX_FILE_TRUNCATED
        # rather than returning a partial file as if complete (issue #1172).
        # The expected size is the server-reported pre-read size from the
        # FILE_TOO_LARGE metadata that triggered this fallback — no extra stat
        # round-trip is needed, and because it was captured *before* the read it
        # cannot false-positive on a file that grows during the read.
        self._verify_no_truncation(
            filepath, delivered=len(stdout), expected=expected_size, operation="read_file"
        )
        return stdout

    async def _stat_file_size_async(
        self, filepath: str, timeout: float, *, container: str | None = None
    ) -> int | None:
        """Best-effort: ask the sandbox for the file's size in bytes.

        Returns ``None`` if the size could not be determined (stat unavailable,
        unexpected output, transient transport error). Used by
        ``read_file_streaming`` to capture a pre-read size baseline for the
        truncation check; a ``None`` result means the check is skipped rather
        than raising: a stat failure on its own is not a streaming-read failure.
        """
        try:
            returncode, stdout, _stderr = await self._exec_streaming_binary_async(
                ["/bin/sh", "-c", 'stat -c %s -- "$1" 2>/dev/null', "cwsandbox-stat", filepath],
                timeout_seconds=timeout,
                operation="Stat file size",
                filepath=filepath,
                container=container,
            )
        except Exception:
            return None
        if returncode != 0:
            return None
        text = stdout.decode("utf-8", errors="replace").strip()
        try:
            value = int(text)
        except ValueError:
            return None
        return value if value >= 0 else None

    @staticmethod
    def _remaining_budget(deadline: float | None) -> float | None:
        """Seconds left until ``deadline`` (a ``time.monotonic()`` value).

        Returns ``None`` when no deadline was set (untimed operation) and a
        floor of 0.0 once the deadline has passed, so a downstream RPC sees a
        non-negative timeout rather than a negative one.
        """
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def _stat_budget(self, deadline: float | None) -> float:
        """Timeout for the pre-read ``stat``: the remaining budget, capped short.

        ``stat`` is an O(1) metadata lookup, so it is capped at
        ``STAT_INTEGRITY_TIMEOUT_SECONDS`` and never allowed to exceed the
        operation's remaining wall-clock budget: the stat and the read it
        precedes share one deadline and together stay within the caller's
        timeout.
        """
        remaining = self._remaining_budget(deadline)
        if remaining is None:
            return STAT_INTEGRITY_TIMEOUT_SECONDS
        return min(STAT_INTEGRITY_TIMEOUT_SECONDS, remaining)

    def _verify_no_truncation(
        self, filepath: str, *, delivered: int, expected: int | None, operation: str
    ) -> None:
        """Raise CWSANDBOX_FILE_TRUNCATED if a streamed read came back short.

        Pure comparison shared by read_file (exec-stream fallback) and
        read_file_streaming. ``expected`` is the file's size captured *before*
        the read: the server-reported size for the read_file fallback, or a
        pre-read ``stat`` for read_file_streaming. On a backend where the
        streaming channel silently truncates (e.g. the lossless gate is off),
        the read command exits 0 having produced the whole file while the client
        received only a prefix; without this the caller would consume a partial
        read as if complete (issue #1172).

        Only a SHORT read (``delivered < expected``) is flagged. Specifically:
        - ``expected is None`` (size unknown: server omitted it, or ``stat`` is
          unavailable on a distroless/scratch image): skip. The check is a
          best-effort backstop, not a guarantee; the public docstrings scope
          this.
        - ``expected == 0`` (pseudo-files such as ``/proc/*`` and ``/sys/*``
          report size 0 while ``cat`` legitimately yields content): skip, to
          avoid a false-positive on a fully-delivered read.
        - ``delivered >= expected``: not short, so no raise. Because ``expected``
          is the *pre-read* size, a file appended to during the read grows the
          delivered byte count above the baseline rather than below it: a
          benign concurrent append never trips the check (the false-positive
          that an after-the-fact stat would produce).
        """
        if expected is None or expected == 0 or delivered >= expected:
            return
        raise SandboxFileError(
            f"{operation} of '{filepath}' was truncated: got {delivered} of "
            f"{expected} bytes. Use read_file_streaming and drain it promptly, "
            f"or read the file in smaller parts.",
            filepath=filepath,
            reason=CWSANDBOX_FILE_TRUNCATED,
            metadata={
                "filepath": filepath,
                "operation": operation,
                "size_bytes": str(expected),
                "bytes_delivered": str(delivered),
            },
        )

    async def _read_file_async(
        self,
        filepath: str,
        timeout: float,
        *,
        container: str | None = None,
    ) -> bytes:
        """Internal async: Read a file from the sandbox filesystem."""
        await self._ensure_started_async()
        if self._is_done or self._is_stopping:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")

        # Wait for sandbox to be running before file operations
        await self._wait_until_running_async()

        await self._ensure_client()
        assert self._stub is not None

        logger.debug("Reading file from sandbox %s: %s", self._sandbox_id, filepath)

        try:
            return await self._read_file_unary_async(filepath, timeout, container=container)
        except SandboxFileError as e:
            if e.reason != CWSANDBOX_FILE_TOO_LARGE:
                raise
            self._record_observed_cap(e)
            size = self._parse_size_from_metadata(e)
            if size is None or size > MAX_AUTO_FALLBACK_BYTES:
                # Refuse to auto-fall back when the file is over the ceiling
                # or when the server did not report its size. The latter is
                # unverifiable from the client; the safe default is to surface
                # the typed error and let the caller opt into streaming.
                raise
            self._notify_streaming_fallback_once(
                "Read file", filepath, size, suggest_method="read_file_streaming"
            )
            # ``size`` is the server-reported pre-read size: feed it to the
            # truncation check directly, so the fallback needs no extra stat
            # round-trip and cannot false-positive on a growing file.
            return await self._read_file_via_exec_streaming(
                filepath, timeout, expected_size=size, container=container
            )
        except SandboxResourceExhaustedError:
            # Backend resource pressure is indistinguishable from message-size
            # rejects on this code path without inspecting error text; remote
            # file size is unknown to the client until first attempt fails, so
            # fall back broadly. Writes are conservative because the client
            # knows the local payload size. The remote size is unknown here, so
            # the truncation check is skipped (no reliable pre-read baseline);
            # see read_file's docstring for the resulting caveat.
            logger.debug(
                "Falling back to exec-streaming read for sandbox %s: %s",
                self._sandbox_id,
                filepath,
            )
            return await self._read_file_via_exec_streaming(filepath, timeout, container=container)

    def read_file(
        self,
        filepath: str,
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[bytes]:
        """Read file from sandbox, return OperationRef immediately.

        Args:
            filepath: Path to file in sandbox
            timeout_seconds: Timeout for the operation
            container: Container to read from. Empty/None targets the primary.

        Returns:
            OperationRef[bytes]: Use .result() to block and retrieve contents.

        Behavior:
            Files up to ~32 MiB are read in a single unary call. Larger files
            (up to ~256 MiB) transparently fall back to a streaming read: the
            first such fallback per Sandbox logs once at INFO. When the server
            reports the file's size, files above ~256 MiB are refused with
            ``CWSANDBOX_FILE_TOO_LARGE``; use ``read_file_streaming`` for those.

            The whole result is held in memory regardless of path. The client
            cannot always know the remote size in advance (e.g. when the backend
            signals the oversized read via resource exhaustion rather than a
            sized ``CWSANDBOX_FILE_TOO_LARGE``), so a very large file can still
            be buffered in full rather than refused: prefer
            ``read_file_streaming`` for anything large to consume it
            incrementally and bound memory.

        Raises:
            SandboxFileError: with ``reason == CWSANDBOX_FILE_TOO_LARGE`` when
                the file exceeds the server cap and the server reported its
                size; or with ``reason == CWSANDBOX_FILE_TRUNCATED`` when a
                streamed read comes back short of the file's size (truncation
                detected against the pre-read size).
            SandboxStreamBackpressureError: when a large read falls back to
                streaming and the output is produced faster than the client
                reads it (a subclass of SandboxExecutionError).

        Examples:
            ```python
            data = sb.read_file("/output/result.txt").result()
            ```
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._read_file_async(filepath, timeout, container=container)
        )
        return OperationRef(future)

    async def _read_files_async(
        self,
        filepaths: Sequence[str],
        timeout: float,
        *,
        container: str | None = None,
    ) -> dict[str, bytes]:
        async def read_one(filepath: str) -> bytes:
            return await self._read_file_async(filepath, timeout, container=container)

        contents = await _map_file_batch(filepaths, read_one)
        return dict(zip(filepaths, contents, strict=True))

    def read_files(
        self,
        filepaths: Iterable[str],
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[dict[str, bytes]]:
        """Read several files from the sandbox, return OperationRef immediately.

        Each file is read exactly as ``read_file`` would read it, with at most
        two reads in flight at a time so the batch does not overload the
        sandbox's runner.

        Args:
            filepaths: Absolute paths in the sandbox. Must be unique.
            timeout_seconds: Timeout for each file read.
            container: Container to read from. Empty/None targets the primary.

        Returns:
            OperationRef[dict[str, bytes]]: Use .result() to block and retrieve
            a mapping of path to contents, in the order the paths were given.

        Raises:
            ValueError: Raised immediately if a path is empty, not absolute,
                or repeated. No file is read.

        Behavior:
            If any read fails, ``.result()`` raises that error and no partial
            result is returned. No new reads start after the first failure;
            reads already in flight finish first. Size limits and the
            streaming fallback are the same as ``read_file``.

        Examples:
            ```python
            files = sb.read_files(["/output/a.txt", "/output/b.txt"]).result()
            print(files["/output/a.txt"])
            ```
        """
        paths = list(filepaths)
        _validate_batch_paths(paths, "read_files")
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._read_files_async(paths, timeout, container=container)
        )
        return OperationRef(future)

    async def _read_text_async(
        self,
        filepath: str,
        encoding: str,
        timeout: float,
        *,
        container: str | None = None,
    ) -> str:
        data = await self._read_file_async(filepath, timeout, container=container)
        return data.decode(encoding)

    def read_text(
        self,
        filepath: str,
        *,
        encoding: str = "utf-8",
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[str]:
        """Read a file from the sandbox as text, return OperationRef immediately.

        Reads the file exactly as ``read_file`` does, then decodes it.

        Args:
            filepath: Path to file in sandbox
            encoding: Text encoding used to decode the file.
            timeout_seconds: Timeout for the operation
            container: Container to read from. Empty/None targets the primary.

        Returns:
            OperationRef[str]: Use .result() to block and retrieve the text.

        Raises:
            UnicodeDecodeError: If the file is not valid in ``encoding``.
            LookupError: If ``encoding`` is not a known codec.

        Examples:
            ```python
            text = sb.read_text("/output/result.txt").result()
            ```
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._read_text_async(filepath, encoding, timeout, container=container)
        )
        return OperationRef(future)

    async def _write_file_unary_async(
        self,
        filepath: str,
        contents: bytes,
        timeout: float,
        *,
        container: str | None = None,
    ) -> None:
        request = sandbox_pb2.WriteFileRequest(
            sandbox_id=self._sandbox_id,
            path=filepath,
            content=contents,
        )
        _set_request_container(request, container)
        for attempt in range(2):
            prepared = await self._prepare_data_plane_call(
                sandbox_pb2.SANDBOX_DATA_PERMISSION_WRITE_FILE,
                streaming=False,
            )
            discard = False
            try:
                await prepared.stub.WriteFile(
                    request,
                    timeout=timeout,
                    metadata=prepared.metadata,
                )
                return
            except grpc.RpcError as e:
                await prepared.discard_stale_credential(e)
                discard = prepared.is_direct and _is_unavailable_rpc_error(e)
                if discard:
                    await prepared.discard()
                if prepared.is_direct and attempt == 0 and _is_runner_shard_retiring_error(e):
                    continue
                raise _translate_rpc_error(
                    e,
                    sandbox_id=self._sandbox_id,
                    operation="Write file",
                    filepath=filepath,
                ) from e
            finally:
                await prepared.release(discard=discard)

    async def _write_file_via_exec_streaming(
        self,
        filepath: str,
        contents: bytes,
        timeout: float,
        *,
        container: str | None = None,
    ) -> None:
        # Counted read: do not wait for stdin EOF. Kubelet does not reliably
        # deliver CLOSE, and the runner's stdin-close watchdog then aborts a
        # silent `cat` with STDIN_CLOSE_GRACE_EXPIRED.
        script = (
            "path=$1\n"
            "expected=$2\n"
            'if ! head -c "$expected" > "$path"; then\n'
            '  printf "%s\\n" "Failed to write input stream to $path" >&2\n'
            "  exit 1\n"
            "fi\n"
            'actual=$(wc -c < "$path") || exit 1\n'
            "set -- $actual\n"
            "actual=$1\n"
            'if [ "$actual" != "$expected" ]; then\n'
            '  printf "%s\\n" "Expected $expected bytes but wrote $actual bytes; '
            'target may be partial or truncated" >&2\n'
            "  exit 1\n"
            "fi\n"
        )
        try:
            returncode, _, stderr = await self._exec_streaming_binary_async(
                ["/bin/sh", "-c", script, "cwsandbox-write-file", filepath, str(len(contents))],
                stdin=contents,
                timeout_seconds=timeout,
                operation="Write file",
                filepath=filepath,
                container=container,
            )
        except SandboxStreamBackpressureError:
            # A too-slow producer is its own actionable, typed failure. Let it
            # propagate so write_file surfaces the SAME error as write_file_streaming
            # and read_file for this condition — remasking it as a generic
            # "may be truncated" SandboxFileError would hide the real cause and
            # diverge the public error model across the three entry points.
            raise
        except (TypeError, ValueError):
            # A caller programming error (e.g. a non-bytes-like chunk) is not a
            # transport/truncation failure — let it propagate unchanged rather
            # than disguising it as a "may be truncated" SandboxFileError, which
            # would send the caller debugging the network instead of their code.
            raise
        except Exception as e:
            # The exec-stream write writes directly to the target (no temp
            # file + rename), so any interruption — gRPC timeout, transport
            # error, mid-stream cancel — may leave a partially written file.
            # Surface that to callers so they can decide whether to retry vs
            # delete.
            raise SandboxFileError(
                f"Failed to write file '{filepath}' via exec-stream fallback. "
                f"The target may be partial or truncated. Upstream error: {e!r}",
                filepath=filepath,
            ) from e
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            if not detail:
                detail = f"fallback command exited with status {returncode}"
            raise SandboxFileError(
                "Failed to write file "
                f"'{filepath}' via exec-stream fallback: {detail}. "
                "The target may be partial or truncated.",
                filepath=filepath,
            )

    def _file_op_cap(self) -> int:
        """Per-call cap to apply before dispatching a unary file op.

        Uses the server-reported cap when one has been observed; otherwise
        falls back to ``DEFAULT_FILE_OPERATION_CAP_BYTES``. The result is clamped
        to ``MAX_FILE_UNARY_BYTES`` (a frame-safe ceiling below the channel's max
        message length): even if a cluster reports a cap at or above the channel
        limit, a payload at the reported cap could not survive protobuf framing
        on the unary path, so anything above the clamp is routed to streaming
        instead of being sent unary and rejected for frame size.
        """
        observed = self._observed_file_op_cap_bytes
        if observed is not None and observed > 0:
            return min(observed, MAX_FILE_UNARY_BYTES)
        return min(DEFAULT_FILE_OPERATION_CAP_BYTES, MAX_FILE_UNARY_BYTES)

    def _record_observed_cap(self, exc: SandboxFileError) -> None:
        """Cache the server's max_size_bytes when present on a FILE_TOO_LARGE.

        The raw server value is stored as observed; the frame-safe clamp is
        applied at the point of use in ``_file_op_cap`` rather than here, so the
        cached value stays a faithful record of what the server reported.
        """
        meta = exc.metadata or {}
        raw = meta.get("max_size_bytes")
        if not raw:
            return
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return
        if value > 0:
            self._observed_file_op_cap_bytes = value

    @staticmethod
    def _parse_size_from_metadata(exc: SandboxFileError) -> int | None:
        """Return ``size_bytes`` from ErrorInfo metadata, or None if absent."""
        meta = exc.metadata or {}
        raw = meta.get("size_bytes")
        if not raw:
            return None
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
        return value if value >= 0 else None

    def _notify_streaming_fallback_once(
        self,
        operation: str,
        filepath: str,
        size: int,
        suggest_method: str,
    ) -> None:
        """One-shot notification when an auto-fallback to streaming fires.

        Emits INFO on the first occurrence per Sandbox instance and DEBUG
        thereafter. INFO is deliberate: the fallback is a recovered path,
        not a failure, and elevating to WARNING would couple SDK-internal
        recovery to caller incident pipelines.
        """
        if self._streaming_fallback_warned:
            logger.debug(
                "Streaming fallback for %s on %s (%d bytes)",
                operation,
                filepath,
                size,
            )
            return
        logger.info(
            "%s for '%s' (%d bytes) is being streamed; prefer %s() for large files.",
            operation,
            filepath,
            size,
            suggest_method,
        )
        self._streaming_fallback_warned = True

    async def _write_file_async(
        self,
        filepath: str,
        contents: bytes,
        timeout: float,
        *,
        container: str | None = None,
    ) -> None:
        """Internal async: Write a file to the sandbox filesystem."""
        await self._ensure_started_async()
        if self._is_done or self._is_stopping:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")

        await self._wait_until_running_async()

        await self._ensure_client()
        assert self._stub is not None

        size = len(contents)
        logger.debug(
            "Writing file to sandbox %s: %s (%d bytes)",
            self._sandbox_id,
            filepath,
            size,
        )

        if size > MAX_AUTO_FALLBACK_BYTES:
            raise SandboxFileError(
                f"Refusing to write '{filepath}': {size} bytes exceeds the "
                f"auto-fallback ceiling of {MAX_AUTO_FALLBACK_BYTES} bytes. "
                "Use write_file_streaming() to stream large payloads.",
                filepath=filepath,
                reason=CWSANDBOX_FILE_TOO_LARGE,
                metadata={
                    "size_bytes": str(size),
                    "max_size_bytes": str(MAX_AUTO_FALLBACK_BYTES),
                    # Public method name, not the internal RPC ("AddFile"), so
                    # the metadata["operation"] value is a consistent contract
                    # across read_file / write_file / *_streaming.
                    "operation": "write_file",
                    "filepath": filepath,
                },
            )

        cap = self._file_op_cap()
        if size > cap:
            self._notify_streaming_fallback_once(
                "Write file", filepath, size, suggest_method="write_file_streaming"
            )
            await self._write_file_via_exec_streaming(
                filepath, contents, timeout, container=container
            )
            return

        try:
            await self._write_file_unary_async(filepath, contents, timeout, container=container)
        except SandboxFileError as e:
            if e.reason != CWSANDBOX_FILE_TOO_LARGE:
                raise
            self._record_observed_cap(e)
            if size > MAX_AUTO_FALLBACK_BYTES:
                raise
            self._notify_streaming_fallback_once(
                "Write file", filepath, size, suggest_method="write_file_streaming"
            )
            await self._write_file_via_exec_streaming(
                filepath, contents, timeout, container=container
            )
        except SandboxResourceExhaustedError as e:
            # Legacy gRPC frame-size signal. Distinguishable from real backend
            # pressure only by message text, so the fallback fires only on the
            # frame-size shape; everything else re-raises.
            text = str(e).lower()
            if "message" not in text or "larger than max" not in text:
                raise
            logger.debug(
                "Falling back to exec-streaming write for sandbox %s: %s",
                self._sandbox_id,
                filepath,
            )
            await self._write_file_via_exec_streaming(
                filepath, contents, timeout, container=container
            )

    def write_file(
        self,
        filepath: str,
        contents: bytes,
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[None]:
        """Write file to sandbox, return OperationRef immediately.

        Args:
            filepath: Path to file in sandbox
            contents: File contents as bytes
            timeout_seconds: Timeout for the operation
            container: Container to write into. Empty/None targets the primary.

        Returns:
            OperationRef[None]: Use .result() to block until complete.

        Behavior:
            Payloads up to ~32 MiB are written in a single unary call. Larger
            payloads (up to ~256 MiB) transparently fall back to a streaming
            write: the first such fallback per Sandbox logs once at INFO.
            Payloads above ~256 MiB are refused; use ``write_file_streaming``
            for those.

        Raises:
            SandboxFileError: with ``reason == CWSANDBOX_FILE_TOO_LARGE`` when
                the payload exceeds the server cap, or (without that reason) if
                a streamed write fails mid-stream and may have left a partial
                file.
            SandboxStreamBackpressureError: when a large write falls back to
                streaming and the source produces data faster than it can be
                sent (a subclass of SandboxExecutionError).

        Examples:
            ```python
            sb.write_file("/input/data.txt", b"content").result()
            ```
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._write_file_async(filepath, contents, timeout, container=container)
        )
        return OperationRef(future)

    async def _write_files_async(
        self,
        files: Sequence[tuple[str, bytes]],
        timeout: float,
        *,
        container: str | None = None,
    ) -> None:
        async def write_one(file: tuple[str, bytes]) -> None:
            filepath, contents = file
            await self._write_file_async(filepath, contents, timeout, container=container)

        await _map_file_batch(files, write_one)

    def write_files(
        self,
        files: Mapping[str, bytes | str],
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[None]:
        """Write several files to the sandbox, return OperationRef immediately.

        Each file is written exactly as ``write_file`` would write it, with at
        most two writes in flight at a time so the batch does not overload the
        sandbox's runner.

        Args:
            files: Mapping of absolute sandbox path to contents. ``str``
                contents are encoded as UTF-8.
            timeout_seconds: Timeout for each file write.
            container: Container to write into. Empty/None targets the primary.

        Returns:
            OperationRef[None]: Use .result() to block until complete.

        Raises:
            ValueError: Raised immediately if a path is empty or not absolute.
                No file is written.

        Behavior:
            The batch is not atomic. If any write fails, ``.result()`` raises
            that error; files already written stay written. No new writes start
            after the first failure; writes already in flight finish first.
            Size limits and the streaming fallback are the same as
            ``write_file``.

        Examples:
            ```python
            sb.write_files({"/input/a.txt": "hello", "/input/b.bin": b"\x00\x01"}).result()
            ```
        """
        _validate_batch_paths(files, "write_files")
        items = [
            (path, contents.encode("utf-8") if isinstance(contents, str) else contents)
            for path, contents in files.items()
        ]
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._write_files_async(items, timeout, container=container)
        )
        return OperationRef(future)

    async def _write_file_streaming_async(
        self,
        filepath: str,
        source: bytes | Iterable[bytes] | AsyncIterable[bytes],
        timeout: float,
        *,
        container: str | None = None,
    ) -> None:
        await self._ensure_started_async()
        if self._is_done or self._is_stopping:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")
        await self._wait_until_running_async()
        await self._ensure_client()
        assert self._stub is not None

        async def to_async_iter() -> AsyncIterator[bytes]:
            if isinstance(source, (bytes, bytearray, memoryview)):
                buf = source if isinstance(source, bytes) else bytes(source)
                for i in range(0, len(buf), STREAMING_WRITE_CHUNK_SIZE):
                    yield buf[i : i + STREAMING_WRITE_CHUNK_SIZE]
                return
            if isinstance(source, AsyncIterable):
                async for chunk in source:
                    yield _coerce_bytes_chunk(chunk)
                return
            # Synchronous iterable: pull each chunk off the event loop so a
            # blocking source (file handle, NFS/FUSE read, network generator)
            # parks an executor thread instead of stalling the shared loop and
            # every other operation on it.
            async for chunk in _iter_sync_source_in_executor(source):
                yield chunk

        script = (
            "path=$1\n"
            'if ! cat > "$path"; then\n'
            '  printf "%s\\n" "Failed to write input stream to $path" >&2\n'
            "  exit 1\n"
            "fi\n"
        )
        try:
            returncode, _, stderr = await self._exec_streaming_binary_async(
                ["/bin/sh", "-c", script, "cwsandbox-write-file-streaming", filepath],
                stdin=to_async_iter(),
                timeout_seconds=timeout,
                operation="Stream write file",
                filepath=filepath,
                container=container,
            )
        except SandboxStreamBackpressureError:
            # A too-slow producer is its own actionable failure — surface the
            # typed backpressure error with its guidance, don't remask it as a
            # generic "may be truncated" file error.
            raise
        except (TypeError, ValueError):
            # A non-bytes-like chunk from the caller's source raises TypeError
            # (see _coerce_bytes_chunk); that is a caller programming error, not
            # a transport/truncation failure. Let it propagate unchanged so the
            # documented "raises TypeError" contract holds, rather than
            # disguising it as a SandboxFileError.
            raise
        except Exception as e:
            raise SandboxFileError(
                f"Failed to stream-write file '{filepath}'. "
                f"The target may be partial or truncated. Upstream error: {e!r}",
                filepath=filepath,
            ) from e
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            if not detail:
                detail = f"stream-write command exited with status {returncode}"
            raise SandboxFileError(
                f"Failed to stream-write file '{filepath}': {detail}. "
                "The target may be partial or truncated.",
                filepath=filepath,
            )

    def write_file_streaming(
        self,
        filepath: str,
        source: bytes | Iterable[bytes] | AsyncIterable[bytes],
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[None]:
        """Stream a file to the sandbox without materializing the full payload.

        Prefer this over ``write_file`` for payloads larger than roughly
        32 MiB, or any time the data is already an iterator (file handle,
        generator, async producer).

        Args:
            filepath: Absolute path inside the sandbox.
            source: Payload as ``bytes``, a sync ``Iterable[bytes]``, or an
                ``AsyncIterable[bytes]``. Input is split into frame-safe chunks
                before transmission.
                Yielded items must be ``bytes``, ``bytearray``, or
                ``memoryview``; anything else raises ``TypeError``.
            timeout_seconds: Wall-clock timeout for the streaming write.

        Returns:
            ``OperationRef[None]``: call ``.result()`` to block until complete.

        Raises:
            SandboxStreamBackpressureError: if the source produces data faster
                than it can be sent and the stream is ended early. Yield from a
                source you can pace, or pre-chunk large uploads; see that
                exception's docstring for guidance.

        Caveats:
            The destination is written directly (no temp-and-rename). A
            mid-stream cancel or transport error may leave a partial file.
            The streaming transfer also does not survive a sandbox restart.

            A synchronous source (e.g. a file handle from ``open(...)``) is
            pulled on a worker thread, so a blocking ``read`` does not stall the
            SDK's event loop. An async source is awaited directly. Either is
            fine; pick whichever is more natural for your data.
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        future = self._loop_manager.run_async(
            self._write_file_streaming_async(filepath, source, timeout, container=container)
        )
        return OperationRef(future)

    async def _upload_exec_async(
        self,
        script: str,
        argv0: str,
        args: Sequence[str],
        *,
        remote_path: str,
        timeout: float,
        container: str | None,
        stdin: bytes | None = None,
    ) -> tuple[int, str, str]:
        returncode, stdout, stderr = await self._exec_streaming_binary_async(
            ["/bin/sh", "-c", script, argv0, *args],
            stdin=stdin,
            timeout_seconds=timeout,
            operation="Upload directory",
            filepath=remote_path,
            container=container,
        )
        return (
            returncode,
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace").strip(),
        )

    async def _upload_directory_async(
        self,
        local_path: str,
        remote_path: str,
        patterns: tuple[str, ...],
        compress: bool,
        on_progress: Callable[[int, int], None] | None,
        timeout: float | None,
        container: str | None,
    ) -> DirectoryUploadResult:
        deadline = time.monotonic() + timeout if timeout is not None else None

        def step_timeout(cap: float) -> float:
            if deadline is None:
                return cap
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _dirup.timeout_error(remote_path)
            return min(cap, remaining)

        await self._ensure_started_async()
        if self._is_done or self._is_stopping:
            raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
        if self._sandbox_id is None:
            raise SandboxNotRunningError("No sandbox is running")
        await self._wait_until_running_async()
        await self._ensure_client()

        loop = asyncio.get_running_loop()
        plan = await loop.run_in_executor(
            None, _dirup.scan_directory, local_path, patterns, compress, remote_path
        )
        stage = f"{remote_path}/{_dirup.STAGING_PREFIX}{plan.key}"

        returncode, stdout, detail = await self._upload_exec_async(
            _dirup.PREFLIGHT_SCRIPT,
            "cwsandbox-upload-preflight",
            [remote_path, stage, *_dirup.required_tools(compress)],
            remote_path=remote_path,
            timeout=step_timeout(_dirup.PREFLIGHT_TIMEOUT_SECONDS),
            container=container,
        )
        if returncode == _dirup.EXIT_MISSING_TOOLS:
            missing = detail.partition(":")[2].strip()
            hint = " Pass compress=False if only gzip is missing." if missing == "gzip" else ""
            raise _dirup.upload_error(
                f"Cannot upload to '{remote_path}': the sandbox image is missing required "
                f"tools: {missing}.{hint}",
                "preflight",
                remote_path,
                missing_tools=missing,
            )
        if returncode != 0:
            raise _dirup.upload_error(
                f"Cannot upload to '{remote_path}': {detail or f'preflight exited {returncode}'}",
                "preflight",
                remote_path,
                exit_code=str(returncode),
            )
        committed = {
            line for line in stdout.splitlines() if _dirup.PART_NAME_RE.match(line.strip())
        }

        archive_sha = hashlib.sha256()
        archive_bytes = 0
        resumed_bytes = 0
        names: list[str] = []
        parts = _dirup.iter_parts(plan, compress, remote_path)
        try:
            while True:
                part = await loop.run_in_executor(None, next, parts, None)
                if part is None:
                    break
                archive_sha.update(part.data)
                archive_bytes += len(part.data)
                names.append(part.name)
                if part.name in committed:
                    resumed_bytes += len(part.data)
                else:
                    await self._upload_part_async(stage, part, remote_path, step_timeout, container)
                if on_progress is not None:
                    on_progress(part.source_bytes_done, plan.total_bytes)
        finally:
            with contextlib.suppress(ValueError):
                parts.close()

        digest = archive_sha.hexdigest()
        returncode, _, detail = await self._upload_exec_async(
            _dirup.FINAL_SCRIPT,
            "cwsandbox-upload-final",
            [remote_path, stage, digest, "z" if compress else "-", *names],
            remote_path=remote_path,
            timeout=step_timeout(_dirup.FINAL_TIMEOUT_SECONDS),
            container=container,
        )
        if returncode in (_dirup.EXIT_MISSING_PART, _dirup.EXIT_ARCHIVE_CHECKSUM):
            raise _dirup.upload_error(
                f"Upload to '{remote_path}' failed verification: {detail}. "
                f"'{remote_path}' was not changed.",
                "verify",
                remote_path,
                exit_code=str(returncode),
            )
        if returncode != 0:
            raise _dirup.upload_error(
                f"Extracting the upload into '{remote_path}' failed: "
                f"{detail or f'exit status {returncode}'}. '{remote_path}' may be partly "
                "updated; staged parts are kept, so calling again only re-extracts.",
                "extract",
                remote_path,
                exit_code=str(returncode),
            )
        kinds = [entry.kind for entry in plan.entries]
        return DirectoryUploadResult(
            files=kinds.count("f"),
            directories=kinds.count("d"),
            symlinks=kinds.count("l"),
            bytes=plan.total_bytes,
            archive_bytes=archive_bytes,
            sha256=digest,
            resumed_bytes=resumed_bytes,
            skipped=plan.skipped,
        )

    async def _upload_part_async(
        self,
        stage: str,
        part: _dirup.ArchivePart,
        remote_path: str,
        step_timeout: Callable[[float], float],
        container: str | None,
    ) -> None:
        for attempt in range(_dirup.PART_MAX_ATTEMPTS):
            last_attempt = attempt == _dirup.PART_MAX_ATTEMPTS - 1
            try:
                returncode, _, detail = await self._upload_exec_async(
                    _dirup.PART_SCRIPT,
                    "cwsandbox-upload-part",
                    [stage, f"{part.index:06d}", str(len(part.data)), part.sha256],
                    remote_path=remote_path,
                    timeout=step_timeout(_dirup.PART_ATTEMPT_TIMEOUT_SECONDS),
                    container=container,
                    stdin=part.data,
                )
            except Exception as e:
                if last_attempt or not _dirup.is_retryable_part_error(e):
                    raise
                logger.debug("Upload part %d attempt %d failed: %r", part.index, attempt + 1, e)
            else:
                if returncode == 0:
                    return
                retryable = returncode in (_dirup.EXIT_PART_SIZE, _dirup.EXIT_PART_CHECKSUM)
                if last_attempt or not retryable:
                    raise _dirup.upload_error(
                        f"Sending part {part.index} of the upload to '{remote_path}' failed: "
                        f"{detail or f'exit status {returncode}'}",
                        "transfer",
                        remote_path,
                        exit_code=str(returncode),
                        part=str(part.index),
                    )
            delay = _dirup.PART_RETRY_DELAYS_SECONDS[attempt]
            if step_timeout(delay) < delay:
                raise _dirup.timeout_error(remote_path)
            await asyncio.sleep(delay)

    def upload_directory(
        self,
        local_path: str | os.PathLike[str],
        remote_path: str,
        *,
        exclude: Sequence[str] | None = None,
        compress: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> OperationRef[DirectoryUploadResult]:
        """Upload a local directory tree into the sandbox, resuming if interrupted.

        The contents of ``local_path`` land in ``remote_path`` (like
        ``cp -r local/. remote/``), which is created if missing. Existing remote
        files at the same paths are overwritten; other remote files are kept.

        Args:
            local_path: Local directory to upload. A symlink is resolved once.
            remote_path: Absolute destination directory in the sandbox.
            exclude: Glob patterns to leave out. A pattern without ``/``
                matches any single name (``".git"``, ``"*.pyc"``); a pattern
                with ``/`` matches the path relative to ``local_path``
                (``"build/*.o"``). Excluded directories are not walked.
                Nothing is excluded by default, including ``.git``.
            compress: Gzip the archive (needs ``gzip`` in the image).
            on_progress: Called with ``(bytes_done, bytes_total)`` of source
                file bytes after each 32 MiB part is staged in the sandbox,
                from the SDK's background thread. Keep it quick.
            timeout_seconds: Overall deadline for the whole upload. ``None``
                (the default) means no overall deadline.
            container: Container to upload into. Empty/None targets the primary.

        Returns:
            OperationRef[DirectoryUploadResult]: Use ``.result()`` or ``await``.

        Raises:
            ValueError: Raised immediately if ``remote_path`` is not an
                absolute directory path other than ``/``, or an ``exclude``
                pattern is empty.
            FileNotFoundError: Raised immediately if ``local_path`` is missing.
            NotADirectoryError: Raised immediately if ``local_path`` is not a
                directory.
            SandboxFileError: From ``.result()``, with ``metadata["stage"]``:
                ``"archive"`` (a local file could not be read, changed during
                the upload, or is a symlink pointing outside the tree),
                ``"preflight"`` (missing tools, listed in
                ``metadata["missing_tools"]``, or an unwritable
                ``remote_path``), ``"transfer"`` (a part was rejected),
                ``"verify"`` (checksum mismatch; ``remote_path`` unchanged) or
                ``"extract"`` (``tar`` failed; ``remote_path`` may be partly
                updated).

        Behavior:
            The SDK streams a deterministic tar (gzip by default) in 32 MiB
            parts to ``remote_path/.cwsandbox-upload-<key>/``. Each part is
            checked by size and SHA256 when it arrives, and the whole archive
            is checked again before ``tar`` extracts it. Failed parts are
            retried up to 3 times. If the call still fails or is interrupted,
            staged parts are kept: calling again on the same unchanged tree
            sends only the missing parts (see ``resumed_bytes``). Staging left
            behind for more than 24 hours is removed by later uploads into the
            same ``remote_path``.

            Symbolic links are uploaded as links and never followed; a link
            that is absolute or points outside ``local_path`` is an error.
            Permission bits and modification times are kept; ownership,
            setuid, setgid and sticky bits are not. Sockets, FIFOs and device
            files are skipped and listed in ``skipped``.

            Memory use stays at about one part. The sandbox needs ``/bin/sh``,
            ``tar``, ``sha256sum``, ``head``, ``wc``, ``cat``, ``mv``, ``rm``,
            ``mkdir``, ``touch`` and, when compressing, ``gzip``;
            ``remote_path``'s filesystem needs room for the archive plus the
            extracted files. Do not run two uploads into the same
            ``remote_path`` at once. Uploads of the same tree share one
            staging directory, which the first to finish removes, so the
            other fails with a misleading stage (for example ``"extract"``,
            although it extracted nothing).

        Examples:
            ```python
            result = sb.upload_directory("./src", "/workspace/src", exclude=["*.pyc"]).result()
            print(result.files, result.archive_bytes)
            ```
        """
        destination = _dirup.normalize_remote_path(remote_path)
        patterns = _dirup.normalize_excludes(exclude)
        source = os.fspath(local_path)
        if not os.path.exists(source):
            raise FileNotFoundError(f"local_path does not exist: {source!r}")
        if not os.path.isdir(source):
            raise NotADirectoryError(f"local_path is not a directory: {source!r}")
        future = self._loop_manager.run_async(
            self._upload_directory_async(
                source,
                destination,
                patterns,
                compress,
                on_progress,
                timeout_seconds,
                container,
            )
        )
        return OperationRef(future)

    async def _read_file_streaming_async(
        self,
        filepath: str,
        output_queue: asyncio.Queue[bytes | Exception | None],
        timeout: float,
        _retry_retiring: bool = True,
        *,
        container: str | None = None,
    ) -> None:
        try:
            # Absolute wall-clock deadline for the whole operation (stat + read),
            # so the pre-read stat consumes from the same budget as the read and
            # the two together never exceed the caller's timeout.
            deadline = time.monotonic() + timeout if timeout is not None else None
            await self._ensure_started_async()
            if self._is_done or self._is_stopping:
                raise SandboxNotRunningError(f"Sandbox {self._sandbox_id} has been stopped")
            if self._sandbox_id is None:
                raise SandboxNotRunningError("No sandbox is running")
            await self._wait_until_running_async()
            # Capture into a local so the inner closure has a non-Optional binding.
            # Subsequent awaits invalidate mypy's narrowing of self._sandbox_id.
            assert self._sandbox_id is not None
            sandbox_id = self._sandbox_id

            # Capture the file's size BEFORE the read so the post-read truncation
            # check has a stable baseline: a file appended to during the read
            # only grows the delivered count, so a benign concurrent append can
            # never look like a short read (issue #1172 false-positive fix). The
            # stat draws from the operation's remaining budget, capped short
            # because it is an O(1) metadata lookup.
            expected_size = await self._stat_file_size_async(
                filepath, self._stat_budget(deadline), container=container
            )

            prepared = await self._prepare_streaming_call()
            stub = prepared.stub

            stderr_buf = bytearray()
            stderr_cap = STREAMING_READ_STDERR_CAP_BYTES
            exit_code: int | None = None
            total_bytes = 0

            async def request_generator() -> AsyncIterator[sandbox_pb2.ExecStreamRequest]:
                # Init only — no stdin frames and no explicit close. The command
                # reads the file from its argument, never stdin, so an early
                # stdin close is unnecessary and can race server-side stream
                # setup. The request stream half-closes when this generator
                # returns, matching the stdin-less exec path.
                init_msg = sandbox_pb2.ExecStreamInit(
                    sandbox_id=sandbox_id,
                    command=["/bin/cat", "--", filepath],
                )
                _set_request_container(init_msg, container)
                yield sandbox_pb2.ExecStreamRequest(init=init_msg)

            # The read gets the budget remaining after the pre-read stat, so the
            # two phases together honor the caller's overall timeout.
            read_budget = self._remaining_budget(deadline)
            call_timeout = (
                read_budget + DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS
                if read_budget is not None
                else None
            )
            try:
                call: grpc.aio.StreamStreamCall[
                    sandbox_pb2.ExecStreamRequest, sandbox_pb2.ExecStreamResponse
                ] = stub.StreamExec(
                    request_iterator=request_generator(),
                    timeout=call_timeout,
                    metadata=prepared.metadata,
                )
            except BaseException:
                await prepared.release(discard=True)
                raise
            prepared.release_when_done(call)
            retry_retiring = False
            try:
                async for response in _data_plane_responses(call, prepared):
                    if response.HasField("output"):
                        stream_type = response.output.stream
                        data = response.output.data
                        if stream_type == sandbox_pb2.ExecStreamOutput.STREAM_STDERR:
                            remaining = stderr_cap - len(stderr_buf)
                            if remaining > 0:
                                stderr_buf.extend(data[:remaining])
                        else:
                            total_bytes += len(data)
                            await output_queue.put(bytes(data))
                    elif response.HasField("exit"):
                        exit_code = response.exit.exit_code
                        break
                    elif response.HasField("error"):
                        raise _exec_stream_error(response.error.message, response.error.code)
            except grpc.RpcError as exc:
                if prepared.is_direct and _is_unavailable_rpc_error(exc):
                    await prepared.discard()
                if prepared.is_direct and _retry_retiring and _is_runner_shard_retiring_error(exc):
                    retry_retiring = True
                else:
                    raise _translate_rpc_error(
                        exc,
                        sandbox_id=self._sandbox_id,
                        operation="read_file_streaming",
                        filepath=filepath,
                        exec_stream=True,
                    ) from exc
            finally:
                with contextlib.suppress(Exception):
                    call.cancel()

            if retry_retiring:
                await prepared.release(discard=True)
                retry_budget = self._remaining_budget(deadline)
                if retry_budget is None or retry_budget > 0:
                    await self._read_file_streaming_async(
                        filepath,
                        output_queue,
                        timeout if retry_budget is None else retry_budget,
                        _retry_retiring=False,
                        container=container,
                    )
                    return
                raise SandboxTimeoutError(f"Timed out reading file '{filepath}'")

            if exit_code is None:
                raise SandboxFileError(
                    f"Stream-read of '{filepath}' ended without exit status",
                    filepath=filepath,
                )
            if exit_code != 0:
                detail = bytes(stderr_buf).decode("utf-8", errors="replace").strip()
                if not detail:
                    detail = f"stream-read command exited with status {exit_code}"
                raise SandboxFileError(
                    f"Failed to stream-read file '{filepath}': {detail}",
                    filepath=filepath,
                    reason=CWSANDBOX_FILE_IO_FAILED,
                )
            # Integrity check (shared with the read_file fallback): a
            # short-stream-with-exit-0 means the channel silently dropped output;
            # surface as a typed CWSANDBOX_FILE_TRUNCATED (issue #1172). Gated by
            # size band: silent truncation only manifests on large payloads, so
            # below TRUNCATION_CHECK_MIN_BYTES the check cannot catch anything and
            # is skipped (passing expected=None). ``expected_size`` was captured
            # before the read, so a concurrent append cannot false-positive.
            check_expected = (
                expected_size
                if expected_size is not None and expected_size >= TRUNCATION_CHECK_MIN_BYTES
                else None
            )
            self._verify_no_truncation(
                filepath,
                delivered=total_bytes,
                expected=check_expected,
                operation="read_file_streaming",
            )
            await output_queue.put(None)
        except Exception as exc:
            # Deliver the terminal exception with GUARANTEED delivery, not
            # best-effort. On the slow-reader path the bounded output_queue is
            # full exactly when the terminal STREAM_BACKPRESSURE / error frame
            # arrives; a non-blocking put that drops on QueueFull would silently
            # lose the error and leave the consumer blocked forever on the next
            # get() — turning the loud failure this feature exists to surface
            # back into a silent hang. This runs on the long-lived background
            # loop, so create_task on QueueFull is valid.
            try:
                output_queue.put_nowait(exc)
            except asyncio.QueueFull:
                asyncio.create_task(output_queue.put(exc))

    def read_file_streaming(
        self,
        filepath: str,
        *,
        timeout_seconds: float | None = None,
        container: str | None = None,
    ) -> StreamReader[bytes]:
        """Stream a file from the sandbox in chunks without buffering the whole payload.

        Prefer this over ``read_file`` for files larger than roughly 32 MiB,
        or any time you want to consume the file incrementally (write to
        disk, hash on the fly, parse line by line).

        For large files, the SDK captures the file's size *before* reading and,
        once the stream finishes, verifies that at least that many bytes were
        delivered. If fewer arrived, the iterator raises ``SandboxFileError``
        with reason ``CWSANDBOX_FILE_TRUNCATED`` so callers can detect a silent
        short read rather than consuming a partial file. (Using the pre-read
        size means a file appended to during the read is never mistaken for a
        truncation.) The check is skipped for small files, where silent
        truncation does not occur, and is best-effort when the size cannot be
        determined.

        If your loop reads chunks slower than the file streams (e.g. you do
        slow work between iterations), the read may be ended early with
        ``SandboxStreamBackpressureError``. Iterate promptly and move slow work
        off the read loop; see that exception's docstring for guidance.

        Args:
            filepath: Absolute path inside the sandbox.
            timeout_seconds: Wall-clock timeout for the streaming read.

        Returns:
            ``StreamReader[bytes]`` yielding chunks in order. End-of-file is
            signaled by normal iterator exhaustion. Errors (missing file,
            permission denied, truncation, a too-slow reader) are re-raised
            when the consumer iterates past them.

        Example:
            ```python
            with contextlib.closing(sb.read_file_streaming("/data/big.bin")) as reader:
                with open("local.bin", "wb") as f:
                    for chunk in reader:
                        f.write(chunk)
            ```

        Caveats:
            The streaming transfer does not survive a sandbox restart; a
            long transfer that coincides with a restart will fail mid-stream.

            Callers should iterate the reader to completion or call
            ``close()`` on it. The SDK installs a finalizer to cancel the
            background task on garbage collection, but explicit close
            releases resources sooner.

            A bounded amount of output is buffered ahead of your loop to smooth
            out bursts and apply backpressure, but it is not a hard memory
            ceiling: resident memory still grows with how far behind your loop
            falls. Keep the read loop tight and move slow per-chunk work off it
            (see ``examples/large_file_streaming.py``).
        """
        timeout = timeout_seconds if timeout_seconds is not None else self._request_timeout_seconds
        output_queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(
            maxsize=STREAMING_OUTPUT_QUEUE_SIZE
        )
        future = self._loop_manager.run_async(
            self._read_file_streaming_async(filepath, output_queue, timeout, container=container)
        )
        reader = StreamReader(
            output_queue,
            self._loop_manager,
            cancel=future.cancel,
        )
        # Cancel the producer if the consumer abandons the reader without
        # iterating to completion or calling close(). Otherwise the producer
        # parks on a full queue and holds the gRPC call open.
        weakref.finalize(reader, future.cancel)
        return reader

    def stream_logs(
        self,
        *,
        follow: bool = False,
        tail_lines: int | None = None,
        since_time: datetime | None = None,
        timestamps: bool = False,
        timeout_seconds: float | None = None,
        container: str | None = None,
        resume: LogCursor | None = None,
    ) -> LogStreamReader:
        """Stream logs from the sandbox's main process.

        Streams stdout/stderr from the sandbox's **main command**: the
        entrypoint passed to ``Sandbox.run()`` (or the default shell-trapped
        keep-alive). Output from commands started via ``exec()`` is **not**
        included; use ``Process.stdout``/``Process.stderr`` for those.

        .. note::

            Sandboxes created with the default keep-alive command do not
            produce any log output. To see logs here, pass a command that
            writes to stdout/stderr when calling ``Sandbox.run()``.

        Returns a LogStreamReader that yields log lines as strings. The
        method returns immediately; iteration on the reader blocks until
        data arrives.

        In follow mode, ``reader.cursor`` is a ``LogCursor`` pointing just
        past the last line the reader handed to you (``None`` until the
        first line is yielded on a stream started without ``resume``;
        ``follow=False`` readers have no cursor). Save it and pass it as
        ``resume`` to a later ``stream_logs(follow=True, resume=cursor)``
        call, possibly from another process, to continue with the next line
        without gaps or duplicates. This only works within the server's
        resume window (it keeps an orphaned session for 30 seconds by
        default) and while the bytes at the cursor are still in its replay
        buffer. If the session cannot be resumed, at any point
        in the resumed stream, iteration raises ``SandboxLogResumeError``
        (``SandboxLogReplayGapError`` if the cursor fell out of the replay
        buffer) rather than silently re-initing and skipping lines.

        Args:
            follow: If True, continuously stream new logs (like ``tail -f``).
                If False, stream existing logs from the running sandbox and
                stop. Stopped sandboxes reject ``StreamLogs``.
            tail_lines: Number of most recent lines to retrieve. If None,
                returns all available lines.
            since_time: Only return logs after this timestamp. Must be
                timezone-aware; naive datetimes raise ``ValueError``.
            timestamps: If True, prefix each line with an ISO 8601 timestamp
                from the server.
            timeout_seconds: Client-side deadline for the gRPC call. Defaults
                to ``request_timeout_seconds`` when ``follow=False``, and
                ``None`` (no timeout) when ``follow=True``.
            container: Container whose logs to stream. Empty/None targets the
                primary.
            resume: ``LogCursor`` from a previous follow stream's
                ``reader.cursor``. Requires ``follow=True`` and cannot be
                combined with ``tail_lines``, ``since_time`` or
                ``timestamps``; the resumed stream keeps the original
                stream's timestamp formatting.

        Returns:
            LogStreamReader yielding log lines as strings. Iterate
            synchronously with ``for line in reader`` or asynchronously with
            ``async for line in reader``.

        Raises:
            ValueError: If ``resume`` is not a valid ``LogCursor`` or is
                combined with ``follow=False``, ``tail_lines``,
                ``since_time`` or ``timestamps=True``.
            SandboxNotRunningError: If ``follow=True`` and the sandbox has
                been stopped.
            SandboxLogResumeError: If a stream started from ``resume``
                cannot continue the session, for example because it expired
                or its runner went away (raised during iteration, carries
                ``.cursor`` and ``.stream_code``).
            SandboxLogReplayGapError: If the server no longer retains the
                logs at ``resume`` (a ``SandboxLogResumeError`` subclass).
            SandboxError: If the log stream encounters an error.

        Example:
            ```python
            # One-shot: get recent logs
            for line in sandbox.stream_logs(tail_lines=100):
                print(line, end="")

            # Follow mode: stream continuously
            for line in sandbox.stream_logs(follow=True):
                print(line, end="")

            # Async usage
            async for line in sandbox.stream_logs(follow=True):
                print(line, end="")

            # Save a cursor, then resume from it later
            reader = sandbox.stream_logs(follow=True)
            for line in reader:
                print(line, end="")
                if should_pause():
                    break
            cursor = reader.cursor  # None if no line was read: resume=None starts fresh
            reader.close()
            for line in sandbox.stream_logs(follow=True, resume=cursor):
                print(line, end="")
            ```
        """
        if resume is not None:
            if not isinstance(resume, LogCursor):
                raise ValueError("resume must be a LogCursor")
            if not isinstance(resume.session_id, str) or not resume.session_id.strip():
                raise ValueError("resume.session_id must be a non-empty string")
            if (
                isinstance(resume.offset, bool)
                or not isinstance(resume.offset, int)
                or not 0 <= resume.offset <= 2**64 - 1
            ):
                raise ValueError("resume.offset must be an integer in [0, 2**64 - 1]")
            if not follow:
                raise ValueError("resume requires follow=True")
            if tail_lines is not None or since_time is not None or timestamps:
                raise ValueError(
                    "resume cannot be combined with tail_lines, since_time or timestamps"
                )

        # Default timeout: request_timeout for finite streams, None for follow
        if timeout_seconds is None and not follow:
            timeout_seconds = self._request_timeout_seconds

        # Bounded queue provides backpressure for potentially unbounded log output
        # (follow=True streams indefinitely). Contrast with exec stdout/stderr
        # queues which are unbounded because exec output is finite.
        output_queue: asyncio.Queue[str | Exception | None] = asyncio.Queue(
            maxsize=STREAMING_OUTPUT_QUEUE_SIZE
        )

        future = self._loop_manager.run_async(
            self._stream_logs_async(
                output_queue,
                follow=follow,
                tail_lines=tail_lines,
                since_time=since_time,
                timestamps=timestamps,
                timeout_seconds=timeout_seconds,
                container=container,
                resume=resume,
            )
        )

        return LogStreamReader(
            output_queue, self._loop_manager, cancel=future.cancel, cursor=resume
        )
