# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Exception hierarchy for CWSandbox operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import timedelta

    from cwsandbox._types import LogCursor, ProcessResult


class CWSandboxError(Exception):
    """Base exception for all CWSandbox operations.

    Attributes:
        reason: Structured error reason parsed from ``google.rpc.ErrorInfo``
            (e.g. ``"CWSANDBOX_FILE_NOT_FOUND"``), or ``None`` when the error
            did not carry AIP-193 details.
        metadata: Machine-readable metadata from ``ErrorInfo.metadata``. Empty
            dict when the error carried no metadata.
        retry_delay: Suggested client retry delay parsed from
            ``google.rpc.RetryInfo``, or ``None`` when absent.

    Note:
        ``reason``, ``metadata``, and ``retry_delay`` are raw server-supplied
        values and populate even when the ErrorInfo domain is not trusted.
        Callers that branch on ``reason`` should also verify the exception
        class, which IS domain-gated.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.metadata: dict[str, str] = dict(metadata) if metadata else {}
        self.retry_delay = retry_delay


class CWSandboxAuthenticationError(CWSandboxError):
    """Raised when authentication fails."""


@dataclass(frozen=True)
class FieldViolation:
    """Field-level validation failure returned by the backend."""

    field: str = ""
    description: str = ""


class CWSandboxValidationError(CWSandboxError):
    """Raised when the backend returns field-level validation failures.

    Attributes:
        field_violations: Field-level validation errors returned by the backend.
    """

    def __init__(
        self,
        message: str,
        *,
        field_violations: Sequence[FieldViolation] | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.field_violations = tuple(field_violations) if field_violations else ()


class SandboxError(CWSandboxError):
    """Base exception for sandbox operations."""


class SandboxValidationError(SandboxError, CWSandboxValidationError):
    """Raised when a sandbox request fails field-level validation."""


class SandboxNotRunningError(SandboxError):
    """Raised when an operation requires a running sandbox."""


class SandboxTimeoutError(SandboxError):
    """Raised when a sandbox operation times out."""


class SandboxTerminatedError(SandboxError):
    """Raised by default on this client's stop or legacy ``TERMINATED``, not external ``COMPLETED``.

    By default, ``wait_until_complete()`` raises this error when this client
    stopped the sandbox or the backend reports legacy ``TERMINATED`` status.
    Set ``raise_on_termination=False`` to suppress this error.

    External stops that result in ``COMPLETED`` don't raise this error.
    """


class SandboxFailedError(SandboxError):
    """Raised when a sandbox fails to start or encounters a fatal error.

    Attributes:
        sandbox_id: The ID of the sandbox that failed, or None.
        status_reason: Backend-reported ``status.state_reason`` for the FAILED
            sandbox (e.g. ``"ErrImagePull: Failed to pull image ..."``), or
            None when the backend did not report one. Also appended to the
            exception message.
    """

    def __init__(
        self,
        message: str,
        *,
        sandbox_id: str | None = None,
        status_reason: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.sandbox_id = sandbox_id
        self.status_reason = status_reason


class SandboxNotFoundError(SandboxError):
    """Raised when a sandbox is not found (e.g., already deleted).

    Attributes:
        sandbox_id: The ID of the sandbox that was not found, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        sandbox_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.sandbox_id = sandbox_id


class SandboxNameInUseError(SandboxError):
    """Raised when another active sandbox in the organization has the requested name.

    Emitted for ``CWSANDBOX_SANDBOX_DISPLAY_NAME_IN_USE`` on create. The name
    becomes free again once that sandbox reaches a terminal state.
    """


class SandboxExecutionError(SandboxError):
    """Raised when command execution fails inside a sandbox.

    Attributes:
        exec_result: The ``ProcessResult`` from the failed execution, or None.
        exception_type: Python exception class name from sandbox stderr, or None.
        exception_message: Exception message from sandbox stderr, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        exec_result: ProcessResult | None = None,
        exception_type: str | None = None,
        exception_message: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.exec_result = exec_result
        self.exception_type = exception_type
        self.exception_message = exception_message


class SandboxStreamBackpressureError(SandboxExecutionError):
    """Raised when an output stream ended early because it was not being read
    fast enough to keep up with the command's output.

    When a command produces output faster than your code reads it, the stream
    is ended with this explicit error rather than silently dropping output and
    still reporting success. Some output has therefore likely been lost.

    Subclasses ``SandboxExecutionError`` so existing ``except
    SandboxExecutionError`` handlers still catch it; catch this type
    specifically to handle a too-slow reader distinctly from a command failure.

    Attributes:
        stream_code: The terminal ``ExecStreamError.code`` that triggered this
            exception (``"STREAM_BACKPRESSURE"``). This is a streaming-channel
            code, NOT an AIP-193 ErrorInfo ``reason``: the two namespaces are
            kept distinct, so ``.reason`` is ``None`` here and callers should
            branch on the exception class (or ``stream_code``) rather than
            ``.reason``.

    How to avoid it:

    - Read the stream as output arrives: iterate the reader / drain stdout in
      a tight loop and move slow work (disk writes, network calls) off the read
      loop. The common cause is doing per-chunk work inline; drain into a fast
      local sink (e.g. a file) first and process afterward. See
      ``examples/large_file_streaming.py``.
    - For very large files, use ``read_file_streaming`` /
      ``write_file_streaming`` (chunked) instead of reading everything at once.
    - If the *destination* itself cannot keep up no matter how tight the loop
      (a rate-limited API, a slow disk, a human watching a terminal), no amount
      of loop-tightening helps: split the work into smaller transfers, or move
      very large payloads out of the streaming path entirely.
    - This is not a transient error: retrying the same consumer pattern will
      hit it again. Fix the read pace (or chunk the work) first, then retry.
    """

    def __init__(
        self,
        message: str,
        *,
        stream_code: str | None = None,
        exec_result: ProcessResult | None = None,
        exception_type: str | None = None,
        exception_message: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        # `reason` is intentionally not accepted/forwarded: STREAM_BACKPRESSURE
        # is an ExecStreamError stream code, not an AIP-193 ErrorInfo reason, so
        # it does not belong in the `.reason` namespace. It is exposed via
        # `.stream_code` instead.
        super().__init__(
            message,
            exec_result=exec_result,
            exception_type=exception_type,
            exception_message=exception_message,
            metadata=metadata,
            retry_delay=retry_delay,
        )
        self.stream_code = stream_code


class SandboxStreamInterruptedError(SandboxExecutionError):
    """The exec stream ended before the command outcome could be confirmed.

    The command may have run. Check its effects before repeating it.
    Server interruption frames retain their code in the reason attribute.
    """


class SandboxStreamTruncatedError(SandboxExecutionError):
    """Raised when streamed output was cut short rather than delivered whole.

    On ``exec()``, the command exited normally but not all of its output
    reached you: some was lost on the way back. On ``stream_logs()``, a
    single log line exceeded the client's 1 MiB buffer. In both cases the
    stream is ended with this explicit error rather than silently returning
    partial output.

    Subclasses ``SandboxExecutionError`` so existing ``except
    SandboxExecutionError`` handlers still catch it; catch this type
    specifically to handle truncated output distinctly from a command failure.

    Attributes:
        stream_code: The terminal ``ExecStreamError.code`` that triggered this
            exception (``"STREAM_TRUNCATED"``). This is a streaming-channel
            code, NOT an AIP-193 ErrorInfo ``reason``: the two namespaces are
            kept distinct, so ``.reason`` is ``None`` here and callers should
            branch on the exception class (or ``stream_code``) rather than
            ``.reason``.

    What to do:

    - For large output, write it to a file in the sandbox and retrieve the file
      (``read_file_streaming``) instead of streaming it back over stdout. This
      avoids the streaming path that truncated and is the recommended approach
      for anything beyond a few megabytes.
    - Re-running the command will stream over the same path and may truncate
      again; it can also have side effects. Re-run only if the command is
      idempotent (a pure read such as ``cat`` / ``ls``), and prefer the
      file-based approach above for large output regardless.
    - Truncation is more likely the larger and faster the output is, and the
      slower or more distant the client; there is no exact size below which it
      cannot happen.
    """

    def __init__(
        self,
        message: str,
        *,
        stream_code: str | None = None,
        exec_result: ProcessResult | None = None,
        exception_type: str | None = None,
        exception_message: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        # `reason` is intentionally not accepted/forwarded: STREAM_TRUNCATED is
        # an ExecStreamError stream code, not an AIP-193 ErrorInfo reason, so it
        # does not belong in the `.reason` namespace. It is exposed via
        # `.stream_code` instead.
        super().__init__(
            message,
            exec_result=exec_result,
            exception_type=exception_type,
            exception_message=exception_message,
            metadata=metadata,
            retry_delay=retry_delay,
        )
        self.stream_code = stream_code


class SandboxLogResumeError(SandboxError):
    """Raised when a log stream started from a caller cursor cannot resume.

    Raised by ``stream_logs(resume=cursor)`` when the server can no longer
    continue the session at ``cursor``: the session expired (the server keeps
    an orphaned follow session only for its resume window, 30 seconds by
    default), the runner holding it went away or is draining, the offset was
    rejected, or the session stayed on a different shard through every
    reconnect attempt. This can happen at any point on a resumed stream, not
    only before the first line. For an expired session or a rejected offset,
    resuming again with the same cursor will fail the same way; start a new
    stream without ``resume`` (for example with ``since_time`` or
    ``tail_lines``) and accept the gap. After a wrong-shard failure, a later
    resume with ``cursor`` may still succeed.

    Attributes:
        cursor: ``LogCursor`` just past the last complete line the stream
            delivered (the ``resume`` cursor if none), the same value as
            ``reader.cursor`` when this is raised.
        stream_code: The terminal ``LogStreamError.code`` (for example
            ``"SESSION_NOT_FOUND"``), or ``None`` when the failure was not an
            in-band stream error. This is a streaming-channel code, not an
            AIP-193 ErrorInfo ``reason``, so ``.reason`` is ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        cursor: LogCursor | None = None,
        stream_code: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, metadata=metadata, retry_delay=retry_delay)
        self.cursor = cursor
        self.stream_code = stream_code


class SandboxLogReplayGapError(SandboxLogResumeError):
    """Raised when a log stream cannot resume because of a replay gap.

    The server no longer retains the bytes at ``cursor.offset`` (they fell
    out of the session's replay window), so resuming would skip lines. To
    continue anyway, start a new stream without ``resume`` (for example with
    ``since_time`` or ``tail_lines``) and accept the gap.

    Attributes:
        cursor: ``LogCursor`` just past the last complete line the stream
            delivered (the ``resume`` cursor if none).
        stream_code: The terminal ``LogStreamError.code`` (``"REPLAY_GAP"``).
            This is a streaming-channel code, not an AIP-193 ErrorInfo
            ``reason``, so ``.reason`` is ``None``.
    """


class SandboxFileError(SandboxError):
    """Raised when a file operation fails in the sandbox.

    This is a sandbox infrastructure error, not a user code error.
    Inherits from SandboxError since it's a sandbox operation failure.

    Attributes:
        filepath: The path of the file that caused the error, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        filepath: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.filepath = filepath


class SandboxUnavailableError(SandboxNotRunningError):
    """Raised when the sandbox service is transiently unavailable.

    Emitted for gRPC ``UNAVAILABLE`` and AIP-193 UNAVAILABLE_REASONS.
    The SDK already retries it in these places before raising:

    - Status polling and file-system-snapshot get/list/delete, under
      their own retry budgets.
    - ``Sandbox.delete()``, ``stop()`` (without ``snapshot_on_stop``),
      and gateway ``read_file()``: up to 3 attempts when the server sent
      gRPC ``UNAVAILABLE`` with a ``retry_delay`` of at most 10 s, within
      that RPC's timeout.

    When raised from those calls, it is the last attempt's error. Other
    operations (exec, streams, creates, writes) add no retry for this
    error; callers decide their own policy.
    """


class SandboxRequestTimeoutError(SandboxTimeoutError):
    """Raised when a gRPC request exceeded its deadline.

    Emitted for gRPC ``DEADLINE_EXCEEDED``. Poll loop treats this as
    retryable.
    """


class SandboxCommandTimeoutError(SandboxTimeoutError):
    """Raised when the user's command inside the sandbox timed out.

    Emitted when the backend signals ``CWSANDBOX_COMMAND_TIMEOUT`` via
    AIP-193 reason. This is NOT retryable - the command itself exceeded
    its timeout budget.
    """


class SandboxResourceExhaustedError(SandboxError):
    """Raised when the sandbox service is under resource pressure.

    Emitted for gRPC ``RESOURCE_EXHAUSTED``. Poll loop treats this as
    retryable, but callers should back off - the server is overloaded.
    """


class SandboxTerminalStateUnavailableError(SandboxError):
    """Raised when the backend does not report a terminal state after stop.

    After a successful ``stop()``, the backend should return the persisted
    terminal state (COMPLETED or FAILED) on subsequent ``Get`` calls. A
    narrow race between the backend's terminal-state write and the client's
    next poll, or backend-rollout skew, can surface as NOT_FOUND. The SDK
    retries for a brief budget; if NOT_FOUND persists past that budget,
    this exception is raised.

    Callers seeing this should treat the outcome as ambiguous - the stop
    succeeded, but whether the user's workload completed or failed is not
    observable from the client.
    """


class SandboxProtocolError(SandboxError):
    """Raised when the backend returned a response the client could not decode.

    The gRPC layer logs the decode failure and yields no message in its
    place. Poll loop treats this as fatal: the response is malformed for
    this client version, so repeating the request would not change the
    outcome.
    """


class SandboxSnapshotError(SandboxError):
    """Base exception for file-system snapshot (FSS) operation failures.

    Raised by ``snapshot()``, snapshot restore on ``run()``,
    ``stop(snapshot_on_stop=True)``, and the snapshot management methods.
    Also used directly for terminal internal failures (restore/create
    failed, bucket unavailable, auth/transport failures).

    Attributes:
        file_system_snapshot_id: The file-system snapshot ID involved, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        file_system_snapshot_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.file_system_snapshot_id = file_system_snapshot_id


class SnapshotNotFoundError(SandboxSnapshotError):
    """Raised when a snapshot ID is unknown, deleted, or hidden from the caller.

    Emitted for ``CWSANDBOX_FSS_NOT_FOUND``.
    """


class SnapshotNotReadyError(SandboxSnapshotError):
    """Raised when a snapshot is not in the READY state for the operation.

    Emitted for ``CWSANDBOX_FSS_NOT_READY`` (e.g. restoring from a snapshot
    that is still CREATING or has FAILED).
    """


class SnapshotNotSupportedError(SandboxSnapshotError):
    """Raised when file-system snapshots are not enabled for the organization.

    Emitted for ``CWSANDBOX_FSS_NOT_SUPPORTED``. FSS is gated by a per-org
    allowlist on the backend; an org not on the list cannot create, restore,
    or manage snapshots.
    """


class SnapshotSizeExceededError(SandboxSnapshotError):
    """Raised when the requested mount size exceeds the configured maximum.

    Emitted for ``CWSANDBOX_FSS_SIZE_EXCEEDED``.
    """


class SnapshotQuotaExceededError(SandboxSnapshotError):
    """Raised when the organization's snapshot quota is exhausted.

    Emitted for ``CWSANDBOX_FSS_QUOTA_EXCEEDED``.
    """


class SnapshotBucketMismatchError(SandboxSnapshotError):
    """Raised when a snapshot's bucket differs from the org's current bucket.

    Emitted for ``CWSANDBOX_FSS_BUCKET_MISMATCH``. Reversible by reverting the
    org's snapshot bucket configuration to the one the snapshot was written to.
    """


class SnapshotWaitTimeoutError(SandboxTimeoutError, SandboxSnapshotError):
    """Raised when ``wait_for_ready`` exceeded its budget before the snapshot was READY.

    Emitted for ``CWSANDBOX_FSS_WAIT_TIMEOUT``. The snapshot may still complete
    server-side; poll with ``Sandbox.get_snapshot()`` to check.

    Attributes:
        file_system_snapshot_id: Snapshot ID that was still pending, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        file_system_snapshot_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.file_system_snapshot_id = file_system_snapshot_id


class SnapshotBucketProvisioningError(SandboxUnavailableError, SandboxSnapshotError):
    """Raised while the organization's snapshot bucket is being provisioned.

    Emitted for ``CWSANDBOX_FSS_BUCKET_PROVISIONING``. Retry with backoff while
    keeping the source sandbox running. This is both a snapshot error and a
    retryable ``SandboxUnavailableError``; it does not mean the sandbox stopped.
    """


class SnapshotBackendThrottledError(SandboxUnavailableError, SandboxSnapshotError):
    """Raised when the snapshot backend is transiently throttled or at capacity.

    Emitted for ``CWSANDBOX_FSS_BACKEND_THROTTLED`` and
    ``CWSANDBOX_FSS_INFLIGHT_LIMIT`` (gRPC ``UNAVAILABLE``). Inherits the
    retryable contract of ``SandboxUnavailableError``; callers should back off.
    """


class SnapshotOnStopConflictError(SandboxSnapshotError):
    """Raised when ``stop(snapshot_on_stop=True)`` cannot capture a snapshot.

    Raised client-side when ``stop()`` coalesces onto a stop that will not
    archive the mount (already stopping, already stopped, or a plain
    ``stop()`` in flight). Also raised when the server rejects
    ``allow_missing`` together with ``snapshot_volumes``
    (``CWSANDBOX_INVALID_REQUEST``), or when ``snapshot_on_stop=True``
    finds the sandbox already gone: those must not succeed with
    ``file_system_snapshot_id=None``.
    """


class VolumeError(SandboxError):
    """Base exception for registered Volume operation failures.

    Raised by ``Volume`` CRUD and by create/list when a registered volume
    is referenced. Also used directly for terminal internal failures.

    Attributes:
        volume_id: The volume ID involved, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        volume_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.volume_id = volume_id


class VolumeNotFoundError(VolumeError):
    """Raised when a volume ID is unknown, deleted, or owned by another org.

    Emitted for ``CWSANDBOX_VOLUME_NOT_FOUND``.
    """


class VolumeNotReadyError(VolumeError):
    """Raised when a volume is not READY for the requested operation.

    Emitted for ``CWSANDBOX_VOLUME_NOT_READY``.
    """


class VolumePlacementConflictError(VolumeError):
    """Raised when attached volumes pin incompatible runners.

    Emitted for ``CWSANDBOX_VOLUME_PLACEMENT_CONFLICT``.
    """


class VolumeTypeNotSupportedError(VolumeError):
    """Raised when the requested volume source is not available for the org.

    Emitted for ``CWSANDBOX_VOLUME_TYPE_NOT_SUPPORTED``.
    """


class VolumeNotSnapshottableError(VolumeError):
    """Raised when a volume source cannot be snapshotted.

    Emitted for ``CWSANDBOX_VOLUME_NOT_SNAPSHOTTABLE``.
    """


class VolumeRunnerIneligibleError(VolumeError):
    """Raised when the volume's runner cannot host the requested sandbox.

    Emitted for ``CWSANDBOX_VOLUME_RUNNER_INELIGIBLE``.
    """


class VolumeBackendNotFoundError(VolumeError):
    """Raised when the volume's backing store (e.g. PVC) cannot be found.

    Emitted for ``CWSANDBOX_VOLUME_BACKEND_NOT_FOUND``.
    """


class VolumeInUseError(VolumeError):
    """Raised when DeleteVolume is blocked by attached sandboxes.

    Emitted for ``CWSANDBOX_VOLUME_IN_USE``.
    """


class VolumeQuotaExceededError(VolumeError):
    """Raised when the organization's volume quota is exhausted.

    Emitted for ``CWSANDBOX_VOLUME_QUOTA_EXCEEDED``.
    """


class VolumeWaitTimeoutError(SandboxTimeoutError):
    """Raised when ``wait_until_ready`` exceeded its budget before READY.

    The volume may still complete server-side; poll with ``Volume.get()``.

    Attributes:
        volume_id: Volume ID that was still pending, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        volume_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.volume_id = volume_id


class VolumeRunnerUnavailableError(VolumeError, SandboxUnavailableError):
    """Raised when the volume's runner is transiently unavailable.

    Emitted for ``CWSANDBOX_VOLUME_RUNNER_UNAVAILABLE``. Inherits the
    retryable contract of ``SandboxUnavailableError``.
    """


class NetworkConfigError(SandboxError):
    """Base exception for NetworkConfig operation failures.

    Raised by ``NetworkConfig`` CRUD, ``Sandbox.update_network()``, and
    create calls that reference a ``network_config_id``.

    Attributes:
        network_config_id: The NetworkConfig ID involved, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        network_config_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.network_config_id = network_config_id


class NetworkConfigNotFoundError(NetworkConfigError):
    """Raised when a NetworkConfig ID is unknown, deleted, or owned by another org.

    Emitted for ``CWSANDBOX_NETWORK_CONFIG_NOT_FOUND``. A platform-managed
    config whose sandbox has ended also reports not found.
    """


class NetworkConfigInUseError(NetworkConfigError):
    """Raised when a NetworkConfig is bound to another live sandbox.

    Emitted for ``CWSANDBOX_NETWORK_CONFIG_IN_USE`` on create (bind) and
    delete.
    """


class NetworkConfigEtagMismatchError(NetworkConfigError):
    """Raised when an update's ``etag`` no longer matches the stored config.

    Emitted for ``CWSANDBOX_ETAG_MISMATCH``. Reload the config with
    ``NetworkConfig.get()`` and retry the read-modify-write.
    """


class DNSEgressUnavailableError(NetworkConfigError, SandboxUnavailableError):
    """Raised when a hostname-widening update cannot be applied yet.

    Emitted for ``CWSANDBOX_DNS_EGRESS_UNAVAILABLE``. Nothing was written;
    inherits the retryable contract of ``SandboxUnavailableError``.
    """


class DiscoveryError(CWSandboxError):
    """Base exception for discovery operations (runners, profiles).

    Covers domain errors (not-found) and transport errors (timeout,
    unavailable). Authentication errors use
    ``CWSandboxAuthenticationError`` instead.
    """


class DiscoveryValidationError(DiscoveryError, CWSandboxValidationError):
    """Raised when a discovery request fails field-level validation."""


class RunnerNotFoundError(DiscoveryError):
    """Raised when a runner ID is not found.

    Attributes:
        runner_id: The ID of the runner that was not found.
    """

    def __init__(
        self,
        message: str,
        *,
        runner_id: str,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.runner_id = runner_id


class ProfileNotFoundError(DiscoveryError):
    """Raised when a profile is not found.

    Attributes:
        profile_name: The name of the profile that was not found.
        runner_id: The runner ID if specified in the request, or None.
    """

    def __init__(
        self,
        message: str,
        *,
        profile_name: str,
        runner_id: str | None = None,
        reason: str | None = None,
        metadata: Mapping[str, str] | None = None,
        retry_delay: timedelta | None = None,
    ) -> None:
        super().__init__(message, reason=reason, metadata=metadata, retry_delay=retry_delay)
        self.profile_name = profile_name
        self.runner_id = runner_id


class FunctionError(CWSandboxError):
    """Base exception for function execution operations."""


class AsyncFunctionError(FunctionError):
    """Raised when an async function is passed to @session.function().

    Async functions are not supported because the sandbox executes Python
    synchronously. The decorated function must be a regular (sync) function.
    """
