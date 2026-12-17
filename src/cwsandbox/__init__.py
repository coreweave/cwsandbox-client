# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""A Python client library for CoreWeave Sandbox."""

from __future__ import annotations

__version__ = "1.30.0"

import asyncio
from typing import TYPE_CHECKING, Any, TypeVar, overload

from cwsandbox._auth import (
    AuthConfig,
    AuthHeaders,
    AuthProvider,
    AuthStrategy,
    WandbAuth,
    set_auth_mode,
)
from cwsandbox._cleanup import disable_signal_handlers
from cwsandbox._defaults import SandboxDefaults
from cwsandbox._discovery import (
    Runner,
    RunnerResources,
    format_bytes,
    format_cpu,
    get_runner,
    list_runners,
)
from cwsandbox._function import RemoteFunction
from cwsandbox._loop_manager import _LoopManager
from cwsandbox._network_config import NetworkConfig
from cwsandbox._sandbox import ContainerStatus, Sandbox, SandboxPage, SandboxStatus
from cwsandbox._session import Session
from cwsandbox._types import (
    CidrBlock,
    Container,
    DataPlaneMode,
    DirectoryUploadResult,
    DNSEgressMode,
    EgressRule,
    Endpoint,
    EndpointAuth,
    EndpointKind,
    EndpointShareToken,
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
    ObjectStoragePermission,
    OperationRef,
    PlacementMode,
    PlacementSpillover,
    PortRange,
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
    SelectorBlock,
    Service,
    ServiceProtocol,
    ServiceVisibility,
    StorageMedium,
    StreamReader,
    StreamWriter,
    TenantScope,
    TerminalResult,
    TerminalSession,
    TlsPassthroughEndpointStatus,
    VolumeMount,
)
from cwsandbox._volume import (
    ManagedVolumeSource,
    PvcVolumeSource,
    Volume,
    VolumeLocality,
    VolumeSource,
    VolumeState,
)
from cwsandbox.exceptions import (
    AsyncFunctionError,
    CWSandboxAuthenticationError,
    CWSandboxError,
    CWSandboxValidationError,
    DiscoveryError,
    DiscoveryValidationError,
    DNSEgressUnavailableError,
    FieldViolation,
    FunctionError,
    NetworkConfigError,
    NetworkConfigEtagMismatchError,
    NetworkConfigInUseError,
    NetworkConfigNotFoundError,
    RunnerNotFoundError,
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
    SandboxValidationError,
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
    VolumeWaitTimeoutError,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

T = TypeVar("T")

# Type alias for things that can be waited on
Waitable = Sandbox | OperationRef[Any] | Process | TerminalSession


@overload
def results(ref: OperationRef[T], /) -> T: ...


@overload
def results(refs: Sequence[OperationRef[T]], /) -> list[T]: ...


def results(refs: OperationRef[T] | Sequence[OperationRef[T]], /) -> T | list[T]:
    """Block for one or more OperationRefs and return results.

    This is a convenience function for retrieving results from OperationRefs.
    For a single ref, returns the result directly. For a sequence of refs,
    returns a list of results in the same order.

    Args:
        refs: A single OperationRef or a sequence of OperationRefs.

    Returns:
        The result(s) from the operation(s).

    Raises:
        Exception: Any exception raised by the underlying operation(s).

    Examples:
        Single ref:
        ```python
        data = cwsandbox.results(sandbox.read_file("/path"))
        ```

        Multiple refs:
        ```python
        all_results = cwsandbox.results([sb.read_file(f) for f in files])
        ```
    """
    if isinstance(refs, OperationRef):
        return refs.result()
    return [ref.result() for ref in refs]


def wait(
    waitables: Sequence[Waitable],
    num_returns: int | None = None,
    timeout: float | None = None,
) -> tuple[list[Waitable], list[Waitable]]:
    """Wait for waitables to complete, return (done, pending).

    Each waitable type has natural "wait for" behavior:
    - Sandbox: waits until RUNNING status
    - OperationRef: waits until operation completes
    - Process: waits until process completes

    Args:
        waitables: Sequence of Sandbox, OperationRef, or Process objects.
        num_returns: If specified, return after this many complete.
            If None, wait for all to complete.
        timeout: Maximum seconds to wait. If None, wait forever.

    Returns:
        Tuple of (done, pending) lists containing the original waitable objects.

    Raises:
        ValueError: If num_returns is less than 1.

    Examples:
        Wait for all sandboxes to be running:
        ```python
        sandboxes = [Sandbox.run(...) for _ in range(5)]
        done, pending = cwsandbox.wait(sandboxes)
        ```

        Wait for first 2 operations to complete:
        ```python
        refs = [sb.read_file(f) for f in files]
        done, pending = cwsandbox.wait(refs, num_returns=2)
        ```

        Wait with timeout:
        ```python
        done, pending = cwsandbox.wait(procs, timeout=30.0)
        ```
    """
    if num_returns is not None and num_returns < 1:
        raise ValueError(f"num_returns must be at least 1, got {num_returns}")

    if not waitables:
        return [], []

    loop_manager = _LoopManager.get()
    return loop_manager.run_sync(_wait_async(waitables, num_returns, timeout))


async def _wait_async(
    waitables: Sequence[Waitable],
    num_returns: int | None,
    timeout: float | None,
) -> tuple[list[Waitable], list[Waitable]]:
    """Internal async implementation of wait()."""
    loop = asyncio.get_running_loop()

    # Calculate deadline for timeout tracking across multiple wait rounds
    deadline: float | None = None
    if timeout is not None:
        deadline = loop.time() + timeout

    def _remaining_timeout() -> float | None:
        """Compute remaining time until deadline, or None if no timeout."""
        if deadline is None:
            return None
        remaining = deadline - loop.time()
        return max(0.0, remaining)

    async def _wrap_future(future: Any) -> Any:
        """Wrap a concurrent.futures.Future as a coroutine."""
        return await asyncio.wrap_future(future)

    def _to_awaitable(w: Waitable) -> asyncio.Task[Any]:
        if isinstance(w, Sandbox):
            return asyncio.create_task(w._wait_until_running_async())
        # OperationRef (including Process and TerminalSession)
        return asyncio.create_task(_wrap_future(w._future))

    # Create tasks mapping back to original objects
    tasks: dict[asyncio.Task[Any], Waitable] = {}
    for w in waitables:
        task = _to_awaitable(w)
        tasks[task] = w

    # Determine return_when strategy
    if num_returns is not None and num_returns < len(waitables):
        return_when = asyncio.FIRST_COMPLETED
    else:
        return_when = asyncio.ALL_COMPLETED

    # Wait for tasks
    done_tasks, pending_tasks = await asyncio.wait(
        tasks.keys(),
        timeout=_remaining_timeout(),
        return_when=return_when,
    )

    # If num_returns specified with FIRST_COMPLETED, may need multiple rounds
    if num_returns is not None and return_when == asyncio.FIRST_COMPLETED:
        while len(done_tasks) < num_returns and pending_tasks:
            remaining = _remaining_timeout()
            # If timeout expired, stop waiting
            if remaining is not None and remaining <= 0:
                break

            more_done, pending_tasks = await asyncio.wait(
                pending_tasks,
                timeout=0,  # Non-blocking check for already-done tasks
                return_when=asyncio.FIRST_COMPLETED,
            )
            done_tasks = done_tasks | more_done
            if not more_done:
                # No more immediately done, need to actually wait
                remaining = _remaining_timeout()
                if remaining is not None and remaining <= 0:
                    break
                if len(done_tasks) < num_returns and pending_tasks:
                    more_done, pending_tasks = await asyncio.wait(
                        pending_tasks,
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    done_tasks = done_tasks | more_done

    # Map tasks back to original waitables
    done = [tasks[t] for t in done_tasks]
    pending = [tasks[t] for t in pending_tasks]

    # Trim to num_returns if we got more than requested
    if num_returns is not None and len(done) > num_returns:
        extra = done[num_returns:]
        done = done[:num_returns]
        pending = extra + pending

    return done, pending


__all__ = [
    "__version__",
    "AuthConfig",
    "AuthHeaders",
    "AuthStrategy",
    "AuthProvider",
    "AsyncFunctionError",
    "CWSandboxAuthenticationError",
    "CWSandboxError",
    "CWSandboxValidationError",
    "CidrBlock",
    "Container",
    "ContainerStatus",
    "DataPlaneMode",
    "DiscoveryError",
    "DiscoveryValidationError",
    "DirectoryUploadResult",
    "DNSEgressMode",
    "DNSEgressUnavailableError",
    "EgressRule",
    "Endpoint",
    "EndpointAuth",
    "EndpointKind",
    "EndpointShareToken",
    "FieldViolation",
    "FileSystemSnapshot",
    "FileSystemSnapshotBucketConfig",
    "FileSystemSnapshotBucketMode",
    "FileSystemSnapshotOptions",
    "FileSystemSnapshotStatus",
    "FileSystemSnapshotTrigger",
    "FunctionError",
    "HttpsEndpointStatus",
    "ImagePullCredentials",
    "IngressRule",
    "get_runner",
    "list_runners",
    "LogCursor",
    "LogStreamReader",
    "NetworkConfig",
    "NetworkConfigEtagMismatchError",
    "NetworkConfigError",
    "NetworkConfigInUseError",
    "NetworkConfigNotFoundError",
    "NetworkOptions",
    "ObjectStorageAccess",
    "ObjectStoragePermission",
    "OperationRef",
    "PlacementMode",
    "PlacementSpillover",
    "PortRange",
    "Process",
    "ManagedVolumeSource",
    "PvcVolumeSource",
    "RegisteredVolumeOptions",
    "ProcessResult",
    "PurgeResult",
    "RemoteFunction",
    "ResourceOptions",
    "ResourceScope",
    "Runner",
    "RunnerNotFoundError",
    "RunnerResources",
    "ScratchVolumeOptions",
    "Secret",
    "SecurityContext",
    "SelectorBlock",
    "Service",
    "ServiceProtocol",
    "ServiceVisibility",
    "StorageMedium",
    "set_auth_mode",
    "disable_signal_handlers",
    "Sandbox",
    "SandboxCommandTimeoutError",
    "SandboxControl",
    "SandboxDefaults",
    "SandboxError",
    "SandboxExecutionError",
    "SandboxFailedError",
    "SandboxFileError",
    "SandboxFileType",
    "SandboxLogReplayGapError",
    "SandboxLogResumeError",
    "SandboxNameInUseError",
    "SandboxNotFoundError",
    "SandboxNotRunningError",
    "SandboxPage",
    "SandboxProtocolError",
    "SandboxRequestTimeoutError",
    "SandboxResourceExhaustedError",
    "SandboxSnapshotError",
    "SandboxStatus",
    "SandboxStreamBackpressureError",
    "SandboxStreamInterruptedError",
    "SandboxStreamTruncatedError",
    "SandboxTerminalStateUnavailableError",
    "SandboxTerminatedError",
    "SandboxTimeoutError",
    "SandboxUnavailableError",
    "SandboxValidationError",
    "SnapshotBackendThrottledError",
    "SnapshotBucketMismatchError",
    "SnapshotBucketProvisioningError",
    "SnapshotNotFoundError",
    "SnapshotNotReadyError",
    "SnapshotNotSupportedError",
    "SnapshotOnStopConflictError",
    "SnapshotQuotaExceededError",
    "SnapshotSizeExceededError",
    "SnapshotWaitTimeoutError",
    "Session",
    "TenantScope",
    "StreamReader",
    "StreamWriter",
    "TerminalResult",
    "TerminalSession",
    "TlsPassthroughEndpointStatus",
    "Volume",
    "VolumeBackendNotFoundError",
    "VolumeError",
    "VolumeInUseError",
    "VolumeLocality",
    "VolumeMount",
    "VolumeSource",
    "VolumeNotFoundError",
    "VolumeNotReadyError",
    "VolumeNotSnapshottableError",
    "VolumePlacementConflictError",
    "VolumeQuotaExceededError",
    "VolumeRunnerIneligibleError",
    "VolumeRunnerUnavailableError",
    "VolumeState",
    "VolumeTypeNotSupportedError",
    "VolumeWaitTimeoutError",
    "Waitable",
    "WandbAuth",
    "format_bytes",
    "format_cpu",
    "results",
    "wait",
]
