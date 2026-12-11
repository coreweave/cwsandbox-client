# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from cwsandbox._auth import AuthConfig
from cwsandbox._types import (
    CapacityType,
    Container,
    DataPlaneMode,
    FileSystemSnapshotOptions,
    NetworkOptions,
    ObjectStorageAccess,
    PlacementMode,
    PlacementSpillover,
    RegisteredVolumeOptions,
    ResourceOptions,
    ScratchVolumeOptions,
    Secret,
    SecurityContext,
    Service,
    _coerce_container,
    _coerce_object_storage_access,
    _coerce_security_context,
    _coerce_volume_options,
)

DEFAULT_CONTAINER_IMAGE: str = "python:3.11"
# Shell-trapped keep-alive: installs an explicit SIGTERM handler so the PID 1
# process actually responds to stop signals instead of waiting out the full
# terminationGracePeriodSeconds. `tail -f /dev/null` does not install a
# handler and gets silently ignored, which has triggered production node
# drains via SUNK's scheduler-epilog timeout.
DEFAULT_COMMAND: str = "/bin/sh"
DEFAULT_ARGS: tuple[str, ...] = ("-c", 'trap "exit 0" TERM INT; sleep infinity & wait')
DEFAULT_BASE_URL: str = "https://api.cwsandbox.com"
DEFAULT_GRACEFUL_SHUTDOWN_SECONDS: float = 10.0
# Archive budget for stop(snapshot_on_stop=True): the time the backend spends
# capturing the file-system snapshot before tearing down the pod. Sent as the
# StopSandboxRequest.max_timeout_seconds field and matches the backend's default
# when FSS is requested (the backend does not cap this). This bounds only the
# archive phase — the post-archive pod-delete grace is a separate, additive
# budget (graceful_shutdown_seconds), so the client deadline is the sum of both
# (see _do_stop and the two constants below), not this value alone.
DEFAULT_FSS_STOP_TIMEOUT_SECONDS: float = 600.0
# Post-archive pod-delete grace budget for snapshot-on-stop client deadlines.
# In v1, grace_period_seconds=0 means immediate termination (no backend
# substitute). The client deadline sums archive + grace + slack below.
DEFAULT_FSS_STOP_GRACE_FALLBACK_SECONDS: float = 0.0
# Extra slack added to the snapshot-on-stop client deadline on top of the two
# server phase budgets (archive + grace). Covers the backend's gateway
# request-context slack (~30s it waits beyond the archive budget) plus ~5s of
# network round-trip, keeping the client deadline ~5s past the backend's
# worst-case wall-clock so a healthy stop is never cut off client-side.
DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS: float = 35.0
DEFAULT_POLL_INTERVAL_SECONDS: float = 0.2
DEFAULT_MAX_POLL_INTERVAL_SECONDS: float = 2.0
DEFAULT_POLL_BACKOFF_FACTOR: float = 1.5

# Default timeout for HTTP requests and API operations (seconds)
# This controls how long to wait for API responses, not sandbox lifetime.
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = 300.0

# Timeout for lightweight discovery RPCs (list/get runners and profiles).
DEFAULT_DISCOVERY_TIMEOUT_SECONDS: float = 30.0

# Match the backend's default gRPC message-size limit for unary RPCs.
DEFAULT_GRPC_MAX_MESSAGE_LENGTH_BYTES: int = 100 * 1024 * 1024

# Server-enforced per-file cap for unary file write/read RPCs. The server
# may report a different value via CWSANDBOX_FILE_TOO_LARGE metadata; this
# constant is the proactive client check applied before any RPC fires.
DEFAULT_FILE_OPERATION_CAP_BYTES: int = 32 * 1024 * 1024

# Hard ceiling on the per-file unary cap, regardless of what the server reports.
# A unary file payload still has to fit within the channel's max message length
# after protobuf framing; reserve 1 MiB below the channel limit for that framing
# (generous — measured framing on AddFile is far smaller). If a cluster reports
# a cap at or above the channel limit, clamping here keeps a sub-cap payload
# from being routed to the unary path and rejected for frame size; the streaming
# fallback handles anything above the clamp.
MAX_FILE_UNARY_BYTES: int = DEFAULT_GRPC_MAX_MESSAGE_LENGTH_BYTES - 1024 * 1024

# Above this size, read_file/write_file refuse to auto-route through the
# streaming-exec bridge and require callers to use write_file_streaming /
# read_file_streaming explicitly.
MAX_AUTO_FALLBACK_BYTES: int = 256 * 1024 * 1024

# Max in-flight file RPCs for one read_files/write_files batch. The runner
# limits concurrent file requests per sandbox and rejects the excess with
# CWSANDBOX_RUNNER_OVERLOADED; two stays under that limit.
MAX_CONCURRENT_FILE_REQUESTS_PER_BATCH: int = 2

# Chunk size used by write_file_streaming when given a bytes object.
STREAMING_WRITE_CHUNK_SIZE: int = 1024 * 1024

# Max bytes of stderr buffered during read_file_streaming. The streaming
# read path captures only the command's exit status detail; full stderr
# would defeat the streaming goal.
STREAMING_READ_STDERR_CAP_BYTES: int = 16 * 1024

# Wall-clock budget per retry burst (one trip to a stable status) on poll
# RPCs.  The budget resets on any successful response, so a long-lived
# sandbox that hits a transient error, recovers, then hits another much
# later gets a fresh budget each time.  Set to 0.0 to disable retries
# entirely (the first transient error re-raises).
DEFAULT_POLL_RETRY_BUDGET_SECONDS: float = 30.0

# Wall-clock budget for retrying transient failures on file-system snapshot
# (FSS) RPCs (create/get/list/delete/bucket config). Mirrors the poll budget:
# it caps time spent retrying after a transient error (UNAVAILABLE /
# DEADLINE_EXCEEDED / RESOURCE_EXHAUSTED / FSS backend-throttle) and does not
# delay the happy path. Set to 0.0 to disable FSS retries entirely.
DEFAULT_FSS_RETRY_BUDGET_SECONDS: float = 30.0

# Per-call timeout for poll Get RPCs (seconds). Kept separate from
# request_timeout_seconds so a wedged poll fails fast instead of blocking
# on the broader request timeout.
DEFAULT_POLL_RPC_TIMEOUT_SECONDS: float = 15.0

# If not set, the backend controls the default lifetime of the sandboxes
DEFAULT_MAX_LIFETIME_SECONDS: float | None = None

# Buffer to add to client-side timeout for stop and read-budget requests
DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS: float = 5.0

# Timeout ceiling for the truncation integrity check's `stat` exec. `stat` is
# an O(1) metadata lookup, so this is deliberately short and independent of the
# (potentially multi-minute) read timeout: a slow/wedged channel must not let
# the integrity check inflate the request's wall-clock budget. The check stats
# the file *before* the read and uses the caller's *remaining* budget at that
# point, capped at this ceiling, so the combined stat + read never exceeds the
# caller's overall timeout.
STAT_INTEGRITY_TIMEOUT_SECONDS: float = 10.0

# Only run the streaming-read truncation integrity check (the pre-read `stat`)
# when the file is at least this large. Silent channel truncation only manifests
# on large payloads (issue #1172 is a >256 MiB phenomenon); below this threshold
# the extra `stat` round-trip per read cannot catch anything, so it is skipped.
# A small file read via the streaming path (e.g. because a low cluster cap
# forced the fallback) therefore pays no integrity-check overhead.
TRUNCATION_CHECK_MIN_BYTES: int = MAX_AUTO_FALLBACK_BYTES // 2

# Default temp directory used within Sandboxes
DEFAULT_TEMP_DIR: str = "/tmp"

# Max bytes per stdin chunk sent to the process
STDIN_CHUNK_SIZE: int = 64 * 1024  # 64KB

# Max protobuf messages buffered between the gRPC reader and the processing
# loop.  When the bounded queue is full the gRPC reader blocks, preventing
# unbounded memory growth in long-lived streams (follow-mode logs).
STREAMING_RESPONSE_QUEUE_SIZE: int = 256

# Max items buffered in the output queue between the gRPC processing loop
# and the consumer (StreamReader).  Larger than STREAMING_RESPONSE_QUEUE_SIZE
# because each item here is a single line/chunk rather than a protobuf
# message that may decode into many lines.
STREAMING_OUTPUT_QUEUE_SIZE: int = 4096

# Max bytes accumulated in the line buffer before flushing a partial line.
# Protects against memory exhaustion from newline-free log output (e.g. binary
# data or extremely long lines in follow mode).
MAX_LINE_BUFFER_BYTES: int = 1024 * 1024  # 1 MB

# Max number of resume attempts the log stream will make after a transient
# transport-level disconnect.  The first attempt is a fresh init; each
# subsequent attempt echoes the last-received session_id and cumulative
# offset.  Servers that do not advertise resume support (older builds, or
# servers that reply with an in-band SESSION_NOT_FOUND on the resume init)
# fall back to a fresh init, so this bound is a safety cap on retries
# regardless of server behavior.
STREAMING_RESUME_MAX_ATTEMPTS: int = 3

# Initial backoff between resume attempts.  Doubled on each subsequent
# attempt up to STREAMING_RESUME_MAX_BACKOFF_SECONDS.  Kept small because
# the server-side orphan window is short and burning it on sleeps defeats
# the purpose.
STREAMING_RESUME_BACKOFF_SECONDS: float = 0.5
STREAMING_RESUME_MAX_BACKOFF_SECONDS: float = 4.0


def _resolve_selector(
    override: Iterable[str] | None,
    default: Iterable[str] | None,
) -> list[str] | None:
    """Resolve a selector field using None/empty/defaults precedence.

    - If override is not None (including explicit empty list), return list(override).
    - Else if default is truthy (non-empty), return list(default).
    - Else return None.

    This captures the independent-precedence invariant used for ``runner_ids``
    (and historically other selector lists) across Sandbox and Session.

    Raises:
        TypeError: If ``override`` or ``default`` is a bare string. Strings
            are iterable in Python, so passing one would silently split it
            into characters (``"prod"`` -> ``["p", "r", "o", "d"]``). Callers
            must pass a sequence of strings (list/tuple), not a bare string.
    """
    if isinstance(override, str):
        raise TypeError("selector override must be a sequence of strings, not a bare string")
    if isinstance(default, str):
        raise TypeError("selector default must be a sequence of strings, not a bare string")
    if override is not None:
        return list(override)
    if default:
        return list(default)
    return None


def _merge_dicts(base: dict[str, str], additional: dict[str, str] | None) -> dict[str, str]:
    """Merge two string dicts, with additional values overriding base on collision."""
    merged = dict(base)
    if additional:
        merged.update(additional)
    return merged


def _normalize_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    """Normalize tag sequences and reject bare strings.

    Strings are iterable in Python, so accepting one would split it into
    characters (``"prod"`` -> ``("p", "r", "o", "d")``).
    """
    if tags is None:
        return ()
    if isinstance(tags, str):
        raise TypeError("tags must be a sequence of strings, not a bare string")

    normalized = tuple(tags)
    for tag in normalized:
        if not isinstance(tag, str):
            raise TypeError("tags must contain only strings")
    return normalized


def _validate_poll_config(
    poll_retry_budget_seconds: float,
    poll_rpc_timeout_seconds: float,
) -> None:
    """Validate poll config values. Raises ValueError on bad input.

    The NaN rejection is load-bearing: NaN would silently defeat the
    ``retry_deadline`` check in the retry loop (all comparisons with
    NaN return False, so a retry would never time out).
    """
    if not math.isfinite(poll_retry_budget_seconds) or poll_retry_budget_seconds < 0:
        raise ValueError(
            "poll_retry_budget_seconds must be a non-negative finite float "
            f"(got {poll_retry_budget_seconds!r}). Use 0.0 to disable retry."
        )
    if not math.isfinite(poll_rpc_timeout_seconds) or poll_rpc_timeout_seconds <= 0:
        raise ValueError(
            "poll_rpc_timeout_seconds must be a positive finite float "
            f"(got {poll_rpc_timeout_seconds!r})."
        )


@dataclass(frozen=True)
class SandboxDefaults:
    """Immutable configuration defaults for sandbox creation.

    All fields have sensible defaults. Override only what you need.

    There are two separate timeout concepts:
    - request_timeout_seconds: How long to wait for API responses (client-side)
    - max_lifetime_seconds: How long the sandbox runs before auto-termination (server-side)
      If not set, the backend controls the default lifetime.

    Tags enable filtering and organizing sandboxes. They are propagated to
    the backend and can be used to query sandboxes by tag.

    Attributes:
        container_image: Docker image for the sandbox container.
        command: Entrypoint command to run.
        args: Arguments passed to the command.
        base_url: CWSandbox API endpoint URL.
        auth: Authentication selection. Accepts an ``AuthStrategy``, resolved
            ``AuthHeaders``, or an ``AuthProvider``. ``None`` preserves a
            legacy process-global override when installed and otherwise uses
            ``AuthStrategy.COREWEAVE_API_KEY``.
        request_timeout_seconds: Client-side HTTP timeout in seconds for most
            RPCs. Poll Get RPCs use ``poll_rpc_timeout_seconds`` instead.
        create_retry_budget_seconds: Opt-in capacity retry budget per create
            placement attempt. Defaults to zero (no capacity retries).
            Retries only trusted runner-capacity/overload rejections, preserving
            the request ID. Does not retry quota, auth, or transport failures.
        poll_retry_budget_seconds: Wall-clock budget per retry burst (one trip
            to a stable status).  The budget resets on any successful response,
            so a long-lived sandbox that hits a transient error, recovers, then
            hits another much later gets a fresh budget each time.  Retryable
            transient codes are UNAVAILABLE, DEADLINE_EXCEEDED, and
            RESOURCE_EXHAUSTED.  Set to 0.0 to disable retries entirely.
        poll_rpc_timeout_seconds: Per-call timeout for poll Get RPCs. Kept
            separate from ``request_timeout_seconds`` so a wedged poll fails
            fast instead of blocking on the broader request timeout.
        max_lifetime_seconds: Server-side sandbox lifetime limit in seconds.
            None lets the backend control the default.
        temp_dir: Temp directory path inside the sandbox.
        tags: Tags for filtering and organizing sandboxes.
        runner_ids: Restrict to specific runner IDs (CKS). Pass an empty list to
            explicitly clear any default; pass None (the default) to inherit
            any configured default. Incompatible with serverless placement.
        placement_mode: ``PlacementMode`` (``serverless`` / ``cks``) or string.
        capacity_type: Default capacity type for direct creates. Template and
            file creates do not inherit it.
        placement_spillover: ``PlacementSpillover`` policy for a one-shot create
            retry on the alternate mode when the primary fails with a spillable
            capacity, placement, or resource-ceiling reason. Default ``STRICT``
            (no spill). Template sandboxes require ``STRICT``.
        resources: Resource configuration. Accepts ``ResourceOptions`` for separate
            requests/limits, or a flat dict for backward-compatible Guaranteed QoS.
        network: Deny-flag network options and optional create-time hostname
            grants via ``NetworkOptions``.
        services: Typed service ports (``Service``) for PUBLIC/PRIVATE/CUSTOM.
        volumes: Scratch or registered volumes (``ScratchVolumeOptions`` or
            ``RegisteredVolumeOptions``).
        runtime_class: Optional runtime-class pin (e.g. ``"gvisor"``).
        headless_services: Give services no dedicated virtual address. Their
            URLs are then cluster-internal and can change while RUNNING.
            None leaves it unset. Not applied to template or from-file
            creates.
        security_context: In-guest privilege for the single-container path.
            Not applied when ``containers=`` or ``defaults.containers`` is used.
        working_dir: Working directory for the single-container path.
            Not applied when a container list is used.
        object_storage_access: Temporary object-storage credentials.
        file_system_snapshot: Convenience single-mount FSS options via
            ``FileSystemSnapshotOptions``. Shareable mount defaults (mount_path,
            size); an explicit ``run()`` value replaces it wholesale. Prefer
            ``volumes=`` for multi-volume setups.
        containers: Optional multi-container spec (``Container``). Mutually
            exclusive with single-container fields on ``Sandbox.run()``.
            When this list is used, ``secrets``, ``environment_variables``,
            ``security_context``, and ``working_dir`` on these defaults
            are not applied; set them on each ``Container``.
        secrets: Secrets for the single-container path. Not applied when
            ``containers=`` or ``defaults.containers`` is used.
        environment_variables: Environment variables for the single-container
            path. Not applied when a container list is used.
        annotations: Kubernetes pod annotations (key-value string pairs).
            Merged with per-sandbox annotations; explicit values override defaults.
            Use for non-sensitive metadata only.
        data_plane_mode: Transport policy for exec, logs, and file operations.
            ``auto`` (default) prefers direct mTLS and falls back to the gateway;
            ``gateway`` disables direct access; ``direct`` requires it.

    Examples:
        ```python
        defaults = SandboxDefaults(
            container_image="python:3.12",
            command="/bin/sh",
            args=("-c", 'trap "exit 0" TERM INT; sleep infinity & wait'),
            request_timeout_seconds=60,
            max_lifetime_seconds=3600,  # 1 hour sandbox lifetime
            tags=("my-workload", "experiment-42"),
            environment_variables={"LOG_LEVEL": "info", "REGION": "us-west"},
            annotations={"team": "ml-infra"},
        )
        ```
    """

    container_image: str = DEFAULT_CONTAINER_IMAGE
    command: str = DEFAULT_COMMAND
    args: tuple[str, ...] = DEFAULT_ARGS
    base_url: str = DEFAULT_BASE_URL
    auth: AuthConfig | None = field(default=None, repr=False)
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    create_retry_budget_seconds: float = 0.0
    poll_retry_budget_seconds: float = DEFAULT_POLL_RETRY_BUDGET_SECONDS
    poll_rpc_timeout_seconds: float = DEFAULT_POLL_RPC_TIMEOUT_SECONDS
    max_lifetime_seconds: float | None = DEFAULT_MAX_LIFETIME_SECONDS
    temp_dir: str = DEFAULT_TEMP_DIR
    tags: tuple[str, ...] = field(default_factory=tuple)
    runner_ids: tuple[str, ...] | None = None
    placement_mode: PlacementMode | str | None = None
    capacity_type: CapacityType | str | None = None
    placement_spillover: PlacementSpillover | str = PlacementSpillover.STRICT
    resources: ResourceOptions | dict[str, Any] | None = None
    network: NetworkOptions | None = None
    services: tuple[Service, ...] | None = None
    volumes: tuple[ScratchVolumeOptions | RegisteredVolumeOptions, ...] | None = None
    runtime_class: str | None = None
    headless_services: bool | None = None
    security_context: SecurityContext | dict[str, Any] | None = None
    working_dir: str | None = None
    object_storage_access: ObjectStorageAccess | dict[str, Any] | None = None
    file_system_snapshot: FileSystemSnapshotOptions | dict[str, Any] | None = None
    containers: tuple[Container, ...] | None = None
    secrets: tuple[Secret, ...] | None = None
    environment_variables: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    data_plane_mode: DataPlaneMode | str = DataPlaneMode.AUTO

    def __post_init__(self) -> None:
        """Validate numeric poll configuration fields."""
        if (
            not math.isfinite(self.create_retry_budget_seconds)
            or self.create_retry_budget_seconds < 0
        ):
            raise ValueError("create_retry_budget_seconds must be finite and nonnegative")
        _validate_poll_config(
            self.poll_retry_budget_seconds,
            self.poll_rpc_timeout_seconds,
        )
        object.__setattr__(self, "tags", _normalize_tags(self.tags))
        spill = self.placement_spillover
        if isinstance(spill, str):
            object.__setattr__(self, "placement_spillover", PlacementSpillover(spill.lower()))
        mode = self.data_plane_mode
        if isinstance(mode, str):
            object.__setattr__(self, "data_plane_mode", DataPlaneMode(mode.lower()))

    def merge_tags(self, additional: Iterable[str] | None) -> list[str]:
        """Combine default tags with additional tags.

        Tags from both sources are included. Order is: defaults first,
        then additional tags appended.
        """
        base = list(self.tags)
        if additional is not None:
            base.extend(_normalize_tags(additional))
        return base

    def merge_environment_variables(self, additional: dict[str, str] | None) -> dict[str, str]:
        """Combine default environment variables with additional ones.

        Additional environment variables override defaults with the same key.
        """
        return _merge_dicts(self.environment_variables, additional)

    def merge_annotations(self, additional: dict[str, str] | None) -> dict[str, str]:
        """Combine default annotations with additional ones.

        Additional annotations override defaults with the same key.
        """
        return _merge_dicts(self.annotations, additional)

    def with_overrides(self, **kwargs: Any) -> SandboxDefaults:
        """Create new defaults with some values overridden."""
        return replace(self, **kwargs)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> SandboxDefaults:
        """Build ``SandboxDefaults`` from a mapping, coercing nested fields.

        Accepts plain dicts or OmegaConf ``DictConfig`` objects.  Unknown
        keys are silently ignored so callers can pass a config section
        that may contain extra fields. ``display_name`` raises ``TypeError``
        because a shared default name would collide.

        Coercions applied:
        - ``network`` dict -> ``NetworkOptions``
        - ``secrets`` list of dicts -> tuple of ``Secret``
        - ``services`` list of dicts -> tuple of ``Service``
        - ``volumes`` list of dicts -> tuple of scratch/registered volume options
        - ``containers`` list of dicts -> tuple of ``Container``
        - ``security_context`` dict -> ``SecurityContext``
        - ``object_storage_access`` dict -> ``ObjectStorageAccess``
        - ``args``, ``tags``, ``runner_ids``, ``services``, ``volumes``,
          ``containers`` lists -> tuples
        - ``resources``, ``environment_variables`` -> plain ``dict``
        """
        if d is None:
            return cls()
        for removed in ("profile_ids", "profile_names"):
            if removed in d:
                raise TypeError(
                    f"SandboxDefaults.from_dict() does not accept {removed!r}; "
                    "profiles were removed in 1.x"
                )
        if "display_name" in d:
            raise TypeError(
                "SandboxDefaults does not accept 'display_name': names are unique "
                "among active sandboxes, so a shared default would collide. "
                "Pass display_name= to each create call instead"
            )
        valid = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {k: v for k, v in d.items() if k in valid}
        # Drop None values for non-optional fields so they fall back to
        # dataclass defaults rather than creating invalid instances.
        _non_optional = (
            "container_image",
            "command",
            "args",
            "base_url",
            "request_timeout_seconds",
            "create_retry_budget_seconds",
            "poll_retry_budget_seconds",
            "poll_rpc_timeout_seconds",
            "temp_dir",
            "tags",
            "environment_variables",
            "data_plane_mode",
        )
        for key in _non_optional:
            if key in kwargs and kwargs[key] is None:
                del kwargs[key]
        # Coerce network dict -> NetworkOptions (preserve None)
        net = kwargs.get("network")
        if net is not None and not isinstance(net, NetworkOptions):
            kwargs["network"] = NetworkOptions(**net)
        # Coerce file_system_snapshot dict -> FileSystemSnapshotOptions (preserve None)
        fss = kwargs.get("file_system_snapshot")
        if fss is not None and not isinstance(fss, FileSystemSnapshotOptions):
            kwargs["file_system_snapshot"] = FileSystemSnapshotOptions(**fss)
        # Coerce secrets list of dicts -> tuple of Secret (preserve None)
        secrets = kwargs.get("secrets")
        if secrets is not None:
            kwargs["secrets"] = tuple(
                Secret(**s) if not isinstance(s, Secret) else s for s in secrets
            )
        # Coerce sequences -> tuples for tuple fields (reject bare strings)
        for key in ("args", "tags", "runner_ids"):
            val = kwargs.get(key)
            if val is None or isinstance(val, tuple):
                continue
            if isinstance(val, str):
                raise TypeError(f"{key} must be a sequence of strings, not a bare string")
            kwargs[key] = tuple(val)
        services = kwargs.get("services")
        if services is not None:
            kwargs["services"] = tuple(Service(**s) if isinstance(s, dict) else s for s in services)
        volumes = kwargs.get("volumes")
        if volumes is not None:
            kwargs["volumes"] = tuple(_coerce_volume_options(v) for v in volumes)
        containers = kwargs.get("containers")
        if containers is not None:
            kwargs["containers"] = tuple(_coerce_container(c) for c in containers)
        kwargs["security_context"] = _coerce_security_context(kwargs.get("security_context"))
        kwargs["object_storage_access"] = _coerce_object_storage_access(
            kwargs.get("object_storage_access")
        )
        # Coerce resources: preserve ResourceOptions, convert mappings to dicts
        res = kwargs.get("resources")
        if res is not None and not isinstance(res, ResourceOptions):
            kwargs["resources"] = dict(res)
        # Coerce mapping types -> plain dicts for protobuf compat
        for key in ("environment_variables",):
            if key in kwargs and kwargs[key] is not None and not isinstance(kwargs[key], dict):
                kwargs[key] = dict(kwargs[key])
        return cls(**kwargs)
