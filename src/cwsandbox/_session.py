# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

from __future__ import annotations

import asyncio
import builtins
import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from cwsandbox._auth import AuthConfig
from cwsandbox._defaults import DEFAULT_BASE_URL, SandboxDefaults, _resolve_selector
from cwsandbox._function import RemoteFunction
from cwsandbox._loop_manager import _LoopManager
from cwsandbox._types import (
    CapacityType,
    Container,
    DataPlaneMode,
    ExecOutcome,
    FileSystemSnapshotOptions,
    ImagePullCredentials,
    NetworkOptions,
    ObjectStorageAccess,
    OperationRef,
    PlacementMode,
    PlacementSpillover,
    RegisteredVolumeOptions,
    ResourceOptions,
    ScratchVolumeOptions,
    Secret,
    SecurityContext,
    Service,
)
from cwsandbox._wandb import WandbReporter
from cwsandbox.exceptions import SandboxError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cwsandbox._sandbox import Sandbox

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


class Session:
    """Manages sandbox lifecycle and provides function execution.

    Use a session when:
    - Creating multiple sandboxes with shared configuration
    - Executing Python functions in sandboxes
    - You want automatic cleanup of orphaned sandboxes

    Args:
        defaults: Sandbox configuration defaults to apply to all sandboxes
            created by this session.
        report_to: Controls metrics reporting integrations.
            - None (default): Auto-detect. Logs to wandb if WANDB_API_KEY is set
              and an active wandb run exists.
            - []: Disable all reporting.
            - ["wandb"]: Explicitly enable wandb reporting.
        auth: Authentication strategy, resolved headers, or provider. Overrides
            ``defaults.auth`` when provided.

    Metrics are automatically tracked when exec() completes on any sandbox
    associated with this session. Use log_metrics(step=N) to log metrics
    at specific training steps.

    Examples:
        ```python
        defaults = SandboxDefaults(container_image="python:3.11")

        # Sync context manager
        with Session(defaults) as session:
            # Create sandboxes with session defaults (auto-start on first operation)
            sb1 = session.sandbox(command="sleep", args=["infinity"])
            sb2 = session.sandbox(command="sleep", args=["infinity"])

            # Execute commands - metrics tracked automatically
            result = sb1.exec(["echo", "hello"]).result()

            # Execute functions in sandboxes
            @session.function()
            def compute(x: int, y: int) -> int:
                return x + y

            result = compute.remote(2, 3).result()  # Returns OperationRef
            print(result)  # 5

        # Session automatically cleans up all sandboxes on exit

        # Async context manager also supported
        async with Session(defaults) as session:
            sb = session.sandbox(command="sleep", args=["infinity"])
            result = await sb.exec(["echo", "hello"])

        # Explicit wandb reporting with step correlation
        with Session(defaults, report_to=["wandb"]) as session:
            for step in range(100):
                sb = session.sandbox(...)
                result = sb.exec(...).result()  # Metrics tracked automatically
                session.log_metrics(step=step)  # Log at training step

        # Disable all reporting
        with Session(defaults, report_to=[]) as session:
            sb = session.sandbox(...)
        ```
    """

    def __init__(
        self,
        defaults: SandboxDefaults | Mapping[str, Any] | None = None,
        report_to: list[str] | None = None,
        *,
        auth: AuthConfig | None = None,
    ) -> None:
        if isinstance(defaults, SandboxDefaults):
            self._defaults = defaults
        elif isinstance(defaults, Mapping) or defaults is None:
            self._defaults = SandboxDefaults.from_dict(defaults)
        else:
            raise TypeError(
                f"defaults must be SandboxDefaults, Mapping, or None, got {type(defaults).__name__}"
            )
        if auth is not None:
            self._defaults = self._defaults.with_overrides(auth=auth)
        self._sandboxes: dict[int, Sandbox] = {}
        self._closed = False
        self._loop_manager = _LoopManager.get()
        self._loop_manager.register_session(self)
        self._reporter = self._init_reporter(report_to)

    def __repr__(self) -> str:
        status = "closed" if self._closed else "open"
        return f"<Session sandboxes={len(self._sandboxes)} status={status}>"

    def _init_reporter(self, report_to: list[str] | None) -> WandbReporter | None:
        """Initialize metrics reporter based on report_to configuration.

        Args:
            report_to: Reporting configuration.
                - None: Auto-detect (create reporter, let it check for run lazily)
                - []: Disable all reporting
                - ["wandb"]: Explicit wandb reporting

        Returns:
            WandbReporter instance if reporting enabled, None otherwise.
        """
        if report_to is not None and len(report_to) == 0:
            return None

        if report_to is None:
            # Always create reporter for auto-detect mode.
            # WandbReporter._get_run() checks lazily, so this works even
            # if wandb.run is created after Session (common in training loops).
            return WandbReporter()

        unsupported = [r for r in report_to if r != "wandb"]
        if unsupported:
            logger.warning("Unsupported report_to values ignored: %s", unsupported)

        if "wandb" in report_to:
            return WandbReporter()

        return None

    def _record_sandbox_created(self) -> None:
        """Record that a sandbox was requested via the session.

        Called when session.sandbox() or @session.function() creates a
        Sandbox object. This counts requested sandboxes, not necessarily
        started ones - a sandbox created but never used is still counted.
        """
        if self._reporter is not None:
            self._reporter.record_sandbox_created()

    def _record_exec_outcome(self, outcome: ExecOutcome, sandbox_id: str | None = None) -> None:
        """Record an exec() call outcome (delegates to reporter)."""
        if self._reporter is not None:
            self._reporter.record_exec_outcome(outcome, sandbox_id)

    def _record_startup_time(self, startup_seconds: float) -> None:
        """Record sandbox startup time (delegates to reporter)."""
        if self._reporter is not None:
            self._reporter.record_startup_time(startup_seconds)

    def log_metrics(self, step: int | None = None, *, reset: bool = True) -> bool:
        """Log accumulated sandbox metrics to wandb.

        Call this during training to correlate sandbox usage with training steps.
        Metrics are automatically tracked when exec() completes, so users only
        need to call log_metrics() for step correlation.

        Metrics are also logged automatically on session close.

        Args:
            step: Training step to associate with metrics. If provided, metrics
                are logged at this step number in wandb.
            reset: If True (default), reset accumulated metrics after a successful
                log. Metrics are preserved if log() fails (no active wandb run).
                Set to False to keep accumulating regardless.

        Returns:
            True if metrics were logged, False if no reporter configured
            or no active wandb run.

        Examples:
            ```python
            with Session(defaults, report_to=["wandb"]) as session:
                for step in range(100):
                    sb = session.sandbox(...)
                    result = sb.exec(...).result()  # Metrics tracked automatically
                    session.log_metrics(step=step)  # Log at each step
            ```
        """
        if self._reporter is None:
            return False

        result = self._reporter.log(step=step)
        if reset and result:
            self._reporter.reset()
        return result

    def get_metrics(self) -> dict[str, Any]:
        """Get current accumulated metrics.

        Returns:
            Dictionary with cwsandbox/* prefixed metric names and values.
            Empty dict if no reporter is configured.
        """
        if self._reporter is None:
            return {}
        return self._reporter.get_metrics()

    @property
    def sandbox_count(self) -> int:
        """Number of sandboxes currently tracked by this session."""
        return len(self._sandboxes)

    def __enter__(self) -> Session:
        """Enter sync context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit sync context manager, stop all sandboxes."""
        self.close().result()

    async def __aenter__(self) -> Session:
        """Enter async context manager."""
        # TODO: Implement backend pre-warming optimizations
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Exit async context manager, stop all sandboxes."""
        # Route through close() which uses _LoopManager to ensure cleanup
        # runs in the correct event loop context
        await self.close()

    def close(self) -> OperationRef[None]:
        """Stop all managed sandboxes, return OperationRef immediately.

        Returns:
            OperationRef[None]: Use .result() to block until all sandboxes stopped.

        Raises:
            SandboxError: If one or more running sandboxes failed to stop.

        Examples:
            ```python
            session.close().result()  # Block until all sandboxes stopped
            ```
        """
        future = self._loop_manager.run_async(self._close_async())
        return OperationRef(future)

    def _flush_metrics(self) -> None:
        """Log and reset any accumulated metrics.

        Exceptions are caught and logged to avoid disrupting session close.
        """
        try:
            if self._reporter and self._reporter.has_metrics:
                if self._reporter.log():
                    self._reporter.reset()
        except Exception as e:
            logger.warning("Failed to flush metrics during session close: %s", e)

    async def _close_async(self) -> None:
        """Internal async: Stop all managed sandboxes concurrently."""
        if self._closed:
            return

        self._closed = True

        if not self._sandboxes:
            self._flush_metrics()
            return

        sandboxes = list(self._sandboxes.values())
        self._sandboxes.clear()

        results = await asyncio.gather(
            *[sandbox._stop_async() for sandbox in sandboxes],
            return_exceptions=True,
        )

        self._flush_metrics()

        errors: list[Exception] = []
        for sandbox, result in zip(sandboxes, results, strict=True):
            if isinstance(result, Exception):
                logger.warning(
                    "Failed to stop sandbox %s: %s",
                    id(sandbox),
                    result,
                    exc_info=result,
                )
                errors.append(result)

        if errors:
            raise SandboxError(
                f"Failed to stop {len(errors)} sandbox(es). Some sandboxes may still be running."
            ) from ExceptionGroup("Sandbox stop failures", errors)

    def _register_sandbox(self, sandbox: Sandbox) -> None:
        """Register a sandbox for tracking."""
        self._activate_cleanup_handlers()
        self._sandboxes[id(sandbox)] = sandbox

    def _activate_cleanup_handlers(self) -> None:
        """Activate cleanup from the current ownership-requesting thread."""
        from cwsandbox._cleanup import _activate_cleanup_handlers

        _activate_cleanup_handlers()

    def _deregister_sandbox(self, sandbox: Sandbox) -> None:
        """Deregister a sandbox from tracking."""
        self._sandboxes.pop(id(sandbox), None)

    def sandbox(
        self,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        container_image: str | None = None,
        tags: list[str] | None = None,
        runner_ids: list[str] | None = None,
        resources: ResourceOptions | dict[str, Any] | None = None,
        mounted_files: list[dict[str, Any]] | None = None,
        network: NetworkOptions | dict[str, Any] | None = None,
        network_config_id: str | None = None,
        services: list[Service] | tuple[Service, ...] | None = None,
        volumes: (
            list[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any]]
            | tuple[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any], ...]
            | None
        ) = None,
        file_system_snapshot: FileSystemSnapshotOptions | dict[str, Any] | None = None,
        placement_mode: PlacementMode | str | None = None,
        capacity_type: CapacityType | str | None = None,
        placement_spillover: PlacementSpillover | str | None = None,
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
        request_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str | None = None,
        auth: AuthConfig | None = None,
        containers: Sequence[Container | Mapping[str, Any]] | None = None,
        display_name: str | None = None,
        **kwargs: Any,
    ) -> Sandbox:
        """Create an unstarted sandbox with session defaults.

        Returns immediately without any network calls. The sandbox
        auto-starts on first operation (exec, read_file, write_file,
        wait), or can be started explicitly with start().result().

        Args:
            command: Command to run in sandbox
            args: Arguments for the command
            container_image: Container image to use
            tags: Tags for the sandbox (merged with session defaults, including
                when ``template_id`` is set, so ``list()``/``adopt`` can find
                the sandbox). Environment variables and annotations do not
                merge on the template path (template-owned spec).
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Optional CKS runner pin (incompatible with serverless
                and with ``placement_spillover='serverless_then_cks'``)
            resources: Resource configuration. Accepts ResourceOptions for separate
                requests/limits, or a flat dict for backward-compatible Guaranteed QoS.
            mounted_files: Files to mount into the sandbox at startup. Each dict
                should have ``mount_path`` (str) and ``file_content`` (bytes).
                Note: Mounted files are read-only at runtime. To modify a file,
                use ``sandbox.write_file()`` after the sandbox is running.
            s3_mount: Removed in 1.x; passing a value raises ``TypeError``.
            ports: Removed in 1.x; use ``services=[Service(...)]`` instead.
            network: ``NetworkOptions`` (or dict) with deny flags and optional
                create-time hostname grants. Port exposure uses ``services=``.
            network_config_id: Bind an existing unbound ``NetworkConfig``
                instead of ``network`` (mutually exclusive).
            capacity_type: Requested capacity (``on_demand`` or ``preemptible``).
            file_system_snapshot: Convenience single-mount FSS options
                (``FileSystemSnapshotOptions`` or dict). Prefer ``volumes=`` for
                multi-volume setups.
            max_timeout_seconds: Removed in 1.x; use ``request_timeout_seconds``.
            request_timeout_seconds: Client-side HTTP timeout for sandbox RPCs.
                Defaults to the session's ``SandboxDefaults.request_timeout_seconds``.
            data_plane_mode: Override the session's data-plane transport policy.
            auth: Authentication strategy, resolved headers, or provider. Overrides
                the session default for this sandbox.
            environment_variables: Environment variables to inject into the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive config only.
            annotations: Kubernetes pod annotations for the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive metadata only.
            secrets: Secrets to inject as environment variables.
                Merged with session defaults (defaults first, then this list).
            containers: Multi-container spec. Mutually exclusive with
                single-container kwargs. Replaces session
                ``defaults.secrets``, ``environment_variables``,
                ``security_context``, and ``working_dir``; put those on
                each ``Container``. Not used by ``@session.function()``.
            display_name: Optional name for this sandbox. Not inherited from
                session defaults. Same rules as ``Sandbox.run()``.
            headless_services: Give services no dedicated virtual address.
                Defaults to the session's ``SandboxDefaults.headless_services``.
                See ``Sandbox.run()``.

        Returns:
            An unstarted Sandbox registered with the session.

        Raises:
            SandboxError: If the session has been closed.

        Examples:
            ```python
            with Session(defaults) as session:
                # Auto-start: sandbox starts on first exec()
                sb = session.sandbox(command="sleep", args=["infinity"])
                result = sb.exec(["echo", "hello"]).result()

                # Explicit start for control over timing
                sb2 = session.sandbox(command="sleep", args=["infinity"])
                sb2.start().result()
                sb2.wait()
                result = sb2.exec(["echo", "hello"]).result()
            ```
        """
        if self._closed:
            raise SandboxError(
                "Cannot create sandbox: session is closed. "
                "Create a new session or call sandbox() before close()."
            )

        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            elif not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )

        from cwsandbox._sandbox import Sandbox

        if kwargs:
            bad = ", ".join(sorted(kwargs))
            raise TypeError(
                f"session.sandbox() got unexpected keyword argument(s): {bad}. "
                "profile_ids/profile_names/s3_mount/ports/max_timeout_seconds were removed in 1.x"
            )

        effective_request_timeout = (
            request_timeout_seconds
            if request_timeout_seconds is not None
            else self._defaults.request_timeout_seconds
        )

        sandbox = Sandbox(
            command=command,
            args=args,
            container_image=container_image,
            tags=tags,
            runner_ids=runner_ids,
            resources=resources,
            mounted_files=mounted_files,
            network=network,
            network_config_id=network_config_id,
            services=services,
            volumes=volumes,
            file_system_snapshot=file_system_snapshot,
            placement_mode=placement_mode,
            capacity_type=capacity_type,
            placement_spillover=placement_spillover,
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
            request_timeout_seconds=effective_request_timeout,
            data_plane_mode=data_plane_mode,
            auth=auth,
            containers=containers,
            display_name=display_name,
            defaults=self._defaults,
            _session=self,
        )
        self._register_sandbox(sandbox)
        self._record_sandbox_created()

        return sandbox

    def list(
        self,
        *,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        profile_ids: builtins.list[str] | None = None,
        profile_names: builtins.list[str] | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        adopt: bool = False,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> OperationRef[builtins.list[Sandbox]]:
        """List sandboxes, optionally adopting them into this session.

        Automatically includes the session's default tags in the filter.
        This helps you find sandboxes created by this session or
        a previous run with the same defaults.

        Set ``show_terminated=True`` to widen the search to include terminal
        sandboxes (``completed``, ``failed``, and legacy ``terminated``).
        By default, this method returns only active (non-terminal) sandboxes.
        A terminal status filter (for example, ``status="completed"``) also widens
        the search automatically.

        Args:
            tags: Additional tags to filter by (merged with session's default tags)
            status: Filter by status
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Filter by runner IDs (defaults to session's runner_ids if set)
            volume_ids: Filter to sandboxes attached to these registered Volume IDs
            show_terminated: If ``True``, include terminal sandboxes (``completed``,
                ``failed``, and legacy ``terminated``). Defaults to ``False``.
            adopt: If True, register discovered sandboxes with this session
                   so they are stopped when the session closes

        Returns:
            OperationRef[list[Sandbox]]: Use .result() to block for results,
            or await directly in async contexts.

        Examples:
            ```python
            # Session defaults include a tag for this application/run
            defaults = SandboxDefaults(tags=("my-app", "run-abc123"))

            with Session(defaults) as session:
                # Sync usage - automatically filters by ["my-app", "run-abc123"]
                orphans = session.list(adopt=True).result()

                # Can add additional filters
                running = session.list(status="running").result()

                # Include stopped sandboxes for cleanup or audit
                all_sandboxes = session.list(show_terminated=True).result()

            # Async usage
            async with Session(defaults) as session:
                orphans = await session.list(adopt=True)
            ```
        """
        if adopt:
            self._activate_cleanup_handlers()
        future = self._loop_manager.run_async(
            self._list_async(
                tags=tags,
                status=status,
                profile_ids=profile_ids,
                profile_names=profile_names,
                runner_ids=runner_ids,
                show_terminated=show_terminated,
                adopt=adopt,
                volume_ids=volume_ids,
            )
        )
        return OperationRef(future)

    async def _list_async(
        self,
        *,
        tags: builtins.list[str] | None = None,
        status: str | None = None,
        profile_ids: builtins.list[str] | None = None,
        profile_names: builtins.list[str] | None = None,
        runner_ids: builtins.list[str] | None = None,
        show_terminated: bool = False,
        adopt: bool = False,
        volume_ids: builtins.list[str] | tuple[str, ...] | None = None,
    ) -> builtins.list[Sandbox]:
        """Internal async: List sandboxes, optionally adopting them into this session."""
        from cwsandbox._sandbox import Sandbox

        merged_tags = self._defaults.merge_tags(tags)

        if profile_ids is not None or profile_names is not None:
            raise TypeError("profile_ids/profile_names were removed in cwsandbox 1.x")
        effective_profile_ids = None
        effective_profile_names = None
        effective_runner_ids = _resolve_selector(runner_ids, self._defaults.runner_ids)

        sandboxes = await Sandbox._list_async(
            tags=merged_tags if merged_tags else None,
            status=status,
            profile_ids=effective_profile_ids,
            profile_names=effective_profile_names,
            runner_ids=effective_runner_ids,
            show_terminated=show_terminated,
            volume_ids=volume_ids,
            base_url=None
            if self._defaults.base_url == DEFAULT_BASE_URL
            else self._defaults.base_url,
            auth=self._defaults.auth,
            timeout_seconds=self._defaults.request_timeout_seconds,
            poll_retry_budget_seconds=self._defaults.poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=self._defaults.poll_rpc_timeout_seconds,
            data_plane_mode=self._defaults.data_plane_mode,
        )

        if adopt:
            for sb in sandboxes:
                self._register_sandbox(sb)
                sb._session = self

        return sandboxes

    def from_id(
        self,
        sandbox_id: str,
        *,
        adopt: bool = True,
    ) -> OperationRef[Sandbox]:
        """Attach to an existing sandbox, optionally adopting it into this session.

        Accepts an ID or the display name of an active sandbox, like
        ``Sandbox.from_id()``.

        Args:
            sandbox_id: The ID or display name of the existing sandbox
            adopt: If True (default), register the sandbox with this session

        Returns:
            OperationRef[Sandbox]: Use .result() to block for the Sandbox instance,
            or await directly in async contexts.

        Examples:
            ```python
            with Session(defaults) as session:
                # Sync usage - reconnect to a sandbox
                sb = session.from_id("sandbox-abc123").result()
                result = sb.exec(["echo", "hello"]).result()
            # sb is stopped when session exits

            # Async usage
            async with Session(defaults) as session:
                sb = await session.from_id("sandbox-abc123")
                result = await sb.exec(["echo", "hello"])
            ```
        """
        if adopt:
            self._activate_cleanup_handlers()
        future = self._loop_manager.run_async(self._from_id_async(sandbox_id, adopt=adopt))
        return OperationRef(future)

    async def _from_id_async(
        self,
        sandbox_id: str,
        *,
        adopt: bool = True,
    ) -> Sandbox:
        """Internal async: Attach to an existing sandbox, optionally adopting it."""
        from cwsandbox._sandbox import Sandbox

        sandbox = await Sandbox._from_id_async(
            sandbox_id,
            base_url=None
            if self._defaults.base_url == DEFAULT_BASE_URL
            else self._defaults.base_url,
            auth=self._defaults.auth,
            timeout_seconds=self._defaults.request_timeout_seconds,
            poll_retry_budget_seconds=self._defaults.poll_retry_budget_seconds,
            poll_rpc_timeout_seconds=self._defaults.poll_rpc_timeout_seconds,
            data_plane_mode=self._defaults.data_plane_mode,
        )

        if adopt:
            self._register_sandbox(sandbox)
            sandbox._session = self

        return sandbox

    def adopt(self, sandbox: Sandbox) -> None:
        """Adopt an existing Sandbox instance into this session for cleanup tracking.

        Use this when you have a Sandbox from Sandbox.list() or Sandbox.from_id()
        that you want to be automatically stopped when the session closes.

        Args:
            sandbox: A Sandbox instance to track

        Raises:
            SandboxError: If the session is closed
            ValueError: If the sandbox has no sandbox_id

        Examples:
            ```python
            with Session(defaults) as session:
                # Get sandboxes via class method
                sandboxes = Sandbox.list(tags=["my-job"]).result()

                # Adopt them into the session
                for sb in sandboxes:
                    session.adopt(sb)

                # Now they'll be stopped when session closes
            ```
        """
        if self._closed:
            raise SandboxError("Cannot adopt sandbox: session is closed")
        if sandbox.sandbox_id is None:
            raise ValueError("Cannot adopt sandbox without sandbox_id")

        self._register_sandbox(sandbox)
        sandbox._session = self

    def function(
        self,
        *,
        container_image: str | None = None,
        temp_dir: str | None = None,
        runner_ids: builtins.list[str] | None = None,
        resources: ResourceOptions | dict[str, Any] | None = None,
        mounted_files: Sequence[dict[str, Any]] | None = None,
        network: NetworkOptions | dict[str, Any] | None = None,
        services: Sequence[Service] | None = None,
        volumes: (
            Sequence[ScratchVolumeOptions | RegisteredVolumeOptions | dict[str, Any]] | None
        ) = None,
        file_system_snapshot: FileSystemSnapshotOptions | dict[str, Any] | None = None,
        placement_mode: PlacementMode | str | None = None,
        capacity_type: CapacityType | str | None = None,
        placement_spillover: PlacementSpillover | str | None = None,
        runtime_class: str | None = None,
        headless_services: bool | None = None,
        security_context: SecurityContext | dict[str, Any] | None = None,
        working_dir: str | None = None,
        object_storage_access: ObjectStorageAccess | dict[str, Any] | None = None,
        environment_variables: dict[str, str] | None = None,
        annotations: dict[str, str] | None = None,
        request_timeout_seconds: float | None = None,
        data_plane_mode: DataPlaneMode | str | None = None,
        **kwargs: Any,
    ) -> Callable[[Callable[P, R]], RemoteFunction[P, R]]:
        """Decorator to execute a Python function in a sandbox.

        Each function call creates an ephemeral sandbox, executes the function,
        and returns the result. The sandbox is automatically cleaned up.

        The decorated function must be synchronous. Async functions are not supported.

        Args:
            container_image: Override session's default image for this function
            temp_dir: Override temp directory for payload/result files in sandbox.
                Defaults to session default. Created if missing.
            profile_ids: Removed in 1.x; passing a value raises ``TypeError``.
            profile_names: Removed in 1.x; passing a value raises ``TypeError``.
            runner_ids: Optional CKS runner pin (incompatible with serverless
                and with ``placement_spillover='serverless_then_cks'``)
            capacity_type: Requested capacity (``on_demand`` or ``preemptible``).
            resources: Resource configuration. Accepts ResourceOptions for separate
                requests/limits, or a flat dict for backward-compatible Guaranteed QoS.
            mounted_files: Files to mount into the sandbox at startup. Each dict
                should have ``mount_path`` (str) and ``file_content`` (bytes).
                Note: Mounted files are read-only at runtime. To modify a file,
                use ``sandbox.write_file()`` after the sandbox is running.
            s3_mount: Removed in 1.x; passing a value raises ``TypeError``.
            ports: Removed in 1.x; use ``services=[Service(...)]`` instead.
            network: ``NetworkOptions`` (or dict) with deny flags and optional
                create-time hostname grants. Port exposure uses ``services=``.
            file_system_snapshot: Convenience single-mount FSS options
                (``FileSystemSnapshotOptions`` or dict). Prefer ``volumes=`` for
                multi-volume setups.
            max_timeout_seconds: Removed in 1.x; use ``request_timeout_seconds``.
            request_timeout_seconds: Client-side HTTP timeout for sandbox RPCs.
                Defaults to the session's ``SandboxDefaults.request_timeout_seconds``.
            data_plane_mode: Override the session's data-plane transport policy.
            environment_variables: Environment variables to inject into the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive config only.
            annotations: Kubernetes pod annotations for the sandbox.
                Merges with and overrides matching keys from the session defaults.
                Use for non-sensitive metadata only.

        Returns:
            A decorator that wraps a function as a RemoteFunction

        Examples:
            ```python
            with Session(defaults) as session:
                @session.function()
                def compute(x: int, y: int) -> int:
                    return x + y

                # Call .remote() to execute in sandbox
                ref = compute.remote(2, 3)  # Returns OperationRef immediately
                result = ref.result()       # Block for result
                print(result)  # 5

                # Or use await in async context
                result = await compute.remote(2, 3)

                # Execute locally for testing
                result = compute.local(2, 3)

                # Map over multiple inputs in parallel
                refs = compute.map([(1, 2), (3, 4), (5, 6)])
                results = [ref.result() for ref in refs]
            ```
        """
        if network is not None:
            if isinstance(network, dict):
                network = NetworkOptions(**network)
            elif not isinstance(network, NetworkOptions):
                raise TypeError(
                    f"network must be NetworkOptions, dict, or None, got {type(network).__name__}"
                )

        def decorator(f: Callable[P, R]) -> RemoteFunction[P, R]:
            if kwargs:
                bad = ", ".join(sorted(kwargs))
                raise TypeError(
                    f"session.function() got unexpected keyword argument(s): {bad}. "
                    "profile_ids/profile_names/s3_mount/ports/max_timeout_seconds "
                    "were removed in 1.x"
                )
            return RemoteFunction(
                f,
                session=self,
                container_image=container_image,
                temp_dir=temp_dir or self._defaults.temp_dir,
                runner_ids=runner_ids,
                resources=resources,
                mounted_files=list(mounted_files) if mounted_files is not None else None,
                network=network,
                services=list(services) if services is not None else None,
                volumes=list(volumes) if volumes is not None else None,
                file_system_snapshot=file_system_snapshot,
                placement_mode=placement_mode,
                capacity_type=capacity_type,
                placement_spillover=placement_spillover,
                runtime_class=runtime_class,
                headless_services=headless_services,
                security_context=security_context,
                working_dir=working_dir,
                object_storage_access=object_storage_access,
                environment_variables=environment_variables,
                annotations=annotations,
                request_timeout_seconds=request_timeout_seconds,
                data_plane_mode=data_plane_mode,
            )

        return decorator
