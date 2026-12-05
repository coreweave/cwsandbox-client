# AGENTS.md

This file provides guidance to AI coding assistants when working with code in this repository.

## Project Overview

Python client library for CoreWeave Sandbox - a remote code execution platform. The SDK provides a sync/async hybrid API for creating, managing, and executing code in containerized sandbox environments.

**API dialect:** package **1.0.x+** speaks Sandbox **v1** only (prefer `cwsandbox>=1.0.0`; `0.27.0` is the same cutover under the prior 0.x tag). Callers that still need v1beta2 must pin **`cwsandbox==0.26.x`**. There is no hybrid / dual-dialect mode in one install.

## Public API and Documentation

When adding, removing, or renaming public exports in `src/cwsandbox/__init__.py`, the API reference generator in the `coreweave/docs` repo needs its `MANIFEST_GROUPS` updated (in `utils/cwsandbox-api-ref/generate.py`). Docstrings use Google style with `Examples:` and `Attributes:` sections for structured parsing by Griffe.

## Development Setup

See [DEVELOPMENT.md](DEVELOPMENT.md) for setup, workflow, and all development tasks.

## Architecture

### Core Classes

**`Sandbox`** (`_sandbox.py`): Main entry point with sync/async hybrid API. All methods return immediately; operations execute in background via `_LoopManager`.

Construction patterns:
```python
# Factory method (recommended)
sb = Sandbox.run("echo", "hello")  # Returns immediately
result = sb.exec(["echo", "more"]).result()  # Block for result
sb.stop().result()  # Block for completion

# Context manager (recommended for most use cases)
with Sandbox.run() as sb:  # Default command keeps sandbox alive
    result = sb.exec(["echo", "hello"]).result()
# Automatically stopped on exit

# Streaming output before getting result
with Sandbox.run() as sb:
    process = sb.exec(["echo", "hello"])
    for line in process.stdout:  # Stream lines as they arrive
        print(line, end="")
    result = process.result()  # Get final ProcessResult

# Async context manager
async with Sandbox.run() as sb:
    result = await sb.exec(["echo", "hello"])
```

Key methods:
- `run(*args, **kwargs)`: Create and start sandbox (CreateSandbox), returning after backend acceptance and any needed share-token recovery. Accepts advanced configuration kwargs (see below). Rejects removed kwargs (`profile_ids`, `profile_names`, `s3_mount`, `ports`, `max_timeout_seconds`) with `TypeError`.
- `run_from_template(template_id, /, *args, command=None, defaults=None, **kwargs)`: Create from an org template (CreateSandboxFromTemplate) with replace-on-presence overlays.
- `run_from_file(contents, /, *, primary_service=None, file_type=COMPOSE, control=UNSPECIFIED, image_pull_credentials=None, image_overrides=None, default_resources=None, **kwargs)`: Create from Compose YAML (CreateSandboxFromFile). `contents` is a filesystem path (`str` / `Path`) or raw YAML `bytes` (sent as-is; 256 KiB cap). A `str` is always opened as a path; encode Compose text with `.encode("utf-8")`. Pull-only: leftover `build:` is `CWSANDBOX_NOT_IMPLEMENTED`. Same `request_id` with different bytes (including whitespace) is `CWSANDBOX_REQUEST_ID_CONFLICT`. Accepts `placement_mode`, `runner_ids`, `network`, tags, annotations, `object_storage_access`, `max_lifetime_seconds`, `request_id`, `display_name`. Rejects volumes, published services, `runtime_class`, `headless_services`, `network_ids`, `build_contexts`, and non-strict `placement_spillover`. Reuse `wait()`; do not wait for `PREPARING`. Get returns the translated spec, not the source file. `primary_service` is required unless `control=SandboxControl.CONTAINER_ENGINE`, which runs the file as written under Docker Compose in a container named `cws-engine`: `wait()` returns once `docker compose up --wait` succeeds, every exec/shell/log/file call reaches `cws-engine` (manage services with `exec(["docker", "compose", ...])`), and startup can exceed the default `request_timeout_seconds`, so pass explicit `wait(timeout=...)` / `exec(..., timeout_seconds=...)`. `image_pull_credentials` is a list of `ImagePullCredentials` (one per registry) in both modes; a single credential raises `TypeError`.
- `start()`: Send create request, return `OperationRef[None]`. Call `.result()` to block until backend accepts and any needed share-token recovery finishes (15s overall, up to 5s per replay, capped by a lower `request_timeout_seconds`). Freezes one create `request_id` for idempotent retries. If recovery exhausts, calling `start()` again replays the same request without creating another sandbox.
- `wait()`: Block until RUNNING status, returns self for chaining
- `wait_until_complete(timeout=None, raise_on_termination=True)`: Wait until terminal state (COMPLETED, FAILED, TERMINATED), return `OperationRef[Sandbox]`. Polls through TERMINATING automatically. Call `.result()` to block or `await` in async contexts. Set `raise_on_termination=False` to handle externally-terminated sandboxes without raising `SandboxTerminatedError`.
- `exec(command, cwd=None, check=False, timeout_seconds=None, stdin=False, container=None)`: Execute command, return `Process`. Call `.result()` to block for `ProcessResult`. Iterate `process.stdout` before `.result()` for real-time streaming. Set `check=True` to raise `SandboxExecutionError` on non-zero returncode. Set `cwd` to an absolute path to run the command in a specific working directory (implemented via shell wrapping, requires /bin/sh in container). Set `stdin=True` to enable stdin streaming via `process.stdin`. Empty/`None` `container` targets the primary.
- `shell(command=None, *, width=None, height=None, container=None)`: Start an interactive TTY session, return `TerminalSession`. Always allocates a TTY and enables stdin. Output is raw bytes (merged stdout/stderr) with no buffering — safe for long-running interactive sessions. Defaults to `["/bin/bash"]`. Empty/`None` `container` targets the primary.
- `stream_logs(*, follow=False, tail_lines=None, since_time=None, timestamps=False, container=None, resume=None)`: Stream logs from the sandbox's main process (PID 1), return `LogStreamReader` (a `StreamReader[str]`). Only captures stdout/stderr from the command passed to `Sandbox.run()` — output from `exec()` commands is **not** included. Set `follow=True` for continuous streaming (like `tail -f`). Uses bounded queues for backpressure in follow mode. Empty/`None` `container` targets the primary. In follow mode, `reader.cursor` is a `LogCursor(session_id, offset)` just past the last line handed to the caller (updated on yield, not when the producer buffers); pass it as `resume=` to a later `stream_logs(follow=True, resume=cursor)`, possibly from another process, to continue with the next line. Resume only works within the server's resume window (an orphaned session is kept for 30 seconds by default) and while the bytes at the cursor are still in its replay buffer. `resume` requires `follow=True` and cannot be combined with `tail_lines`, `since_time` or `timestamps` (`ValueError`); the resumed stream keeps the original timestamp formatting. On a stream started from `resume`, session loss at any point (expired session, runner loss, rejected offset) raises `SandboxLogResumeError` (`.cursor`, `.stream_code`) instead of silently re-initing; a cursor that fell out of the replay buffer raises its subclass `SandboxLogReplayGapError`. Transient disconnects still auto-resume the same session, and so does a direct connection that lands on a shard other than the session's owner; if every reconnect attempt hits the wrong shard, `SandboxLogResumeError` is raised (a later resume may succeed). `cursor` is `None` until the first line is yielded on a stream started without `resume`, and always `None` for `follow=False`.
- `read_file(path, *, container=None)`: Return `OperationRef[bytes]`. Empty/`None` `container` targets the primary.
- `write_file(path, content, *, container=None)`: Return `OperationRef[None]`. Empty/`None` `container` targets the primary.
- `read_text(path, *, encoding="utf-8", container=None)`: `read_file` then strict decode, return `OperationRef[str]`. Bad bytes raise `UnicodeDecodeError` from `.result()`.
- `read_files(paths, *, container=None)` / `write_files(files, *, container=None)`: Batch versions of `read_file` / `write_file` (`files` maps path to `bytes` or `str`, encoded UTF-8). Each item goes through the single-file path with at most 2 in flight (`MAX_CONCURRENT_FILE_REQUESTS_PER_BATCH`), so the runner's per-sandbox file-request limit is not tripped. `read_files` returns `OperationRef[dict[str, bytes]]` in input order. Paths must be non-empty, absolute, and unique, else `ValueError` at call time before any RPC. On the first item failure, no new items start, in-flight items finish, and `.result()` raises that error; no partial result, no rollback of earlier writes. `timeout_seconds` applies per file.
- `upload_directory(local_path, remote_path, *, exclude=None, compress=True, on_progress=None, timeout_seconds=None, container=None)`: Upload a local tree into `remote_path` (contents land inside it, like `cp -r local/. remote/`), return `OperationRef[DirectoryUploadResult]` (`files`, `directories`, `symlinks`, `bytes`, `archive_bytes`, `sha256`, `resumed_bytes`, `skipped`). Implemented in `_directory_upload.py`: a deterministic tar (gzip unless `compress=False`) is cut into 32 MiB parts, each sent by its own exec (`head -c` into a temp file, size and SHA256 checked, renamed to `<6-digit index>-<sha256>.part`) under `remote_path/.cwsandbox-upload-<key>/`, where `<key>` hashes the walk metadata; a final exec checks the whole-archive SHA256, pipes the parts into `tar -x[z]of`, and removes the staging directory. Resume is automatic: a later call on the unchanged tree skips parts already staged (`resumed_bytes`). Each part is retried up to 3 times (1s, 2s) on transient SDK errors and on exit 41/42; not-found, terminated, failed, plain not-running, validation errors and exit 40 are not retried. `timeout_seconds` is an overall deadline, default none; step caps are 60s preflight, 300s per part attempt, 1800s final. Merge-overwrite only; symlinks stored as links, and an absolute or tree-escaping link is a `SandboxFileError` (stage `archive`) with no opt-in (exclude it). Keeps `mode & 0o777` and integer mtimes, not ownership; sockets/FIFOs/devices go to `skipped`. `exclude` globs: no `/` matches a single name, with `/` matches the relative path; `.git` is not excluded by default. Own failures raise `SandboxFileError` with `metadata["stage"]` in `archive`/`preflight`/`transfer`/`verify`/`extract` (only `extract` may leave `remote_path` partly updated; `preflight` sets `missing_tools`); SDK transport errors pass through and keep staged parts. Needs `/bin/sh`, `tar`, `sha256sum`, `head`, `wc`, `cat`, `mv`, `rm`, `mkdir`, `touch` (+ `gzip`). The remote scripts, exit codes (20/21 preflight, 40/41/42 part, 30/31/32 final), staging names, key manifest and exclude vectors are shared byte-for-byte with the JS SDK's `files.uploadDirectory`; change both together.
- `stop(snapshot_on_stop=False, graceful_shutdown_seconds=10.0, missing_ok=False, wait_for_ready=True, request_id=None)`: Stop sandbox via DeleteSandbox and return `OperationRef[None]`. The sandbox transitions through TERMINATING (grace period) before reaching a terminal state (COMPLETED or FAILED). The returned OperationRef resolves when the backend confirms a terminal state, not just when the delete RPC succeeds. Multiple callers share the same stop task. Raises `SandboxError` on failure. Set `snapshot_on_stop=True` to capture a file-system snapshot of the configured scratch volume before shutdown — the resulting ID is then available via the `file_system_snapshot_id` property. Because `stop()` coalesces concurrent callers onto one shared stop task, a `snapshot_on_stop=True` request that would join (or observe) a stop not capturing a snapshot — sandbox already stopping/stopped, or a plain `stop()` already in flight — raises `SnapshotOnStopConflictError` rather than completing with no archive; plain stops always coalesce. `wait_for_ready`/`request_id` apply only when `snapshot_on_stop=True` (the client uses a larger timeout when snapshotting, since the stop blocks on the archive). Set `missing_ok=True` to suppress `SandboxNotFoundError`.
- `snapshot(wait_for_ready=True, request_id=None, retry_budget_seconds=None)`: Capture a file-system snapshot (FSS) of the configured scratch volume without stopping, return `OperationRef[str]` (the new snapshot's ID). Prefer `create_snapshot()` in new code for the full record. `retry_budget_seconds` controls transient RPC retries (default 30, zero disables). Snapshot provisioning, throttling, and wait-timeout exceptions also inherit `SandboxSnapshotError`, preserving their unavailable/timeout parents. Requires a scratch / `file_system_snapshot` mount and the org to be enabled for FSS. Auto-starts the sandbox first if needed. With `wait_for_ready=True` (default) blocks until the snapshot is READY/FAILED. To fork a sandbox, `snapshot()` then `Sandbox.run(file_system_snapshot=FileSystemSnapshotOptions(..., file_system_snapshot_id=<id>))` (or equivalent `volumes=`).
- `create_snapshot(wait_for_ready=True, request_id=None, retry_budget_seconds=None)`: Same as `snapshot()` (same arguments, retries, request-ID dedup, timeouts and errors) but returns `OperationRef[FileSystemSnapshot]`, the full record. With `wait_for_ready=True` (default) returns the READY record from the final status poll; with `wait_for_ready=False` returns the record from the create response (likely CREATING) without an extra get call.
- `update_network(network, *, update_mask=None, etag=None)`: Change the bound NetworkConfig live and return `OperationRef[NetworkConfig]` once the runner applied it. Starts the sandbox and waits for RUNNING first, then refreshes `effective_*` / `dns_egress_names` (a failed refresh is logged, not raised). Default mask = fields set (not None) on `network`; `NetworkOptions(egress=[])` clears egress. Create-side: `network_config_id=` on `run()` / `run_from_template()` / `session.sandbox()` binds an existing unbound config; mutually exclusive with `network` (`ValueError`), skips `SandboxDefaults.network`, rejected by `run_from_file` (`TypeError`)
- `get_build_logs(service)`: Short-lived download link for the log of a Compose service build that failed during `run_from_file()` (GetSandboxBuildLogs), return `OperationRef[BuildLogs]`. Does not start the sandbox and works after stop or delete, for 24 hours after the build failed. Each call returns a fresh link. Empty `service` raises `ValueError` at call time; an unstarted sandbox raises `SandboxNotRunningError`. Errors: `CWSANDBOX_BUILD_LOGS_NOT_FOUND` (no failed build the caller can see for that sandbox and service, also while the build is still running) is `SandboxNotFoundError`; `CWSANDBOX_BUILD_LOGS_PENDING` is `SandboxUnavailableError` with `retry_delay` (not retried automatically); `CWSANDBOX_BUILD_LOGS_UNAVAILABLE` (`metadata` may carry `capture_error` / `archive_error`), `CWSANDBOX_BUILD_LOGS_EXPIRED`, and `CWSANDBOX_NOT_IMPLEMENTED` (deployment does not build Compose services) are plain `SandboxError` with `.reason`.
- `get_status()`: Fetch fresh status from API (sync). Returns cached status for terminal sandboxes (COMPLETED, FAILED, TERMINATED) since terminal states are immutable. TERMINATING is non-terminal and always fetches fresh status.

Properties:
- `status`: Cached status from last API call (use `get_status()` for fresh)
- `status_updated_at`: When status was last fetched
- `tags`: Immutable tuple of tags from the latest create/get/list response; requested tags before creation
- `display_name`: Name from the latest create/get/list response (None when unnamed); requested name before creation
- `created_at`: UTC server creation timestamp, or None when absent (distinct from container start time)
- `sandbox_id`, `runner_id`, `runner_group_id`, `returncode`, `started_at`
- `service_urls`: Tuple of `(port, name, url)` from typed services once assigned (CREATING or RUNNING; not serving). With `headless_services`, a non-endpoint URL is the sandbox's own cluster-internal address and can change while RUNNING; refresh with `get_status()` instead of caching it
- `endpoint_share_token`: Create-only `EndpointShareToken` for `auth=SHARE_TOKEN` HTTPS URLs. Present on the create handle after Create / FromTemplate. The client replays an accepted create up to three times when the first response omits it, within a 15s budget and with a 5s per-RPC cap; `start()` retries recovery on the same handle. Get, list, and `from_id` omit it. String/repr are redacted; use `as_headers()` to authenticate requests, but do not log the returned dictionary because it contains the raw token.
- `service_endpoints`: Tuple of `HttpsEndpointStatus` (port, name, kind, auth, url, applied `request_timeout_seconds`) for HTTPS product endpoints; timeout remains after URL suppression; unspecified/unknown proto auth is omitted (the matching URL can still appear on `service_urls`)
- `service_addresses`: Tuple of `TlsPassthroughEndpointStatus` (`port`, `name`, `kind`, `address` as `host:port`) for TLS passthrough endpoints. Create, Get, list, and `from_id` fill this. Use the host as TLS SNI. Empty after stop.
- `exposed_ports`: `(port, name)` pairs derived from status services when present
- `dns_egress_names`: Hostnames granted to the sandbox, echoed from status.effective_egress
- `effective_egress` / `effective_ingress`: Full echoed rule sets from status
- `effective_dns_egress`: `DNSEgressMode` (port-53 DNS) echoed from status, or None when unreported
- `network_config_id`: ID of the bound `NetworkConfig`, echoed from create/Get/list. Omitting `network_config_id=` on create mints a platform-managed config (`nc-` prefix, deleted when the sandbox ends). None for sandboxes created before NetworkConfig existed
- `effective_runtime_class`: Runtime class applied by the backend
- `headless_services`: `spec.headless_services` from the latest create/get/list response; the requested value (None when unset) before creation
- `control`: `SandboxControl` echoed from create/Get/list (None before the first response). `UNSPECIFIED` and `PLATFORM` both mean platform control; compare against `CONTAINER_ENGINE`.
- `attached_volume_ids`: Registered Volume IDs attached to the sandbox
- `containers`: Echoed create-time `Container` spec. `primary=True` is filled on the inferred primary so a clone of this list is a valid create, except on engine sandboxes, which echo one image-less `cws-engine` row.
- `container_statuses`: Per-container observed state. Sandbox `status` / `returncode` stay primary-owned.
- `status_reason`: Backend-reported `status.state_reason` from the last API response, or None. Set on FAILED sandboxes (e.g. `ErrImagePull: ...`) and while CREATING for actionable container errors. `SandboxFailedError` carries the same value as `.status_reason` and appends it to its message.
- `resource_requests`, `resource_limits` - Confirmed resources from start response (None for discovered sandboxes)
- `file_system_snapshot_id` - Snapshot ID produced by `stop(snapshot_on_stop=True)` once the stop resolves (None otherwise)

Advanced configuration kwargs (for `run()`, `run_from_template()`, `Session.sandbox()`, and `@session.function()`):
- `create_retry_budget_seconds` - Opt-in retries for trusted runner capacity/overload rejections. Defaults to 0; finite and nonnegative. Available in SandboxDefaults and create factories. Each placement attempt has its own budget; spillover happens after that budget is exhausted. Preserves the request body/key and does not retry quota/auth/ambiguous transport errors.
- `placement_mode` - `PlacementMode` (`serverless` / `cks`) or string; first-attempt mode when using spillover
- `placement_spillover` - `PlacementSpillover` (`strict` default | `cks_then_serverless` | `serverless_then_cks`). On CreateSandbox failure when the primary mode cannot place the request (`CWSANDBOX_RUNNER_CAPACITY_EXHAUSTED`, `CWSANDBOX_PLACEMENT_REJECTED`, `CWSANDBOX_PLACEMENT_CONSTRAINT_UNSATISFIED`, `CWSANDBOX_NO_SUITABLE_RUNNER`, `CWSANDBOX_RUNNER_OVERLOADED`, `CWSANDBOX_RUNNER_UNAVAILABLE`, `CWSANDBOX_RESOURCE_CEILING_EXCEEDED`), retries once with the alternate mode and a new `request_id`. CKS→serverless clears `runner_ids`. `serverless_then_cks` rejects `runner_ids` at construction. Spillable reasons must carry the `cwsandbox.com` error domain. A resource-ceiling rejection must use `INVALID_ARGUMENT`; resource ceilings can differ between placement modes. Does not spill on serverless product gates, auth, or other `INVALID_ARGUMENT` reasons. Template creates (`template_id` / `run_from_template`) and `run_from_file` require `strict`.
- `runner_ids` - CKS runner pin (rejected with serverless and with `serverless_then_cks`)
- `services` - Typed ports via `Service` / `ServiceVisibility` / `ServiceProtocol` / `Endpoint`
- `network` - `NetworkOptions` deny flags (`deny_egress` / `deny_ingress`) plus create-time `egress` / `ingress` grants (`EgressRule` / `IngressRule`), or dict
- `volumes` - Scratch (`ScratchVolumeOptions`) or registered (`RegisteredVolumeOptions`) volumes. `mount_path` is optional on scratch (omit to declare without mounting). A set `mount_path` is a convenience mount on the primary.
- `runtime_class` - Optional runtime-class pin (e.g. `"gvisor"`), clamped by policy
- `headless_services` - `bool | None`. True gives services no dedicated virtual address: `service_urls` then report the sandbox's own address, reachable only from inside its cluster and able to change while RUNNING (re-read, do not cache). Who may connect is unchanged. The backend rejects it with a PUBLIC service that has no endpoint (`INVALID_ARGUMENT`) and fails the create with `CWSANDBOX_NO_SUITABLE_RUNNER` when no eligible runner supports it. `None` sends nothing. Inherited from `SandboxDefaults` except on template creates; on `run_from_template()` it is a replace-on-presence override, so `False` clears a template's `True`. Not accepted by `run_from_file()` (`TypeError`)
- `security_context` - In-guest privilege for the primary container (`SecurityContext` or dict). Mutually exclusive with `containers=`.
- `working_dir` - Working directory for the primary container command. Mutually exclusive with `containers=` (set it on `Container` instead).
- `object_storage_access` - Temporary object-storage credentials (`ObjectStorageAccess` or dict)
- `file_system_snapshot` - Convenience single-mount FSS via `FileSystemSnapshotOptions` or dict (optional `mount_path`, optional `size`, optional `file_system_snapshot_id`, optional `name` default `"workspace"`). Omit `mount_path` to declare without mounting.
- `containers` - List of `Container`. Mutually exclusive with `container_image`, `command`/`args`, `resources`, `mounted_files`, `secrets`, `image_pull_credentials`, `environment_variables`, `security_context`, and `working_dir`. Not used by `@session.function()`. One container: names/`primary` may be omitted. More than one: every row needs a name and resources, and exactly one `primary=True`. GPU is allowed only on the primary.
- `resources` - Resource configuration via `ResourceOptions`, nested dict, or legacy flat dict (CPU, memory, GPU)
- `mounted_files` - Files to mount into the sandbox at startup (read-only at runtime; use `write_file()` for writable files)
- `image_pull_credentials` - Private registry pull credentials. On `run_from_template()`, requires `container_image` (whole-container replace) unless `containers=` replaces the list; omit to keep a credential stored on the template
- `secrets` - Create-time secret inject from secret stores as env vars, via `Secret` or dict
- `environment_variables` - Environment variables to inject (merges with defaults)
- `annotations` - Kubernetes pod annotations (merges with defaults, explicit keys win)
- `display_name` - Optional name, unique among active sandboxes in the org and reusable once the sandbox is terminal. Also on `run_from_file()`; not on `@session.function()` or `SandboxDefaults` (`SandboxDefaults.from_dict()` / `Session({...})` raise `TypeError`), since a shared name would collide. Checked locally before any RPC with the backend rules: case-sensitive, at most 128 UTF-8 bytes, no leading/trailing whitespace, `/`, `\`, `:`, control characters, or UUID value (`ValueError`; non-`str` is `TypeError`; `""` means unset). A name held by another active sandbox raises `SandboxNameInUseError` (`CWSANDBOX_SANDBOX_DISPLAY_NAME_IN_USE`). Sent on `CreateSandboxRequest.sandbox` and top-level on the from-template / from-file requests. `ListSandboxes` cannot filter by name; use `from_id(name)`
- Removed (loud `TypeError`): `profile_ids`, `profile_names`, `s3_mount`, `ports`, `max_timeout_seconds` — use `request_timeout_seconds` for client deadlines

Class methods:
- `Sandbox.session(defaults)`: Create a `Session` for managing multiple sandboxes (sync)
- `Sandbox.list(tags=None, status=None, runner_ids=None, volume_ids=None, show_terminated=False, ...)`: Query existing sandboxes across every page, return `OperationRef[list[Sandbox]]`. Use `.result()` to block or `await` in async contexts. By default, terminal sandboxes (completed, failed, terminated) are excluded. Set `show_terminated=True` to include them. `volume_ids` filters to sandboxes attached to those registered Volumes. `profile_ids` / `profile_names` raise `TypeError`.
- `Sandbox.list_page(page_size=None, page_token=None, tags=None, status=None, runner_ids=None, volume_ids=None, show_terminated=False, ...)`: One ListSandboxes call, return `OperationRef[SandboxPage]` (frozen: `sandboxes: list[Sandbox]`, `next_page_token: str | None`). Pass `next_page_token` back as `page_token` until it is `None`. `page_size=None` uses the server default; otherwise it must be a positive `int`. Filters match `list()` and are all server-side, so pages are not shortened by client filtering. `session.list()` and `list_snapshots()` still fetch every page.
- `Volume.create` / `Volume.get` / `Volume.list` / `volume.update` / `volume.delete` / `volume.validate` / `volume.wait_until_ready`: Volume CRUD (`_volume.py`). `create(volume_id, *, source=...)` takes one `VolumeSource`: `ManagedVolumeSource()` (platform-provisioned storage; `delete()` removes the storage and its data) or `PvcVolumeSource(...)` (register an existing claim; `delete()` only deregisters it). `source` is required, as `pvc` was in 1.x; omitting it raises `ValueError`. `volume.source` holds whichever came back; `volume.pvc` and `volume.managed` narrow it (the source of that kind, else `None`), so callers never need `isinstance`. The 1.x `pvc=` kwarg on `create` and `Volume(...)`, and assigning `volume.pvc`, still work as deprecated aliases that emit `DeprecationWarning`; `tests/unit/cwsandbox/test_volume.py` pins that compatibility, keep those tests when touching this. Classmethods and instance methods accept `auth=` like `Sandbox.list` / `from_id`; returned handles keep that selection. Create returns immediately in `VALIDATING`; poll with `wait_until_ready()` (the wait budget bounds each Get and its retries). Mount with `RegisteredVolumeOptions` on `Sandbox.run(volumes=...)`.
- `NetworkConfig.create` / `NetworkConfig.get` / `NetworkConfig.list(platform_managed=None)` / `config.update(network, update_mask=None, etag=None)` / `config.delete(allow_missing=False)`: NetworkConfig CRUD (`_network_config.py`). A NetworkConfig holds a `NetworkOptions` document and binds to at most one live sandbox (`Sandbox.run(network_config_id=...)`). Update applies live when bound (waits for a CREATING sandbox to reach RUNNING); unbound it only stores. The SDK always sends an explicit `update_mask`: by default the fields set (not None) on `network`, so `NetworkOptions(egress=[])` clears egress and leaves ingress alone; `"*"` replaces all five fields; `[]` is a no-op. `config.network` is a complete document, so `dataclasses.replace(config.network, ...)` then `update(..., etag=config.etag)` is a guarded read-modify-write. Sandboxes created without an id get a platform-managed config (`nc-` prefix) that is deleted when the sandbox ends; caller-created configs persist. Deadlines are not retried (a bound update may wait server-side up to the request timeout). A guarded update whose transient retry hits `ETAG_MISMATCH` reads the config and returns it if the masked fields already hold the requested values (an earlier attempt landed); otherwise the mismatch is raised.
- `Sandbox.from_id(sandbox_id)`: Attach to existing sandbox by ID or display name, return `OperationRef[Sandbox]`. IDs work for both active and stopped sandboxes; names resolve active sandboxes only (a terminal sandbox's name raises `SandboxNotFoundError`). The handle uses the resolved `sandbox_id` for every later call, so name reuse cannot redirect it.
- `Sandbox.delete(sandbox_id, missing_ok=False)`: Delete sandbox by ID, return `OperationRef[None]`. Raises `SandboxError` on failure. Set `missing_ok=True` to suppress `SandboxNotFoundError` for already-deleted sandboxes. Retries up to 3 attempts within the timeout on gRPC `UNAVAILABLE` carrying a `RetryInfo` delay of at most 10 s (a not-found on a retry counts as deleted). Plain `stop()` and gateway `read_file()` follow the same policy; exec, streams, creates, and writes do not.
- `Sandbox.purge(tags=None, *, purge_all=False, dry_run=False, base_url=None, auth=None, timeout_seconds=None)`: Stop every matching active sandbox in one PurgeSandboxes call, return `OperationRef[PurgeResult]` (frozen: `purge_count`, `failed_sandbox_ids`, `retryable_failed_sandbox_ids`; the ID fields are tuples). Exactly one selector: non-empty `tags` (AND match) or `purge_all=True`. Neither or both raises `ValueError`; a bare-string `tags` or a non-bool `purge_all` / `dry_run` raises `TypeError`; both before any RPC. Scope matches `Sandbox.list()`: active sandboxes in the caller's org, only the caller's own unless the caller has the `sandbox_admin` permission (then every user's in the org). Sandboxes already stopping are skipped and not counted. `dry_run=True` stops nothing and returns the would-stop count with no failures. `purge_all=True` stops everything in scope, other people's sandboxes included for an admin; prefer unique tags and a dry run first. The SDK never retries a purge, even on hinted `UNAVAILABLE`; call again with the same selector to retry `retryable_failed_sandbox_ids` or to finish after an error (no partial result is returned then). `request_id` is never sent (the server rejects it).
- `Sandbox.get_snapshot(file_system_snapshot_id)`: Fetch a `FileSystemSnapshot` record by ID, return `OperationRef[FileSystemSnapshot]`. Snapshots are org-scoped. Raises `SnapshotNotFoundError` if absent.
- `Sandbox.list_snapshots(source_sandbox_id=None, status=None, ...)`: List FSS records for the org, return `OperationRef[list[FileSystemSnapshot]]` (auto-paginated). `source_sandbox_id` is sent to the server (same value on every page); `status` is applied client-side.
- `Sandbox.delete_snapshot(file_system_snapshot_id, missing_ok=False)`: Delete an FSS by ID, return `OperationRef[None]`. Does not affect sandboxes already restored from it. Set `missing_ok=True` to suppress `SnapshotNotFoundError`.
- `Sandbox.get_snapshot_bucket_config()` / `Sandbox.set_snapshot_bucket_config(*, bucket_name, region="")`: Get/set the org's FSS object-storage bucket (admin), return `OperationRef[FileSystemSnapshotBucketConfig]`. Pass `bucket_name=""` to revert to the CoreWeave-managed bucket.

**`Session`** (`_session.py`): Manages multiple sandboxes with shared defaults. Supports both sync and async context managers for the hybrid API.

Key methods:
- `session.sandbox(command, args, **kwargs)` - create an unstarted sandbox with session defaults. Auto-starts on first operation (exec, read_file, write_file, wait). Accepts advanced configuration kwargs.
- `session.function()` - decorator for remote function execution
- `session.adopt(sandbox)` - register an existing Sandbox (from `Sandbox.list()` or `Sandbox.from_id()`) for cleanup when session closes
- `session.close()` - return `OperationRef[None]` for cleanup
- `session.list(tags=None, status=None, runner_ids=None, volume_ids=None, show_terminated=False, adopt=False)` - find sandboxes matching session tags, return `OperationRef[list[Sandbox]]`. Use `.result()` to block or `await` in async contexts. Set `show_terminated=True` to include terminal sandboxes.
- `session.from_id(sandbox_id, adopt=True)` - attach to existing sandbox by ID or active display name, return `OperationRef[Sandbox]`

Properties:
- `sandbox_count`: Number of sandboxes currently tracked by this session

Usage pattern:
```python
with Session(defaults) as session:
    sb = session.sandbox()  # Default command keeps sandbox alive
    result = sb.exec(["echo", "hello"]).result()
# Automatically cleans up all sandboxes on exit
```

**`SandboxDefaults`** (`_defaults.py`): Immutable configuration dataclass. Tags propagate to backend for filtering.

Fields (all optional with sensible defaults):
- `container_image`, `command`, `args` - Container configuration
- `base_url` - API endpoint (default: `https://api.cwsandbox.com`)
- `auth` - Optional `AuthStrategy`, `AuthHeaders`, or `AuthProvider`; omitted defaults to CoreWeave API-key auth
- `request_timeout_seconds` - Client-side HTTP timeout (default: 300.0)
- `max_lifetime_seconds` - Server-side sandbox lifetime limit (default: None, backend controls)
- `temp_dir` - Sandbox temp directory (default: `/tmp`)
- `tags` - Tuple of tags for filtering
- `runner_ids` - Optional CKS runner pin (tuple). Empty list clears a default; `None` inherits
- `placement_mode` - `PlacementMode` or string (`serverless` / `cks`)
- `placement_spillover` - `PlacementSpillover` (default `strict`); see advanced kwargs above
- `resources` - Resource configuration (`ResourceOptions | dict[str, Any] | None`)
- `network` - Deny-flag `NetworkOptions` plus optional `egress` / `ingress` grants
- `services` - Tuple of typed `Service` ports
- `volumes` - Tuple of `ScratchVolumeOptions` / `RegisteredVolumeOptions` (`mount_path` optional on scratch)
- `runtime_class`, `headless_services`, `security_context`, `working_dir`, `object_storage_access` - Create-spec fields shared across sandboxes
- `file_system_snapshot` - Convenience single-mount FSS via `FileSystemSnapshotOptions` (shareable mount_path/size; explicit `run()` value replaces it wholesale; `mount_path` optional)
- `containers` - Optional `tuple[Container, ...]`. Mutually exclusive with single-container fields on `Sandbox.run()` / `session.sandbox()`. `@session.function()` ignores this field and always creates a single-container sandbox.
- `secrets` - Create-time secret inject (tuple of `Secret`)
- `environment_variables` - Environment variables to inject
- `annotations` - Kubernetes pod annotations (`dict[str, str]`, default: empty)

Utility methods:
- `merge_tags(additional)` - Combine default tags with additional tags list
- `merge_annotations(additional)` - Combine default annotations with additional dict (explicit keys win)
- `merge_environment_variables(additional)` - Combine default env vars with additional dict (explicit keys win)
- `with_overrides(**kwargs)` - Create new defaults with some values overridden

Key constants (from `_defaults.py`):
- `DEFAULT_CONTAINER_IMAGE = "python:3.11"`
- `DEFAULT_COMMAND = "/bin/sh"`, `DEFAULT_ARGS = ("-c", 'trap "exit 0" TERM INT; sleep infinity & wait')` - shell-trapped keep-alive so PID 1 responds to SIGTERM on stop
- `DEFAULT_BASE_URL = "https://api.cwsandbox.com"`
- `DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0` - Client-side HTTP timeout
- `DEFAULT_MAX_LIFETIME_SECONDS = None` - Server controls sandbox lifetime
- `DEFAULT_GRACEFUL_SHUTDOWN_SECONDS = 10.0`
- `DEFAULT_TEMP_DIR = "/tmp"`
- Polling: `DEFAULT_POLL_INTERVAL_SECONDS = 0.2`, `DEFAULT_POLL_BACKOFF_FACTOR = 1.5`, `DEFAULT_MAX_POLL_INTERVAL_SECONDS = 2.0`
  Newly created sandboxes cap successful startup status-poll sleeps at 0.5s
  during the first 15s from the original create attempt. The normal backoff
  continues advancing underneath that cap. Retries do not renew the window;
  adopted sandboxes, transient-error retry delays, and snapshot/terminal polling
  retain their existing schedules.
- `DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS = 5.0` - Buffer added to stop and read-budget requests

**`OperationRef[T]`** (`_types.py`): Generic wrapper for async operations with lazy result retrieval. Bridges `concurrent.futures.Future` to asyncio for the sync/async hybrid API.

Key methods:
- `result(timeout=None)` - Block until complete and return result
- `__await__` - Awaitable in async contexts

Usage pattern:
```python
ref = sandbox.read_file("/path")  # Returns immediately
data = ref.result()               # Block when result needed
# Or in async context:
data = await ref
```

**`SandboxStatus`** (`_sandbox.py`): StrEnum for sandbox lifecycle states. Lifecycle: `CREATING` | `PREPARING` -> `RUNNING` -> `TERMINATING` -> `COMPLETED` | `FAILED`. Values: `PENDING`, `CREATING`, `PREPARING` (accepted image fill; Gateway does not insert these rows yet; `wait()` polls through it), `RUNNING`, `PAUSED`, `TERMINATING`, `COMPLETED`, `FAILED`, `TERMINATED` (deprecated), `UNSPECIFIED`. `TERMINATING` is non-terminal: the sandbox is draining through its grace period. `TERMINATED` is deprecated in favor of the `TERMINATING` -> `COMPLETED`/`FAILED` flow but still emitted by older backends. Terminal statuses (used for caching and polling): `COMPLETED`, `FAILED`, `TERMINATED`. Methods `from_proto()` and `to_proto()` for protobuf conversion.

**Exec Types** (`_types.py`): Types for command execution, returned by `Sandbox.exec()`:

- `Process`: Handle for running process with `stdout`/`stderr` StreamReaders and optional `stdin` StreamWriter. Properties: `returncode` (exit code or None), `command` (list executed), `stdin` (StreamWriter when `stdin=True`, or None). Methods: `poll()`, `wait(timeout)`, `result(timeout)`, `cancel()`. Awaitable in async contexts.
- `StreamReader`: Dual sync/async iterable wrapping asyncio.Queue. Supports both `for line in reader` and `async for line in reader`. Parameterized: `StreamReader[str]` for text (exec output, logs), `StreamReader[bytes]` for raw bytes (TTY output). Call `close()` to stop the underlying producer and end iteration.
- `LogStreamReader`: `StreamReader[str]` subclass returned by `stream_logs()`. Adds read-only `cursor: LogCursor | None`. `LogCursor` is a frozen dataclass `(session_id: str, offset: int)`.
- `StreamWriter`: Writable stream for stdin. Methods: `write(data: bytes)`, `writeline(text: str)`, `close()`. All return `OperationRef[None]`. Property: `closed` (bool). Uses bounded queue (16 items, ~1MB with 64KB chunks) for backpressure.
- `ProcessResult`: Dataclass with `stdout`, `stderr`, `returncode`, `command`, plus raw byte variants (`stdout_bytes`, `stderr_bytes`).

**Terminal Types** (`_types.py`): Types for interactive TTY sessions, returned by `Sandbox.shell()`:

- `TerminalSession`: Handle for an interactive TTY session. Extends `OperationRef[TerminalResult]`. Properties: `output` (StreamReader[bytes] — merged stdout/stderr as raw bytes), `stdin` (StreamWriter — always present), `command` (list executed). Methods: `resize(width, height)` (fire-and-forget), `wait(timeout)` (blocks until session ends, returns exit code), `result(timeout)` (returns TerminalResult). Awaitable in async contexts.
- `TerminalResult`: Frozen dataclass with `returncode` and `command`. Unlike `ProcessResult`, does not contain captured stdout/stderr because TTY sessions do not buffer output.

**`PlacementMode`** (`_types.py`): `UNSPECIFIED` | `SERVERLESS` | `CKS`. Use with `runner_ids` only for CKS.

**`PlacementSpillover`** (`_types.py`): `STRICT` (default) | `CKS_THEN_SERVERLESS` | `SERVERLESS_THEN_CKS`. Client-side one-shot CreateSandbox retry onto the alternate mode on spillable capacity/placement/resource-ceiling failures. Templates and `run_from_file` require `STRICT`.

**`SandboxFileType`** (`_types.py`): `UNSPECIFIED` | `COMPOSE`. Used by `Sandbox.run_from_file()`. Compose is pull-only; leftover `build:` is `CWSANDBOX_NOT_IMPLEMENTED`.

**`BuildLogs`** (`_types.py`): Frozen dataclass from `Sandbox.get_build_logs()`: `url` (presigned GET URL for the plain-text log, a bearer credential valid for at most five minutes) and `expire_time` (UTC datetime, or None). `repr()` / `str()` redact `url`; never log it or put it in error messages. `read(*, timeout_seconds=None)` downloads the text with `urllib` and returns `OperationRef[str]` (default socket timeout 300s): no SDK credentials, redirects refused, only http(s) URLs, invalid UTF-8 replaced. Download failures raise `SandboxError` naming only the HTTP status or exception class, with nothing chained.

**`SandboxControl`** (`_types.py`): `UNSPECIFIED` | `PLATFORM` | `CONTAINER_ENGINE`. Passed as `Sandbox.run_from_file(control=...)` and echoed on `Sandbox.control`. `CONTAINER_ENGINE` runs the Compose file under Docker Compose in `cws-engine`.

**`Service` / `ServiceVisibility` / `ServiceProtocol` / `Endpoint` / `EndpointShareToken` / `HttpsEndpointStatus` / `TlsPassthroughEndpointStatus`** (`_types.py`): Typed service ports replace beta string ingress/egress modes. Pass as `services=` on `run()` / defaults. HTTPS is create-time only: `endpoint=Endpoint(kind=HTTPS, auth=OPEN|SHARE_TOKEN)` on PUBLIC. `SHARE_TOKEN` returns a create-only `EndpointShareToken` at `Sandbox.endpoint_share_token` (Create / FromTemplate); Get, list, and `from_id` omit it. String/repr are redacted. Use `as_headers()` for the preferred header authentication, but do not log the returned dictionary because it contains the raw token; `get_secret_value()` is an explicit escape hatch for the backend's query-parameter fallback and must not be logged either. If the first create response omits the token while HTTPS URL confirmation converges, the client replays the same request up to three times; `start()` retries recovery on the same handle without creating another sandbox. Optional `Endpoint.request_timeout_seconds` is the server-side HTTPS request clock (504 while the sandbox stays alive). The SDK only checks that the value is an `int`. It is not `Sandbox.run(request_timeout_seconds=...)` (client RPC deadline). Omit/`0` is the platform default (15s on serverless). The server accepts `0` or `[15, 900]`. On create-from-template, `0` is replace-on-presence and does not clear a template timeout back to the platform default. Applied timeout is echoed on `Sandbox.service_endpoints`. TLS passthrough is create-time only: `endpoint=Endpoint(kind=TLS_PASSTHROUGH)` on PUBLIC, auth and timeout omitted (`None`, not `0`). Create, Get, list, and `from_id` fill `Sandbox.service_addresses` as `TlsPassthroughEndpointStatus`; use `address` host as TLS SNI. Mixed HTTPS+TLS on one sandbox is supported. Listen-only PUBLIC or PRIVATE plus a product endpoint is `CWSANDBOX_NOT_IMPLEMENTED`.

```python
from cwsandbox import PlacementMode, Service, ServiceVisibility, Sandbox

sandbox = Sandbox.run(
    services=[Service(port=8080, visibility=ServiceVisibility.PUBLIC)],
)

# CKS pin
sandbox = Sandbox.run(
    placement_mode=PlacementMode.CKS,
    runner_ids=["runner-123"],
)
```

**`NetworkOptions`** / **`EgressRule`** / **`IngressRule`** (`_types.py`): Deny flags (`deny_egress`, `deny_ingress`), grants via `egress` and `ingress`, and `dns_egress` (`DNSEgressMode` ALLOW/DENY for port-53 DNS; None inherits policy). `deny_egress=True` does not block DNS: the sandbox can still resolve names through the platform resolver, which leaves a DNS exfiltration path. To lock a sandbox down, also set `dns_egress=DNSEgressMode.DENY` (see the second example below); `Sandbox.effective_dns_egress` confirms the applied mode. `EgressRule` requires exactly one destination (`dns_name`, `cidr`, `tenant`, `any`, or `selector`). DNS names are HTTPS (TCP 443) grants: exact names (`pypi.org`) or a single leftmost wildcard (`*.pypi.org`). `"*"` is a policy ceiling, not a sandbox grant. `IngressRule` requires exactly one source (`cidr`, `tenant`, or `any`) and applies to CUSTOM-visibility ports. Port exposure is via `services=`, not this type.

```python
from cwsandbox import DNSEgressMode, EgressRule, NetworkOptions, Sandbox

sandbox = Sandbox.run(
    network=NetworkOptions(
        egress=[
            EgressRule(dns_name="pypi.org"),
            EgressRule(dns_name="*.pypi.org"),
        ],
    ),
)

# Fully locked: no egress, no ingress, no DNS
sandbox = Sandbox.run(
    network=NetworkOptions(
        deny_egress=True,
        deny_ingress=True,
        dns_egress=DNSEgressMode.DENY,
    ),
)
```

**`Secret`** (`_types.py`): Frozen dataclass for injecting secrets from secret stores into sandbox environment variables. The `secrets` parameter accepts `Secret` instances or plain dicts (which are automatically converted via `Secret(**d)`).

Fields:
- `store: str` - Name of the secret store (e.g. `"wandb"`).
- `name: str` - Name of the secret in the store.
- `field: str` - Specific field within a structured secret (optional, defaults to `""`).
- `env_var: str | None` - Environment variable name the secret is injected as (defaults to `name`).

Duplicate `env_var` targets across secrets raise `ValueError` at merge time.

Usage:
```python
from cwsandbox import Secret

# Minimal: env_var defaults to name
sandbox = Sandbox.run(
    secrets=[Secret(store="wandb", name="HF_TOKEN")],
)

# Extracting a field from a structured secret
sandbox = Sandbox.run(
    secrets=[
        Secret(store="wandb", name="db-credentials", field="password", env_var="DB_PASS"),
    ],
)

# Using dicts (convenient for config files)
sandbox = Sandbox.run(
    secrets=[{"store": "wandb", "name": "HF_TOKEN"}],
)
```

**`Container`** / **`VolumeMount`** / **`ContainerStatus`**: Multi-container create and echo. Pass `containers=[Container(...), ...]` to `Sandbox.run()` / `session.sandbox()`. Volumes stay sandbox-level; sharing is two containers listing the same volume name in `volume_mounts`. The kwargs path (`Sandbox.run("echo", "hello")`) still sends one container named `"main"` with `primary` unset.

```python
from cwsandbox import Container, ResourceOptions, Sandbox, ScratchVolumeOptions, VolumeMount

with Sandbox.run(
    containers=[
        Container(
            image="python:3.11",
            name="main",
            primary=True,
            resources=ResourceOptions(requests={"cpu": "1"}, limits={"cpu": "1"}),
            volume_mounts=[VolumeMount(volume="workspace", mount_path="/workspace")],
        ),
        Container(
            image="redis:7",
            name="cache",
            resources=ResourceOptions(requests={"cpu": "1"}, limits={"cpu": "1"}),
        ),
    ],
    volumes=[ScratchVolumeOptions(name="workspace")],
) as sb:
    sb.exec(["echo", "hello"], container="cache").result()
```

**`ResourceOptions`** (`_types.py`): Frozen dataclass for typed resource configuration. Supports separate requests and limits for Burstable QoS pods. GPU is a separate top-level field because GPU overcommit is not supported by the backend. The `resources` parameter accepts a `ResourceOptions` instance, a nested dict, or a legacy flat dict (which is automatically coerced).

Fields:
- `requests: dict[str, str] | None` - CPU/memory resource requests (e.g. `{"cpu": "1", "memory": "256Mi"}`)
- `limits: dict[str, str] | None` - CPU/memory resource limits (e.g. `{"cpu": "8", "memory": "2Gi"}`)
- `gpu: dict[str, Any] | None` - GPU configuration (e.g. `{"count": 1, "type": "A100"}`)

Usage:
```python
from cwsandbox import ResourceOptions

# Using ResourceOptions (recommended for overcommit)
sandbox = Sandbox.run(
    resources=ResourceOptions(
        requests={"cpu": "1", "memory": "256Mi"},
        limits={"cpu": "8", "memory": "2Gi"},
    ),
)

# Using nested dict
sandbox = Sandbox.run(
    resources={"requests": {"cpu": "1"}, "limits": {"cpu": "8"}},
)

# Legacy flat dict (Guaranteed QoS - requests == limits)
sandbox = Sandbox.run(
    resources={"cpu": "8", "memory": "2Gi"},
)
```

**File System Snapshots (FSS)** (`_types.py`): A configured scratch volume can be snapshotted (on request or on stop) and restored into new sandboxes. FSS is gated per-organization on the backend; orgs that are not enabled get `SnapshotNotSupportedError`.

- **`ScratchVolumeOptions`**: Named scratch volume. Fields: `name`, optional `mount_path` (absolute convenience mount on the primary; omit to declare without mounting), optional `size`, `restore_from_snapshot_id`, `medium` (`disk`/`memory`), `sub_path`, `read_only`. Prefer `volumes=` for multi-volume setups. Attach per-container with `Container.volume_mounts`.
- **`RegisteredVolumeOptions`**: Mount a registered Volume. Fields: `name`, `volume_id`, `mount_path`, optional `sub_path`, `read_only`.
- **`SecurityContext`**: In-guest privilege (run-as, privileged, capabilities, seccomp). Host-reaching knobs are policy-only.
- **`ObjectStorageAccess`**: Temporary object-storage credentials (`buckets`, optional `permission`, `object_prefix`).
- **`FileSystemSnapshotOptions`**: Convenience single-mount wrapper (optional `mount_path`, optional `size`, optional `file_system_snapshot_id`, optional `name` default `"workspace"`). Maps to a scratch volume via `to_scratch_volume()`.
- **`FileSystemSnapshot`**: Frozen record from `create_snapshot()` / `get_snapshot()` / `list_snapshots()` (`snapshot()` returns only the ID). Fields include `file_system_snapshot_id`, `status`, `status_reason`, `size_bytes`, `source_sandbox_id`, `trigger`, `request_id`, `object_bucket`, `source_volume_name`, timestamps.
- **`FileSystemSnapshotStatus`**: StrEnum — `UNSPECIFIED`, `CREATING`, `READY`, `FAILED`, `DELETING`.
- **`FileSystemSnapshotTrigger`**: StrEnum — `UNSPECIFIED`, `ON_DELETE` (from `stop(snapshot_on_stop=True)`), `MANUAL` (from `snapshot()`).
- **`DirectoryUploadResult`**: Frozen summary from `upload_directory()`: `files`, `directories`, `symlinks`, `bytes` (source file bytes), `archive_bytes`, `sha256` (of the archive), `resumed_bytes` (staged by an earlier call, not re-sent), `skipped` (relative paths of sockets/FIFOs/devices).
- **`FileSystemSnapshotBucketConfig`** / **`FileSystemSnapshotBucketMode`**: Org bucket config (`mode`, `bucket_name`, `region`, `effective_bucket_name`); mode is `UNSPECIFIED`/`CW_MANAGED`/`BRING_YOUR_OWN`.

Usage:
```python
from cwsandbox import Sandbox, FileSystemSnapshotOptions, ScratchVolumeOptions

# Convenience single mount
with Sandbox.run(
    file_system_snapshot=FileSystemSnapshotOptions(mount_path="/workspace", size="10Gi"),
) as sb:
    sb.exec(["sh", "-c", "echo seed > /workspace/data.txt"]).result()
    snapshot_id = sb.snapshot().result()

# Explicit named scratch volume
with Sandbox.run(
    volumes=[ScratchVolumeOptions(name="workspace", mount_path="/workspace", size="10Gi")],
) as sb:
    ...

# Fork = restore into a fresh sandbox
with Sandbox.run(
    file_system_snapshot=FileSystemSnapshotOptions(
        mount_path="/workspace", file_system_snapshot_id=snapshot_id
    ),
) as restored:
    ...
```

### Authentication Flow

`_auth.py` resolves auth per Sandbox, Session, or class-level operation:
1. Omitted auth selection defaults to CoreWeave: `CWSANDBOX_API_KEY` is sent as a Bearer token, or requests are unauthenticated when it is absent.
2. `AuthStrategy.WANDB` explicitly delegates credential discovery to the optional W&B SDK (session, `WANDB_API_KEY`, or host-scoped `.netrc`) and sends `x-wandb-api-key`. `WandbAuth(entity=..., project=...)` is the parameterized form; entity precedence is explicit arg, active `wandb.run`, then W&B settings, else the server uses the viewer default entity.
3. `AuthHeaders` and `AuthProvider` support explicit custom per-instance auth.

The legacy process-global `set_auth_mode()` hook remains for compatibility. The CLI's global `--auth` option (`CWSANDBOX_AUTH`) uses it to select a strategy for the whole CLI process; W&B entity/project come from `WANDB_ENTITY` / `WANDB_PROJECT`. New integrations should pass `auth=` and must not send a W&B API key as a CoreWeave Bearer token.

### Function Execution (`_function.py`)

**`RemoteFunction[P, R]`**: Wrapper class returned by `@session.function()` decorator. Provides sync/async hybrid API for remote function execution.

Usage pattern:
```python
with Session(defaults) as session:
    @session.function()
    def compute(x: int, y: int) -> int:
        return x + y

    # Call .remote() to execute in sandbox
    ref = compute.remote(2, 3)  # Returns OperationRef immediately
    result = ref.result()       # Block for result: 5

    # Parallel execution across inputs
    refs = compute.map([(1, 2), (3, 4), (5, 6)])
    results = [r.result() for r in refs]  # [3, 7, 11]

    # Local testing without sandbox
    result = compute.local(2, 3)  # Runs in current process
```

Key methods:
- `__call__(*args, **kwargs)` - Execute in sandbox via `.remote()`, enabling natural `func(args)` syntax
- `remote(*args, **kwargs)` - Execute in sandbox, return `OperationRef[R]` immediately
- `map(items)` - Execute for each item tuple in parallel, return list of `OperationRef[R]`
- `local(*args, **kwargs)` - Execute locally without sandbox (for testing)

Configuration options (passed to decorator):
- `container_image` - Override image for this function
- Plus advanced configuration kwargs (see Sandbox section above)

Internals:
1. Extracts function source via AST, removes the `@session.function` decorator
2. Captures closure variables from `__closure__` and `co_freevars`
3. Walks bytecode (`LOAD_GLOBAL`, `STORE_GLOBAL`, `DELETE_GLOBAL`) to find referenced globals
4. Serializes payload as JSON, creates ephemeral sandbox, executes, reads JSON result

Arguments, closures, referenced globals, and return values must be
JSON-serializable (str, int, float, dict, list, bool, None). Non-JSON
values surface as a `SandboxExecutionError` from inside the sandbox.

`@session.function()` stays a single-container workflow. Session `containers` defaults are ignored when the decorator creates a sandbox.

### Event Loop Management (`_loop_manager.py`)

**`_LoopManager`**: Singleton managing a background daemon thread with asyncio event loop. Enables sync code to execute async operations without user-managed event loops.

Key methods:
- `_LoopManager.get()` - Get singleton instance (thread-safe, double-checked locking)
- `run_sync(coro)` - Execute coroutine and block until complete
- `run_async(coro)` - Execute coroutine and return Future immediately
- `register_session(session)` - Track session in WeakSet for cleanup
- `cleanup_all()` - Stop all sandboxes in registered sessions

The daemon thread approach:
- Works in Jupyter notebooks without nest_asyncio
- Independent of user-managed event loops
- Allows cleanup via atexit and signal handlers

### Cleanup Handlers (`_cleanup.py`)

Lazy process hooks for graceful sandbox shutdown. `import cwsandbox` does not install them. Activation happens when the caller first owns a sandbox: standalone `Sandbox` construction (`run()`, `run_from_template()`, `run_from_file()`, or `Sandbox()`) or `Session._register_sandbox()` (`sandbox()`, `adopt()`, `list(adopt=True)`, `from_id(adopt=True)`). Empty Sessions and passive `Sandbox.from_id()` do not activate.

`atexit` can register from any thread. SIGINT/SIGTERM install only on the main thread. Off-main activation skips signals without raising and retries on a later main-thread activation.

Embedded hosts that own process lifecycle can call `cwsandbox.disable_signal_handlers()` or set `CWSANDBOX_DISABLE_SIGNAL_HANDLERS` to `1`/`true`/`yes`/`on` before the first owned sandbox. That skips SIGINT/SIGTERM installation. Changing the environment variable after installation has no effect. A late `disable_signal_handlers()` call raises without mutating disable/install state. `atexit` remains registered. There is no public re-enable path.

- `_cleanup()`: Calls `_LoopManager.cleanup_all()` with re-entrancy guard
- `_signal_handler()`: Handles SIGINT/SIGTERM, chains to original handlers
- `_activate_cleanup_handlers()`: Lock-guarded lazy atexit + main-thread signal install
- `disable_signal_handlers()`: Process-wide, sticky signal opt-out for embedded hosts
- `_reset_for_testing()`: Restores handlers and clears registration plus disable state

On first signal, performs cleanup then chains to original handler. On second signal during cleanup, forces immediate exit.

### Module-Level Utilities

**`cwsandbox.results()`**: Block for one or more OperationRefs and return results.

```python
# Single ref
data = cwsandbox.results(sandbox.read_file("/path"))

# Multiple refs
all_data = cwsandbox.results([sb.read_file(f) for f in files])
```

**`cwsandbox.wait()`**: Wait for Sandbox, OperationRef, or Process objects to complete. Returns `(done, pending)` tuple.

```python
# Wait for all sandboxes to be running
sandboxes = [Sandbox.run(...) for _ in range(5)]
done, pending = cwsandbox.wait(sandboxes)

# Wait for first N to complete
done, pending = cwsandbox.wait(refs, num_returns=2)

# Wait with timeout
done, pending = cwsandbox.wait(procs, timeout=30.0)
```

**`cwsandbox.disable_signal_handlers()`**: Process-wide opt-out of SDK SIGINT/SIGTERM ownership. Call before first sandbox ownership; a later call raises. Changing `CWSANDBOX_DISABLE_SIGNAL_HANDLERS` after installation has no effect. `atexit` still registers lazily. The host must stop resources it owns.

```python
import cwsandbox

cwsandbox.disable_signal_handlers()
asyncio.run(run_worker())
```

**`Waitable`**: Type alias for objects that can be waited on: `Sandbox | OperationRef[Any] | Process | TerminalSession`.

### Discovery API

Module-level sync functions (`_discovery.py`) for querying available runners and capabilities. These are simple read-only queries that return results directly (no `OperationRef`/`await` needed). **Profiles are removed** — place with `placement_mode` + runner capabilities / `runner_ids`.

**Functions:**
- `list_runners(*, runner_group_id=None, gpu_type=None, architecture=None, healthy_only=False, include_resources=False, min_available_cpu_millicores=None, min_available_memory_bytes=None, min_available_gpu_count=None, service_visibility=None)` -> `list[Runner]`: List available runners with optional filtering. Set `include_resources=True` for live resource availability. Auto-paginates.
- `get_runner(runner_id, *, organization_id)` -> `Runner`: Get a single runner by `(organization_id, runner_id)`. Raises `RunnerNotFoundError` if not found.

**Types:**
- `Runner`: Frozen dataclass with capacity, `supported_gpu_types`, `supported_architectures`, `supported_service_visibilities`, optional `RunnerResources`. Has human-readable `__repr__`.
- `RunnerResources`: Live resource availability (`available_cpu_millicores`, `available_memory_bytes`, `available_gpu_count`, `running_sandboxes`).

**Utilities:**
- `format_bytes(value)`: Format bytes as human-readable string (e.g., `17179869184` -> `'16.0 GiB'`).
- `format_cpu(millicores)`: Format CPU millicores (e.g., `4000` -> `'4.0 vCPU'`).

Usage:
```python
import cwsandbox

runners = cwsandbox.list_runners(include_resources=True, service_visibility="public")
for r in runners:
    print(r)

runner = cwsandbox.get_runner("runner-123", organization_id=runners[0].organization_id)
print(f"CPU: {cwsandbox.format_cpu(runner.max_cpu_millicores)}")
```

The API reference generator in `coreweave/docs` needs `MANIFEST_GROUPS` updated for v1 types.

### Unsupported on 1.0 (not a hybrid fallback)

These were never public 0.26 SDK surfaces and remain unsupported until v1 backends implement them: Settings **WIF admin**, **SecretStore admin** CRUD, **NetworkService** / `network_ids`, **TOKEN** product endpoints, mixed PRIVATE+PUBLIC on one sandbox. Create-time `Secret` inject and FSS bucket get/set still work.

### Backend Communication

Uses gRPC via `grpcio` with vendored v1 proto stubs in `src/cwsandbox/_proto/` (`sandbox_*`, `discovery_*`, `settings_*`, `sandbox_template_*`, `volume_*`, `network_config_*`, `runtime_class_*`). Refresh via `scripts/update-protos.sh` (protobuf runtime v26.1; see `scripts/buf.gen.python.yaml`).

**Channel management** (`_network.py`): Provides `parse_grpc_target()` for URL-to-target conversion and `create_channel()` for secure/insecure async channel creation. Auth headers are passed directly to streaming calls via metadata (interceptors don't work with request iterators).

**Streaming exec**: Uses native gRPC bidirectional streaming with request iterator pattern for proper half-close semantics via iterator completion.

### Related Repositories

- **Backend**: [github.com/coreweave/sandbox](https://github.com/coreweave/sandbox) - Server-side implementation (Go). Use `/repo-explore` to investigate backend behavior, API contracts, or debug client-server issues.

## Test Structure

- `tests/unit/` - Mock-based tests, no network calls. Default pytest path.
- `tests/integration/` - Real sandbox operations, requires auth. Run explicitly.

Unit test conftest clears all auth env vars before each test (`autouse=True` fixture).

### Integration Test Timing

Integration tests create real sandboxes and take significant time:
- **Individual test**: 5-15 seconds (sandbox startup + operation)
- **Full suite**: ~3 minutes total
- **Sandbox startup**: 30-60 seconds (mostly backend scheduling)

When running integration tests:
```bash
mise run test:e2e                         # Full suite (~2.5 minutes)
mise run test:e2e:parallel                # Parallel execution (faster)

# Individual test with timeout
timeout 120 uv run pytest tests/integration/cwsandbox/test_sandbox.py::test_sandbox_lifecycle -v
```

**Important**: If integration tests hang beyond expected times, check:
1. API patterns match current sync/async hybrid design (use `.result()`, not `await`)
2. Sandbox reaches RUNNING status before file operations

### Integration Test Patterns

Tests should use the sync/async hybrid API:
```python
# Correct pattern
def test_sandbox_example(sandbox_defaults: SandboxDefaults) -> None:
    with Sandbox.run(defaults=sandbox_defaults) as sandbox:
        result = sandbox.exec(["echo", "hello"]).result()
        assert result.returncode == 0
```

## Exception Hierarchy

```
CWSandboxError
├── CWSandboxAuthenticationError
├── SandboxError
│   ├── SandboxNotRunningError
│   │   └── SandboxUnavailableError      # transient service unavailability (gRPC UNAVAILABLE / AIP-193 UNAVAILABLE_REASONS)
│   │       └── SnapshotBackendThrottledError  # transient FSS throttle/inflight cap (CWSANDBOX_FSS_BACKEND_THROTTLED / _INFLIGHT_LIMIT); retryable
│   │   # raw SandboxNotRunningError is also emitted for CANCELLED and local-stop paths
│   ├── SandboxTimeoutError
│   │   ├── SandboxRequestTimeoutError   # gRPC request deadline (DEADLINE_EXCEEDED)
│   │   ├── SandboxCommandTimeoutError   # user command exceeded its timeout (AIP-193 CWSANDBOX_COMMAND_TIMEOUT)
│   │   ├── SnapshotWaitTimeoutError     # wait_for_ready budget exceeded (CWSANDBOX_FSS_WAIT_TIMEOUT)
│   │   └── VolumeWaitTimeoutError       # Volume.wait_until_ready budget exceeded
│   ├── SandboxResourceExhaustedError    # backend resource pressure (gRPC RESOURCE_EXHAUSTED)
│   ├── SandboxTerminalStateUnavailableError  # post-stop NOT_FOUND past retry budget (backend did not report terminal state)
│   ├── SandboxProtocolError             # Get response could not be decoded (gRPC yields None); fatal, never retried
│   ├── SandboxTerminatedError
│   ├── SandboxFailedError               # .sandbox_id, .status_reason attributes
│   ├── SandboxNotFoundError             # .sandbox_id attribute
│   ├── SandboxNameInUseError            # CWSANDBOX_SANDBOX_DISPLAY_NAME_IN_USE (ALREADY_EXISTS): display_name held by another active sandbox
│   ├── SandboxExecutionError            # .exec_result, .exception_type, .exception_message attributes
│   ├── SandboxFileError                 # .filepath attribute
│   ├── SandboxLogResumeError            # stream_logs(resume=...) cannot continue the session; .cursor, .stream_code
│   │   └── SandboxLogReplayGapError     # cursor below the replay window (stream_code "REPLAY_GAP")
│   └── SandboxSnapshotError             # FSS failures; .file_system_snapshot_id attribute
│       ├── SnapshotNotFoundError        # CWSANDBOX_FSS_NOT_FOUND
│       ├── SnapshotNotReadyError        # CWSANDBOX_FSS_NOT_READY
│       ├── SnapshotNotSupportedError    # CWSANDBOX_FSS_NOT_SUPPORTED (org not enabled for FSS)
│       ├── SnapshotSizeExceededError    # CWSANDBOX_FSS_SIZE_EXCEEDED
│       ├── SnapshotQuotaExceededError   # CWSANDBOX_FSS_QUOTA_EXCEEDED
│       └── SnapshotBucketMismatchError  # CWSANDBOX_FSS_BUCKET_MISMATCH (reversible)
│   └── VolumeError                      # registered Volume failures; .volume_id attribute
│       ├── VolumeNotFoundError
│       ├── VolumeNotReadyError
│       ├── VolumePlacementConflictError
│       ├── VolumeTypeNotSupportedError
│       ├── VolumeNotSnapshottableError
│       ├── VolumeRunnerIneligibleError
│       ├── VolumeBackendNotFoundError
│       ├── VolumeInUseError
│       └── VolumeQuotaExceededError
│       # VolumeRunnerUnavailableError also subclasses SandboxUnavailableError (retryable)
│   └── NetworkConfigError               # NetworkConfig failures; .network_config_id attribute
│       ├── NetworkConfigNotFoundError   # CWSANDBOX_NETWORK_CONFIG_NOT_FOUND (also bare NOT_FOUND on NetworkConfig RPCs)
│       ├── NetworkConfigInUseError      # CWSANDBOX_NETWORK_CONFIG_IN_USE (bound to another live sandbox)
│       ├── NetworkConfigEtagMismatchError  # CWSANDBOX_ETAG_MISMATCH (ABORTED); reload and retry
│       └── DNSEgressUnavailableError    # CWSANDBOX_DNS_EGRESS_UNAVAILABLE; also subclasses SandboxUnavailableError (retryable)
├── DiscoveryError
│   └── RunnerNotFoundError              # .runner_id attribute
└── FunctionError
    └── AsyncFunctionError
```

(`ProfileNotFoundError` may still exist in `exceptions.py` for import compatibility but is not part of the public 1.0 surface.)

**Poll retry classification**: The sandbox-status poll loop splits exception
classes into retryable and fatal, dispatched purely by ``isinstance`` against a
registry tuple. See ``_classify_poll_error`` and ``_RETRYABLE_POLL_EXCEPTIONS``
in ``src/cwsandbox/_sandbox.py`` for the current membership. Retryable classes
are subclasses of the existing umbrella exceptions, so callers catching the
parent classes continue to work unchanged.

**FSS RPC retries**: The file-system snapshot RPCs (`snapshot()`/`create_snapshot()`,
`get_snapshot`, `list_snapshots`, `delete_snapshot`, bucket config) retry
*transient* errors with a bounded wall-clock budget
(`DEFAULT_FSS_RETRY_BUDGET_SECONDS`, default 30s; set to 0 to disable). They
reuse the poll loop's `_classify_poll_error`, so only the same retryable classes
are retried — transient unavailability, request-deadline, resource-exhaustion,
and FSS backend-throttling. Everything else (NOT_FOUND, FAILED_PRECONDITION,
quota/size, NOT_SUPPORTED) is fatal on the first attempt. Backoff is decorrelated
jitter honoring AIP-193 `RetryInfo` hints, via the shared `_retry_transient_rpc`
helper. `snapshot()` auto-generates a `request_id` when the caller omits one,
so a retried create dedups instead of producing a duplicate snapshot.

## Examples

The `examples/` directory contains runnable scripts demonstrating common patterns:
- `discover_infrastructure.py` - Runner discovery, visibilities, capacity filters, placement tips
- `quick_start.py`, `basic_execution.py`, `streaming_exec.py`, `stdin_streaming.py` - Sandbox creation and execution
- `resource_configuration.py` - ResourceOptions, flat dict, nested dict, GPU, and response properties
- `audio_transcription.py` - Single-GPU (`rtxp6000-8x`) Qwen3-ASR transcription of a local audio file
- `function_decorator.py` - Remote function execution with `@session.function()`
- `multiple_sandboxes.py` - Session-based parallel execution
- `interactive_streaming_sandbox.py` - Log streaming with `stream_logs()` and CLI interaction (`exec`, `sh`, `logs`)
- `tls_passthrough.py` - TLS passthrough Create/Get/List address + SNI GET
- `https_share_token.py` - share-token HTTPS + header fetch
- `reconnect_to_sandbox.py`, `async_patterns.py` - Reconnection and async patterns
- `delete_sandboxes.py` - Deletion patterns with `Sandbox.delete()`
- `list_stopped_sandboxes.py` - `Sandbox.list(show_terminated=True)`
- `file_system_snapshots.py` - Snapshot/restore/fork with `file_system_snapshot` / scratch volumes
- `error_handling.py` - Exception hierarchy and error recovery patterns
- `session_adopt_orphans.py`, `cleanup_by_tag.py`, `cleanup_old_sandboxes.py` - Orphan management and cleanup
- `parallel_batch_job.py` - Parallel batch processing with progress tracking

See `examples/README.md` and `examples/AGENTS.md` for full documentation. For detailed guides, see [docs.coreweave.com](https://docs.coreweave.com/products/coreweave-sandbox/client).

### Key Design Decisions

**One dialect per release**: 1.0.x is Sandbox v1 only; freeze 0.26.x for v1beta2. No dual stubs or `api_version` switch.

**Thread Safety**: The sync API is designed for **single-threaded use**. Calling `.result()` from multiple threads simultaneously is not supported without external synchronization. Users wanting multi-threaded access should use one sandbox per thread or add their own locking. This is intentional to keep the implementation simple.

**Lazy-Start Model**: `Sandbox.run()` returns after the backend accepts the request and any needed share-token recovery finishes; it does NOT wait for RUNNING status. Recovery can add up to 15s when an accepted create omits the token. Blocking for readiness happens explicitly via `.wait()`.

**Single Internal Implementation**: There is one async implementation internally. The sync/async flexibility comes from how users consume results (`.result()` vs `await`), not from duplicate code paths.

**ResourceOptions and Overcommit**: GPU is a separate field from requests/limits because the backend does not support GPU overcommit. Flat dict backward compatibility is maintained for CPU/memory (legacy form sets requests == limits for Guaranteed QoS). The flat dict form for GPU (`{"gpu_count": N}`) is a breaking change - use `ResourceOptions(gpu={"count": N})` instead. The `resource_requests` and `resource_limits` properties are populated only from start-response data, so they are None for sandboxes discovered via `Sandbox.from_id()` or `Sandbox.list()`.

## License Headers

All new files MUST include an SPDX license header. See [CONTRIBUTING.md](CONTRIBUTING.md) for full policy.

**License by directory:**
- Everything: `Apache-2.0`
- `examples/`: `BSD-3-Clause`

**Python files** (`.py`):
```python
# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client
```

**Markdown files** (`.md`):
```html
<!--
SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
SPDX-License-Identifier: Apache-2.0
SPDX-PackageName: cwsandbox-client
-->
```

Use `BSD-3-Clause` instead for files under `examples/`. Validate with `reuse lint`.

## Temporary File Conventions

When creating temporary analysis or planning documents, use these filename suffixes to ensure they are gitignored:

| Suffix | Use Case |
|--------|----------|
| `-OLD.md` | Superseded or archived versions of documents |
| `-draft.md` | Work in progress, not ready for review |
| `-tmp.md` | Temporary files for single-session analysis |
| `-notes.md` | Personal analysis notes |

Example: `docs/api-redesign-draft.md` or `docs/spec-sync-api-OLD.md`

Files with these suffixes are excluded from git via `.gitignore`. For permanent documentation, use clear names without temporary markers.
