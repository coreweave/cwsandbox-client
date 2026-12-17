# CHANGELOG


## [1.31.0](https://github.com/coreweave/cwsandbox-client/compare/v1.30.0...v1.31.0) (2026-12-17)


### Features

* **fss:** support private file-system snapshots in Python and CLI ([#229](https://github.com/coreweave/cwsandbox-client/issues/229)) ([a20b9e6](https://github.com/coreweave/cwsandbox-client/commit/a20b9e6d83950fa2b6c30abcb02c283bf7c90508))


### Bug Fixes

* **sdk:** handle undecodable stream responses and stale direct credentials ([#234](https://github.com/coreweave/cwsandbox-client/issues/234)) ([981bbad](https://github.com/coreweave/cwsandbox-client/commit/981bbad9a642e4a509cddcad5d007a17315e1a05))

## [1.30.0](https://github.com/coreweave/cwsandbox-client/compare/v1.29.0...v1.30.0) (2026-12-09)


### Features

* **sandbox:** add headless_services create option ([#218](https://github.com/coreweave/cwsandbox-client/issues/218)) ([53ef4ca](https://github.com/coreweave/cwsandbox-client/commit/53ef4ca1a035fed6d161e6b8aaf61ecbef444e80))
* **sandbox:** add upload_directory with resumable parts ([#213](https://github.com/coreweave/cwsandbox-client/issues/213)) ([de78dae](https://github.com/coreweave/cwsandbox-client/commit/de78dae6b0b2dd815adb622f0ec813bd1f28d49a))


### Bug Fixes

* **exec:** close streams when command preparation fails ([#193](https://github.com/coreweave/cwsandbox-client/issues/193)) ([dce8540](https://github.com/coreweave/cwsandbox-client/commit/dce8540301814b46063a5385918144f391a18cb5))
* **exec:** keep multi-byte characters split across output frames ([#227](https://github.com/coreweave/cwsandbox-client/issues/227)) ([0053855](https://github.com/coreweave/cwsandbox-client/commit/0053855101a0d0f9b36831d340acfabad69c982f))
* **exec:** raise SandboxTimeoutError when the deadline fires mid-send ([#221](https://github.com/coreweave/cwsandbox-client/issues/221)) ([cd8dc45](https://github.com/coreweave/cwsandbox-client/commit/cd8dc4551acd27f17c72c7e3579914ff3b06fb55))

## [1.29.0](https://github.com/coreweave/cwsandbox-client/compare/v1.28.0...v1.29.0) (2026-12-03)


### Features

* **sandbox:** add Sandbox.purge for bulk stop by tags ([#217](https://github.com/coreweave/cwsandbox-client/issues/217)) ([7f638fc](https://github.com/coreweave/cwsandbox-client/commit/7f638fccfa7afecdd3f7e06bd212aa1004b1b7cc))
* **sandbox:** filter list_snapshots by source sandbox on the server ([#212](https://github.com/coreweave/cwsandbox-client/issues/212)) ([ef02827](https://github.com/coreweave/cwsandbox-client/commit/ef0282713952c3b42db060e9d8ecd65b5054fd54))
* **volume:** create platform-managed volumes ([678b7a9](https://github.com/coreweave/cwsandbox-client/commit/678b7a921f67b4bbc858d94c7b647a9652747ad5))
* **volume:** create platform-managed volumes ([5619a05](https://github.com/coreweave/cwsandbox-client/commit/5619a05f7bf2dfc7991267912c5f977ed95257ee))


### Bug Fixes

* **volume:** require source and keep pvc/managed as narrowing accessors ([0cd6308](https://github.com/coreweave/cwsandbox-client/commit/0cd6308c51b0ca8464e5fc8976ebeb41b6587aaf))

## v1.28.0 (2026-11-10)

### Features

- Support sandbox display_name ([#211](https://github.com/coreweave/cwsandbox-client/pull/211),
  [`5b0e107`](https://github.com/coreweave/cwsandbox-client/commit/5b0e107a4429dfa009a7eb74e173f85ce2a35a07))


## v1.27.0 (2026-11-06)

### Bug Fixes

- **network-config**: Reconcile etag mismatch on a retried guarded update
  ([`3a5f538`](https://github.com/coreweave/cwsandbox-client/commit/3a5f53817b1170fe75f4b8115f67da7f16ef37a3))

A guarded update retried after a transient error can hit ETAG_MISMATCH because the earlier attempt
  committed before its response was lost. The caller then saw a conflict even though their values
  were stored.

On a mismatch from a retry, read the config and return it when every masked field already holds the
  requested value. Otherwise raise the mismatch as before. A first-attempt mismatch, an unguarded
  update, and an empty mask are not reconciled.

### Chores

- **proto**: Vendor network_config v1 stubs
  ([`bccfd8b`](https://github.com/coreweave/cwsandbox-client/commit/bccfd8bb6e4d46d7c359c055c65c9aeb8d9b8a64))

Generate the vendored coreweave.sandbox.v1 stubs from the public
  buf.build/coreweave/sandbox:c235626bd1414b0a9b6d22cb8bcd6838 module. This adds
  NetworkConfigService and the network_config messages; the existing vendored stubs (including
  SandboxSpec / PartialSandboxSpec network_config_id) are unchanged at this commit. network.proto
  (NetworkService) stays excluded.

### Documentation

- Say dns_egress_names can change after create; fix API-ref path
  ([`1b14c45`](https://github.com/coreweave/cwsandbox-client/commit/1b14c458be35bd722acf85ef4f25f26c011c6657))

update_network() can change the granted hostnames while the sandbox runs. The coreweave/docs
  generator now lives under utils/.

- **sandbox**: Clarify termination behavior
  ([`485898b`](https://github.com/coreweave/cwsandbox-client/commit/485898bd02c6e13442221e585e841976f10043ab))

Explain that `SandboxTerminatedError` applies to client-initiated stops and legacy `TERMINATED`
  status, not external stops reported as `COMPLETED`.

- **sandbox**: Refine termination documentation
  ([`14d0828`](https://github.com/coreweave/cwsandbox-client/commit/14d0828319e1dc12f689b83f889df379f4ae02a7))

Clarify sandbox listing defaults and terminal status filters, and format termination-related API
  references consistently.

### Features

- **network**: Add dns_egress mode to NetworkOptions
  ([`977f183`](https://github.com/coreweave/cwsandbox-client/commit/977f183e0289c3b3ee010927537973acea0f0f4d))

NetworkOptions had no way to set the port-53 DNS mode (proto field NetworkOptions.dns_egress), and
  Sandbox never read back status.effective_dns_egress. Dynamic network updates can flip that mode,
  so the SDK needs both directions.

Add a DNSEgressMode enum (unspecified / allow / deny), accept it (or a string) as
  NetworkOptions.dns_egress, map it onto the create spec, and expose the echoed mode as
  Sandbox.effective_dns_egress (None when the backend does not report one).

- **network-config**: Add NetworkConfig resource
  ([`6ae1b10`](https://github.com/coreweave/cwsandbox-client/commit/6ae1b10cab868a4858689e1de95d469b59c76f55))

Add NetworkConfig, a Volume-shaped wrapper over NetworkConfigService: create (caller-chosen id,
  generated request_id), get, list (with the platform_managed filter and auto-pagination), update,
  and delete (allow_missing, NOT_FOUND on retry treated as success).

update always sends an explicit update_mask. By default it names every field set on the
  NetworkOptions passed, so NetworkOptions(egress=[]) clears egress; the backend's omitted-mask rule
  cannot clear a repeated field. Short paths ("egress") are accepted, "*" replaces all five fields,
  and [] is sent as the server-side no-op. An optional etag guards a read-modify-write. A client
  deadline is not retried, because a bound update may wait server-side for RUNNING up to the request
  timeout.

Map the new reasons to typed exceptions under NetworkConfigError: NETWORK_CONFIG_NOT_FOUND,
  NETWORK_CONFIG_IN_USE, ETAG_MISMATCH, and DNS_EGRESS_UNAVAILABLE (also a SandboxUnavailableError,
  so the transient retry loop honors its RetryInfo hint). RUNNER_UNAVAILABLE already maps to
  SandboxUnavailableError.

- **sandbox**: Bind network_config_id on create and add update_network
  ([`efae329`](https://github.com/coreweave/cwsandbox-client/commit/efae32971f85ec77b90565760f10b900ddaf5696))

Sandbox.run, run_from_template (as an override), and session.sandbox take network_config_id to bind
  a precreated NetworkConfig. It is mutually exclusive with network, skips SandboxDefaults.network,
  and is rejected by run_from_file. Sandbox.network_config_id echoes the bound id from
  create/Get/list.

update_network() waits for RUNNING, updates the bound config, then refreshes effective_* from the
  backend. A failed refresh is logged rather than raised because the update itself succeeded.

### Testing

- **network-config**: Add integration tests for NetworkConfig
  ([`c23ebc2`](https://github.com/coreweave/cwsandbox-client/commit/c23ebc2c56de4e41cefcfcca324a4765a8956a0f))

Covers unbound CRUD with a guarded update, precreate bind with IN_USE on a second sandbox, and a
  live hostname add/remove through update_network. Skips when the backend does not serve
  NetworkConfig or the fleet cannot grant names live.


## v1.26.0 (2026-11-04)

### Features

- **sandbox**: Expose log resume cursor on stream_logs
  ([#205](https://github.com/coreweave/cwsandbox-client/pull/205),
  [`3b686b1`](https://github.com/coreweave/cwsandbox-client/commit/3b686b1bae82b536d2945a27c8978df33bf07aef))


## v1.25.0 (2026-11-03)

### Features

- **snapshot**: Add create_snapshot() returning the full record
  ([#208](https://github.com/coreweave/cwsandbox-client/pull/208),
  [`e4d882a`](https://github.com/coreweave/cwsandbox-client/commit/e4d882a690e67c551187d1aac3adf94cf3475a42))

Signed-off-by: scott-cw <171452645+scott-cw@users.noreply.github.com>


## v1.24.0 (2026-11-03)

### Documentation

- **examples**: Add single-GPU audio transcription example
  ([#207](https://github.com/coreweave/cwsandbox-client/pull/207),
  [`863b7a1`](https://github.com/coreweave/cwsandbox-client/commit/863b7a116e7ed912b414530ab0981c5b89e4b831))

Show the smallest end-to-end GPU workload: upload a local audio file, transcribe it with
  Qwen3-ASR-1.7B on one rtxp6000-8x GPU, and print the text. The image digest and GPU type match the
  qwen-asr-server deployment that backs gruntcoding, so the example runs on the same hardware and
  stack as that service.

### Features

- **sandbox**: Add Sandbox.list_page for page-by-page listing
  ([#206](https://github.com/coreweave/cwsandbox-client/pull/206),
  [`ae39938`](https://github.com/coreweave/cwsandbox-client/commit/ae39938675df0039e96c5227d5e62d8498ecb126))

Signed-off-by: scott-cw <171452645+scott-cw@users.noreply.github.com>


## v1.23.0 (2026-11-01)

### Features

- **sandbox**: Add read_files, write_files, and read_text
  ([#204](https://github.com/coreweave/cwsandbox-client/pull/204),
  [`24e29e8`](https://github.com/coreweave/cwsandbox-client/commit/24e29e83999076dc345e8dfabb570266295e9928))


## v1.22.0 (2026-10-26)

### Features

- **sandbox**: Support Compose container engine mode in run_from_file
  ([#199](https://github.com/coreweave/cwsandbox-client/pull/199),
  [`4709243`](https://github.com/coreweave/cwsandbox-client/commit/4709243e298ff1ec0401b31045618f1eb8a02760))

Sandbox.run_from_file accepts control=SandboxControl.CONTAINER_ENGINE, which runs the Compose file
  as written under Docker Compose in the cws-engine container. primary_service is now required only
  for platform control. image_pull_credentials is accepted as a list, one credential per registry,
  in both modes. Sandbox.control reports the backend's value from create, Get, list, and from_id
  responses.

Regenerate the v1 stubs and vendor runtime_class_pb2, which sandbox.proto now imports. Reserve the
  cws-engine container name.


## v1.21.0 (2026-10-24)

### Bug Fixes

- **snapshot**: Unify typed failures and expose retry budget
  ([`bd3c7b8`](https://github.com/coreweave/cwsandbox-client/commit/bd3c7b89b80c8b82c2dc55ae7de73817b79eef21))

### Features

- **sandbox**: Add opt-in capacity retries for create
  ([`dfae951`](https://github.com/coreweave/cwsandbox-client/commit/dfae9511c91a48abdf17935c369fe9d069db5402))


## v1.20.0 (2026-10-24)

### Features

- **sandbox**: Expose tags and creation time on discovered sandboxes
  ([`ea6b822`](https://github.com/coreweave/cwsandbox-client/commit/ea6b822d17dcf07ab2fb71a15d779a36366530c5))


## v1.19.6 (2026-10-23)

### Bug Fixes

- **exec**: Raise when the stream ends without an exit status
  ([`cfc36e6`](https://github.com/coreweave/cwsandbox-client/commit/cfc36e64dd661ba962d72cd5b8244b6ec778800a))

exec() reported returncode 0 when the stream closed with no exit or error frame, so a command
  interrupted before it exited looked successful, even with check=True. It now raises
  SandboxExecutionError, matching the binary exec and streaming file-read paths.

Callers that got returncode 0 from an interrupted stream now get an exception instead. That result
  was wrong: the command may not have finished.


## v1.19.5 (2026-10-22)

### Bug Fixes

- **sandbox**: Reduce startup status detection delay
  ([`6f551e4`](https://github.com/coreweave/cwsandbox-client/commit/6f551e43399336450c3afa42c8e4aa903aac3d31))


## v1.19.4 (2026-10-20)

### Bug Fixes

- **client**: Back off direct connection retries after UNIMPLEMENTED
  ([`6d01092`](https://github.com/coreweave/cwsandbox-client/commit/6d0109282e32607e21c9fa489f9aeae7365924c6))


## v1.19.3 (2026-10-19)

### Bug Fixes

- **exec**: Bound preparation and clean up stdin tasks
  ([`ab12ae1`](https://github.com/coreweave/cwsandbox-client/commit/ab12ae1a737b91dc232921d1f3c3411cc951c749))

- **exec**: Enforce execution deadlines without extra grace
  ([`1e05453`](https://github.com/coreweave/cwsandbox-client/commit/1e054534f1bb084ec7a9e8d842dfc7bfa19aa001))

### Documentation

- **timeouts**: Clarify remaining client buffer usage
  ([`24a869e`](https://github.com/coreweave/cwsandbox-client/commit/24a869ed123b091387c1082299645b2a92692150))


## v1.19.2 (2026-10-19)

### Bug Fixes

- **streams**: Preserve pending items across reader cancellation
  ([`4976470`](https://github.com/coreweave/cwsandbox-client/commit/4976470b9541b7578491b4e588a7f6850b8cd2c2))

- **streams**: Wake async readers on their owning event loop
  ([`48ca570`](https://github.com/coreweave/cwsandbox-client/commit/48ca570ec6214215bd1f9a4f2000d138b7a5c388))


## v1.19.1 (2026-10-13)

### Bug Fixes

- **client**: Fall back on negotiation errors and expose CLI transport
  ([`afa2d9f`](https://github.com/coreweave/cwsandbox-client/commit/afa2d9f4e68909fa6d5484e728fa527be3ab9acf))


## v1.19.0 (2026-10-09)

### Features

- **cli**: Add --auth option for W&B authentication
  ([`8530fb0`](https://github.com/coreweave/cwsandbox-client/commit/8530fb00443e4e40fe3f9dd7422b3a15dd6f352f))

Add a global --auth option (env: CWSANDBOX_AUTH) to the cwsandbox CLI that selects coreweave_api_key
  or wandb for the whole CLI process. The W&B entity and project come from WANDB_ENTITY and
  WANDB_PROJECT via W&B settings, so no per-command flags are needed. Omitting --auth keeps the
  existing behavior.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


## v1.18.0 (2026-10-01)

### Documentation

- Add CLI usage examples ([#174](https://github.com/coreweave/cwsandbox-client/pull/174),
  [`8b742d3`](https://github.com/coreweave/cwsandbox-client/commit/8b742d3b3bf3df956811b2c7301dff40fd0352e1))

### Features

- **auth**: Add WandbAuth with explicit entity and project
  ([#186](https://github.com/coreweave/cwsandbox-client/pull/186),
  [`5ac58e2`](https://github.com/coreweave/cwsandbox-client/commit/5ac58e23f1d506f5d83771d408361d4f8e4754ec))

AuthStrategy.WANDB takes no arguments, so the W&B entity could only be chosen through WANDB_ENTITY
  or W&B settings files. Users who belong to several teams or organizations fell back to their
  default entity with no way to choose another in code.

Add WandbAuth(entity=..., project=...), an AuthProvider that resolves W&B credentials the same way
  as AuthStrategy.WANDB. The entity is now taken from the explicit argument, then the active
  wandb.run, then W&B settings. wandb.init(entity=...) applies to a copy of the global settings, so
  it was previously ignored. When no entity is set, the request still omits it and the default
  entity is used.

AuthStrategy.WANDB is equivalent to WandbAuth().

Co-authored-by: Claude Opus 5.5 <noreply@anthropic.com>


## v1.17.0 (2026-09-28)

### Features

- **sandbox**: Surface state_reason on SandboxFailedError
  ([#184](https://github.com/coreweave/cwsandbox-client/pull/184),
  [`f1d2977`](https://github.com/coreweave/cwsandbox-client/commit/f1d297796a3bbd0bdf04538a582bc8de342e986f))

The backend reports why a sandbox FAILED in status.state_reason (for example "ErrImagePull: Failed
  to pull image ..."), but the SDK dropped it and raised a fixed "Sandbox <id> failed to start"
  message. Callers could not tell an infrastructure image-pull failure from a user error.

Cache state_reason from every Get/list/create response, expose it as Sandbox.status_reason, and
  carry it on SandboxFailedError as .status_reason (plus .sandbox_id), appended to the message. The
  message is unchanged when the backend reports no reason.

Co-authored-by: Claude Opus 5.5 <noreply@anthropic.com>


## v1.16.0 (2026-09-25)

### Bug Fixes

- **sandbox**: Document omitted HTTPS endpoint auth and assert share-token query status
  ([`b3db5ce`](https://github.com/coreweave/cwsandbox-client/commit/b3db5ce955c8553d98378a2670db972b1448a92b))

- **sandbox**: Freeze accepted create request for share-token replay
  ([`e5096a5`](https://github.com/coreweave/cwsandbox-client/commit/e5096a5a61499b5edb4e72a0459e47a8513bf98c))

Co-authored-by: Cursor <cursoragent@cursor.com>

- **sandbox**: Honor request timeout during share-token recovery
  ([`ba99ad2`](https://github.com/coreweave/cwsandbox-client/commit/ba99ad2249c183505f5b6b9377c245e0b5755c8f))

Clamp replay RPCs to the configured client timeout and document the bounded post-acceptance recovery
  wait.

Co-authored-by: Cursor <cursoragent@cursor.com>

- **sandbox**: Map HTTPS endpoint auth safely and redact share tokens in tests
  ([`a315186`](https://github.com/coreweave/cwsandbox-client/commit/a3151862b99d8ee2330c3bca4c7d7235e5e471c3))

- **sandbox**: Recover omitted share tokens via bounded create replay
  ([`fa80cee`](https://github.com/coreweave/cwsandbox-client/commit/fa80cee6fe4e2e297f2e90c8ad85a72e10820da2))

Replay the frozen create request when Gateway omits the create-only token, outside the start lock,
  with a short overall budget. Concurrent start() calls join one recovery generation; terminal
  replay stops recovery; run_from_file() does not replay.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- **sandbox**: Add HTTPS SHARE_TOKEN auth and create-only endpoint_share_token
  ([`504f83d`](https://github.com/coreweave/cwsandbox-client/commit/504f83d7ea4c29e239fdd1df34724e7af6961af9))

- **sandbox**: Wrap endpoint_share_token in EndpointShareToken with redacted repr and as_headers()
  ([`df45998`](https://github.com/coreweave/cwsandbox-client/commit/df45998a409912d8ac4ce1925b4313e003a861e2))


## v1.15.1 (2026-09-25)

### Bug Fixes

- **sandbox**: Retry delete, stop, and read_file on hinted UNAVAILABLE
  ([#177](https://github.com/coreweave/cwsandbox-client/pull/177),
  [`391a043`](https://github.com/coreweave/cwsandbox-client/commit/391a043d9074773c65a50036843797fdf0529f24))

Sandbox.delete(), plain stop(), and gateway read_file() now retry up to 3 attempts when the server
  returns gRPC UNAVAILABLE with a RetryInfo delay, sleeping that delay plus up to 20% within the
  RPC's own timeout. A hint over 10 s is not retried, and a retry needs at least 5 s left for the
  next attempt. Previously a single transient rejection failed the call even though a retry a few
  seconds later would succeed.

Bare UNAVAILABLE, exec, streams, creates, writes, and stop with snapshot_on_stop are not retried. A
  not-found answer on a retry counts as deleted/stopped.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


## v1.15.0 (2026-09-25)

### Bug Fixes

- **cleanup**: Require `disable_signal_handlers()` before signal installation
  ([`7cf596e`](https://github.com/coreweave/cwsandbox-client/commit/7cf596e7f31004171c7c6dfdcc1b89432e265dd4))

### Code Style

- **cleanup**: Reformat signal handler error message on one line
  ([`1c00186`](https://github.com/coreweave/cwsandbox-client/commit/1c00186345085e9c817a8d9297150f56da97ee34))

### Features

- **cleanup**: Add disable_signal_handlers() for embedded host signal ownership
  ([`24615f2`](https://github.com/coreweave/cwsandbox-client/commit/24615f2e26f7aa77a102e81e3e52e23b8af7a3f7))


## v1.14.4 (2026-09-25)

### Bug Fixes

- **cleanup**: Activate signal/atexit handlers on the calling thread for adopted and remote ops
  ([`06cc519`](https://github.com/coreweave/cwsandbox-client/commit/06cc5191460bc1696fc3530ec4e21908a57b9f24))

Move cleanup-handler activation into a dedicated `Session._activate_cleanup_handlers()` helper. Call
  it from `Session.from_id(adopt=True)`, `Session.list(adopt=True)`, and `RemoteFunction.remote()`
  before dispatching async work.

This installs process-wide SIGINT/SIGTERM and atexit hooks on the thread that requests ownership,
  rather than only when a sandbox is constructed.

Add unit tests for `from_id(adopt=True)` and `RemoteFunction.remote()`.

- **cleanup**: Install atexit and signal handlers lazily on first owned sandbox
  ([`e515aff`](https://github.com/coreweave/cwsandbox-client/commit/e515afff7e10f9969ac04e84a057b970ec3ad090))

`import cwsandbox` no longer registers process-wide SIGINT/SIGTERM handlers. Cleanup hooks now
  activate the first time a standalone `Sandbox` is constructed or a `Session` owns or adopts a
  sandbox. Worker-thread imports no longer raise `ValueError`.

Fixes #136

### Chores

- **proto**: Regenerate stubs and map dns_name to https_hostname
  ([`7b2da11`](https://github.com/coreweave/cwsandbox-client/commit/7b2da11ec9e1d4cc0c124c022a01faaf3b7ff89f))

Vendors the latest v1 consumer stubs and remaps public EgressRule.dns_name onto the renamed wire
  field so create/echo keep working.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Testing

- **cleanup**: Add bounded fresh-process SIGTERM helper and deduplicate tests
  ([`3d8d065`](https://github.com/coreweave/cwsandbox-client/commit/3d8d0657326c90effd76676285f9c2dcb750716b))


## v1.14.3 (2026-09-18)

### Bug Fixes

- **sandbox**: Spill placement on resource ceiling rejections
  ([`61aadf2`](https://github.com/coreweave/cwsandbox-client/commit/61aadf219ca610af5aedc11672aa687acb69897e))

A CreateSandbox rejected with CWSANDBOX_RESOURCE_CEILING_EXCEEDED now counts as a spillable primary
  failure for placement_spillover. The ceiling is set by the policy the primary placement mode
  resolved against, not by the request, so the alternate mode's policy may accept the same spec.
  Every other INVALID_ARGUMENT reason stays terminal and still never spills.

- **sandbox**: Validate spillover rejection metadata
  ([`398482a`](https://github.com/coreweave/cwsandbox-client/commit/398482ae2fc1968498f1d42852198bea03d19474))

Require the error domain and transport status to agree with a spillover reason. Raw reason strings
  alone must not trigger an alternate create or reset an ambiguous create's request ID, which could
  duplicate a sandbox.

Cover resource-ceiling failures in both directions, field-level error details, strict placement, and
  request-ID reuse after failed attempts.


## v1.14.2 (2026-09-04)

### Bug Fixes

- Match from-file spillover errors and pin PREPARING wait
  ([#173](https://github.com/coreweave/cwsandbox-client/pull/173),
  [`239bb45`](https://github.com/coreweave/cwsandbox-client/commit/239bb45dda3b7641e044a465a7d6d844113eb8d1))

Non-strict placement_spillover on run_from_file now raises ValueError like templates, and wait() has
  a poll test so PREPARING cannot look ready.


## v1.14.1 (2026-09-04)

### Bug Fixes

- **sandbox**: Raise SandboxProtocolError for undecodable Get responses
  ([`a3898ae`](https://github.com/coreweave/cwsandbox-client/commit/a3898aebb6577d9f9c712990c98e82f069ceece0))

When a GetSandbox reply fails protobuf deserialization, grpc logs "Exception deserializing message!"
  and yields None instead of raising. The SDK passed that None into the sandbox view adapter, so
  wait/poll, get_status(), and from_id() surfaced an unrelated AttributeError ('NoneType' object has
  no attribute ...) and the real signal, that the response could not be decoded, was lost.

Reject a None response in the shared adapter with a new SandboxProtocolError that names the sandbox.
  The class sits outside the transient retry registry, so the poll loop treats it as fatal: a decode
  failure is not a blip that repeating the request would clear.

Fixes #145


## v1.14.0 (2026-09-04)

### Features

- Add Sandbox.run_from_file for Compose create
  ([#170](https://github.com/coreweave/cwsandbox-client/pull/170),
  [`02058b0`](https://github.com/coreweave/cwsandbox-client/commit/02058b0dce3bd1769d5efc27211dc1806d04bb8d))

* feat: add Sandbox.run_from_file for Compose create

Wire the live v1 CreateSandboxFromFile RPC so callers can start a sandbox from pull-only Compose
  YAML without a template overlay.

* test(e2e): cover Compose create with dependent services

Prove run_from_file reaches RUNNING and that Redis, the API, and the primary can talk over loopback
  after the health chain passes.

* docs(examples): load Compose from a sibling YAML file

Show run_from_file against a three-service Redis, API, and Ubuntu Compose file instead of inlined
  YAML.


## v1.13.0 (2026-09-04)


## v1.12.3 (2026-09-03)

### Bug Fixes

- **exec**: Retry transient direct failures
  ([#171](https://github.com/coreweave/cwsandbox-client/pull/171),
  [`2fb01dc`](https://github.com/coreweave/cwsandbox-client/commit/2fb01dc55792d793ea19ed78aa4ffd80814f9640))

- **sandbox**: Only retain TLS passthrough addresses while sandbox is CREATING or RUNNING
  ([`23bb665`](https://github.com/coreweave/cwsandbox-client/commit/23bb6657dcd9e5e70a5da0183ba04373d8776c78))

Clear cached TLS passthrough service addresses when the sandbox state is anything other than
  CREATING or RUNNING, including PAUSED and terminal states. Previously addresses were only cleared
  for TERMINATING/terminal states, so paused or unspecified states could leave stale addresses
  around.

- **sandbox**: Retain TLS passthrough addresses when Get omits them
  ([`2f3eb76`](https://github.com/coreweave/cwsandbox-client/commit/2f3eb7649fbb99582f37a49896aac4ca71df06fc))

- **sandbox**: Set endpoint auth when auth is not None
  ([`296c604`](https://github.com/coreweave/cwsandbox-client/commit/296c6048d56df7e222663901b365440a1bde886a))

### Code Style

- Reformat long strings in TLS passthrough endpoint and test
  ([`177f0c9`](https://github.com/coreweave/cwsandbox-client/commit/177f0c9b493a77ec55e1af855be6d3c66d2e5526))

- **tests**: Move TlsPassthroughEndpointStatus import into alphabetical order
  ([`05669d3`](https://github.com/coreweave/cwsandbox-client/commit/05669d3558820e693967d32984d507c0f7e0bad1))

### Features

- **sandbox**: Add TLS passthrough product endpoints
  ([`f6f405b`](https://github.com/coreweave/cwsandbox-client/commit/f6f405bb24d83b12d2de1255d4ad5eb9db196d35))

Create, Get, and list echo host:port on Sandbox.service_addresses as TlsPassthroughEndpointStatus.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Testing

- **e2e**: Fix runtime and file fallback checks
  ([`f3965ee`](https://github.com/coreweave/cwsandbox-client/commit/f3965eeacfc7095d132dffd26b2f50d058c3b91e))


## v1.12.2 (2026-09-02)

### Bug Fixes

- **sandbox**: Read known-size write fallback without waiting for stdin EOF
  ([#167](https://github.com/coreweave/cwsandbox-client/pull/167),
  [`e123536`](https://github.com/coreweave/cwsandbox-client/commit/e123536f0cc8fcab12adad163378b64860079bbd))

The exec-stream write fallback already knows the payload length. Waiting for EOF via cat hangs when
  kubelet drops CLOSE, and the runner then aborts with STDIN_CLOSE_GRACE_EXPIRED.


## v1.12.1 (2026-09-02)

### Bug Fixes

- **auth**: Redact SandboxDefaults credentials from repr
  ([#166](https://github.com/coreweave/cwsandbox-client/pull/166),
  [`c3ef162`](https://github.com/coreweave/cwsandbox-client/commit/c3ef162d2e69aeac1812c5bd386e9ac5383ed477))


## v1.12.0 (2026-09-02)

### Features

- Add multi-container support ([#159](https://github.com/coreweave/cwsandbox-client/pull/159),
  [`841b77b`](https://github.com/coreweave/cwsandbox-client/commit/841b77bed58688a2d304f81e16130fdf3f11ab3b))

* feat: add multi-container create and named targeting

Callers can pass more than one container on create, share volumes by mount, and name a container on
  exec, files, logs, and shell. Empty container still targets the primary.

* fix: keep remote functions single-container and tighten container validation

Session containers= defaults no longer leak into @session.function(). Reject string Container.args,
  check per-container secret env_var conflicts, and treat proto3 exit_code=0 as absent until the
  container is terminal.

* test: restore staticmethod on create-request helper

After stacking on the create-spec branch, the helper must not bind the test instance as a
  Sandbox.run() command argument.

* fix: echo observed containers without create-time name checks

Get/list/poll was reconstructing Container() and re-running reserved-name and working_dir
  validators, which can fail the whole list when the server echoes platform sidecars. Document that
  containers= replaces leftover single-container SandboxDefaults instead of merging them.


## v1.11.0 (2026-09-02)

### Features

- Expose create-spec fields and volume CRUD
  ([#164](https://github.com/coreweave/cwsandbox-client/pull/164),
  [`b25ced7`](https://github.com/coreweave/cwsandbox-client/commit/b25ced739334eac2b70f215c0a0410fbe9370ada))

* feat: expose create-spec fields and volume CRUD

CreateSandbox already accepted runtime class, in-guest security context, working dir, registered
  volumes, object-storage access, and full network rules. Sandbox.run() never sent them, so callers
  had to stuff protobuf by hand.

Wire those fields through run, session, and defaults, echo the matching status, and add
  VolumeService CRUD so registered volumes can be managed from this client.

* fix: thread volume auth and tighten create-spec checks

Volume CRUD now keeps explicit credentials, bounds readiness polls by the remaining wait, and treats
  delete NOT_FOUND after a lost success as done. Create-time DNS grants and object-storage buckets
  fail locally instead of at the Gateway.

* test: cover working_dir, scratch, and runtime_class live

Prove the new create-spec fields against a real Gateway: cwd, a writable scratch mount, and an
  explicit runtime_class pin echoed on the sandbox.

* fix: honor explicit zero timeout on volume instance methods

update, delete, and validate used `timeout_seconds or handle default`, so an explicit 0 was dropped.
  Match the rest of the client and keep 0.

* fix: treat zero volume timeout as unset

0 and None both mean no override. Use the handle timeout or the client default instead of sending a
  zero gRPC deadline.


## v1.10.0 (2026-09-01)

### Documentation

- **examples**: Add run_from_template example
  ([`c5c1322`](https://github.com/coreweave/cwsandbox-client/commit/c5c13225795ff50ab4922c84ecd9987f70b37235))

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>

- **examples**: Correct tag semantics in run_from_template
  ([`211c22f`](https://github.com/coreweave/cwsandbox-client/commit/211c22ff4d1057daa5b17e0ae9ff80c3fff21cb8))

Tags supplied via defaults are sent as a replace-on-presence override and replace the template's
  tags; they are not merged with them.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>

- **examples**: Make the first block a true zero-override create
  ([`0231e66`](https://github.com/coreweave/cwsandbox-client/commit/0231e661b3e48ee691c0d7ae6619bcbd10b4d192))

Tags ride in PartialSandboxSpec.tags, so supplying defaults with tags made the no-overrides claim
  false. The first block now passes only the template id; the tag-override demonstration moves to
  the container override block.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>

- **examples**: Make the no-override block image-agnostic
  ([`002649b`](https://github.com/coreweave/cwsandbox-client/commit/002649b84150e81cc9b4bc96341976baaf871386))

The inherited template's image is arbitrary, so the first block no longer execs (a distroless
  template image would fail on sh); it waits for RUNNING and prints status instead. Also drops the
  inherit unchanged phrasing, since tags are still sent as an override.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>

### Features

- **auth**: Add per-client auth strategies, enable W&B auth
  ([#160](https://github.com/coreweave/cwsandbox-client/pull/160),
  [`014dfe7`](https://github.com/coreweave/cwsandbox-client/commit/014dfe7fcd6d54226b7a0bde73ac31b30589f6c1))

* feat(auth): add per-client auth strategies

Authentication was process-global, preventing CoreWeave and W&B credentials from being isolated
  between clients.

Add explicit per-client strategies while preserving CoreWeave as the default and retaining the
  legacy global hook. W&B users can reuse SDK session and netrc credentials without making wandb
  required.

* build(deps): require wandb 0.29.0

Use the current W&B SDK release for native auth validation.

Exempt only wandb from uv's seven-day release delay so the lockfile remains reproducible without
  weakening the policy for other packages.

* fix(auth): forward W&B dedicated host

* docs(auth): document public auth parameters


## v1.9.0 (2026-09-01)

### Bug Fixes

- **client**: Harden direct connection fallback
  ([`684b9c7`](https://github.com/coreweave/cwsandbox-client/commit/684b9c7907a8fa6c712edde3386b3bc9b4301611))

- **client**: Refresh retiring direct connections
  ([`930f556`](https://github.com/coreweave/cwsandbox-client/commit/930f556351506c269b9f382a2f6d855210249f3f))

- **client**: Release direct log streams on resume
  ([`352f0a7`](https://github.com/coreweave/cwsandbox-client/commit/352f0a7ffa6f9691ef1c812589c6d6d2fba2ba0e))

Cancel and release each StreamLogs attempt before reconnecting so follow mode cannot retain idle
  direct leases across interruptions.

### Features

- **client**: Add direct sandbox data connections
  ([`f2b883e`](https://github.com/coreweave/cwsandbox-client/commit/f2b883e0a2ab9f8ec78250617679c895f6b6fc66))

### Testing

- **client**: Cover direct streaming file reads
  ([`6a69ae2`](https://github.com/coreweave/cwsandbox-client/commit/6a69ae2d625c56b42fcc3b4a8f286bc95d94cba4))


## v1.8.0 (2026-09-01)

### Features

- **sandbox**: Add HTTPS endpoint request timeout
  ([`b0d5c31`](https://github.com/coreweave/cwsandbox-client/commit/b0d5c31032309acfed33b8bbd68672c4d614e59f))


## v1.7.0 (2026-08-24)

### Features

- **sandbox**: Allow pull credentials on templates
  ([#157](https://github.com/coreweave/cwsandbox-client/pull/157),
  [`f8bc293`](https://github.com/coreweave/cwsandbox-client/commit/f8bc293d452b742d1709eed4c5d807334e693db7))

* feat(sandbox): allow pull credentials on templates

CreateSandboxFromTemplate now accepts image_pull_credentials on a container overlay. A
  credentials-only patch would replace the whole container and drop image and command, so the SDK
  still requires container_image — the same rule as other container-field overrides.

* test(sandbox): cover template pull credentials in e2e

Unit tests only proved the request shape. Add live create-from-template coverage for a credential
  stored on the template and one sent as a full container overlay, skipping when the
  private-registry fixture is not configured.

* test(sandbox): drop template pull-credential integration tests

Those tests created templates over gRPC, which this client does not own and which the sandbox API
  host does not serve.


## v1.6.0 (2026-08-21)

### Features

- Add DNS-name HTTPS egress grants on sandbox create
  ([#156](https://github.com/coreweave/cwsandbox-client/pull/156),
  [`e13b68e`](https://github.com/coreweave/cwsandbox-client/commit/e13b68e22f07e9a0a4f61ade293988c6a5fcbfe8))

* feat: add DNS-name HTTPS egress grants on sandbox create

Callers can declare exact or one-label wildcard hostnames at create so the sandbox can reach those
  names over HTTPS. Deny-all egress cannot be combined with a hostname list, and "*" is rejected
  because it is a policy ceiling.

* fix: enforce DNS-name grammar and skip unsatisfiable placement

Reject invalid hostnames on EgressRule instead of waiting for create. Keep last-echoed names after
  stop, and skip e2e when placement cannot satisfy a name grant.


## v1.5.0 (2026-08-19)

### Features

- **cli**: Add stop command ([#152](https://github.com/coreweave/cwsandbox-client/pull/152),
  [`9797ff9`](https://github.com/coreweave/cwsandbox-client/commit/9797ff921dbe0a0eadce5b7fb55bda02ba7a0151))


## v1.4.0 (2026-08-18)

### Features

- **cli**: Add snapshots command group
  ([#151](https://github.com/coreweave/cwsandbox-client/pull/151),
  [`b9e56dc`](https://github.com/coreweave/cwsandbox-client/commit/b9e56dc472b39b7aab64af14b8eb3499b7029d2e))


## v1.3.0 (2026-08-18)

### Features

- **cli**: Add files commands ([#150](https://github.com/coreweave/cwsandbox-client/pull/150),
  [`3555d79`](https://github.com/coreweave/cwsandbox-client/commit/3555d796bf9b1aae2ac67ceb843bd7b11758cbb3))


## v1.2.0 (2026-08-18)

### Features

- **cli**: Add delete command ([#148](https://github.com/coreweave/cwsandbox-client/pull/148),
  [`508301f`](https://github.com/coreweave/cwsandbox-client/commit/508301f33c964bbdd32bc342a7fd0df284a78529))


## v1.1.1 (2026-08-17)

### Bug Fixes

- Surface bad request field violations
  ([#131](https://github.com/coreweave/cwsandbox-client/pull/131),
  [`6de34af`](https://github.com/coreweave/cwsandbox-client/commit/6de34af50bd0c5104c3505c3100c70f4db48f116))


## v1.1.0 (2026-08-17)

### Documentation

- **agents**: Simplify public service example and remove HTTPS/OPEN from unsupported surfaces
  ([`0b8b463`](https://github.com/coreweave/cwsandbox-client/commit/0b8b46357f41a01d9ac5cf518fcf33971ef39f22))

### Features

- Add create-time HTTPS/OPEN endpoint support for public services
  ([`4f02240`](https://github.com/coreweave/cwsandbox-client/commit/4f02240311152b9e39a8001e7fbc191a19e02353))

Wire Endpoint(HTTPS, OPEN) on PUBLIC Service into create/template mapping. service_urls is
  assignment, not serving. Tests and AGENTS.md.


## v1.0.0 (2026-08-14)

### Features

- Graduate cwsandbox package version to 1.0.0
  ([#153](https://github.com/coreweave/cwsandbox-client/pull/153),
  [`bc74e37`](https://github.com/coreweave/cwsandbox-client/commit/bc74e377e488a7f53a8d8e1dfbcb7598b8647d66))

Enable major_on_zero so the v1 API cutover ships as a true major tag. 0.27.0 remains the interim 0.x
  publish of the same dialect.


## v0.28.0 (2026-08-14)

### Features

- **cli**: Add get command
  ([`44ab570`](https://github.com/coreweave/cwsandbox-client/commit/44ab570d57a0abcbd7776e20a12cdce209ff55f1))


## v0.27.0 (2026-08-14)

### Features

- Cut over public SDK to Sandbox v1 API (1.0.0)
  ([#146](https://github.com/coreweave/cwsandbox-client/pull/146),
  [`fab1fb0`](https://github.com/coreweave/cwsandbox-client/commit/fab1fb06f569af1bf6231181ad986491bce0252b))

* feat!: cut over public SDK to Sandbox v1 API (1.0.0b1)

Speak only coreweave.sandbox.v1 so consumers targeting the new control plane get a single dialect;
  freeze callers that still need v1beta2 on 0.26.x.

* test: close v1 coverage gaps and fix cutover typing

Restore skipped FSS/StreamExec unit coverage, lock CreateSandbox request shapes for new v1 knobs,
  and clear ruff/mypy failures blocking CI.

* fix: harden v1 create, template, stop, and log contracts

Address self-review blockers: sparse template overlays, mounted_files wiring, snapshot
  wait_for_ready, log resume codes, and scratch-volume name tracking for discovered sandboxes.

* chore: ship cutover as 1.0.0 (not 1.0.0b1)

* docs: align AGENTS, examples, and public docs with Sandbox v1

Rewrite discovery/list/network/FSS guidance for the 1.0 cutover, fix runnable examples, expose
  service_urls, and keep deferred admin surfaces documented as unsupported (no hybrid dialect).

* feat: add placement_spillover for create-time mode fallback

Retry CreateSandbox once on the alternate placement mode when the primary fails with a spillable
  capacity or placement-constraint reason.

* style: format _sandbox.py for ruff check

* feat!: remove hollow beta profile and network echo attrs

Drop always-empty profile_id, service_address, and applied_* modes so callers use service_urls and
  placement instead of dead beta fields.

* fix: address v1 cutover review findings against live API

Refresh service_urls on Get/poll, restore placement state after failed spillover, harden
  stop/template/log-resume seams, and tighten e2e so capability gaps skip instead of masking
  contract breaks.

* style: apply ruff format to review-feedback changes

* chore: retrigger CI after ruff format fix

* fix: populate resource_gpu from v1 status echo

The public GPU confirmation property stayed None after create/Get because the v1 echo path mapped
  only cpu and memory.

* fix: deliver stream_logs errors when the output queue is full

A terminal log-stream error was dropped on QueueFull, so a slow reader could hang after draining the
  last line. Use the same guaranteed put as read_file streaming.

* test: cover stream_logs hang when the output queue is full

Public StreamReader and e2e paths now assert a terminal error raises instead of blocking after a
  slow reader fills the queue.

* style: ruff format stream_logs queue-full tests

* test: raise large-file sandbox memory and lifetime

The 20 MiB exec-stream fallback OOMs on the shared 256Mi fixture, and both large-file tests overrun
  the 60s default lifetime.

* test: drop ill-posed stream_logs queue-full e2e

A forced channel close on an idle follow stream is not a terminal error, so the test timed out
  against production. Unit tests already cover the QueueFull delivery path.

* fix: align v1 stop, logs, and spillover contracts with review

Keep the spilled create request id on ambiguous attempt-2 errors, and make snapshot/stop/log-resume
  request shapes match what the gateway accepts.

* fix: type the snapshot-wait retry so mypy can check it

The archive-wait retry used an untyped lambda; CI's mypy check rejected it. Use a nested coroutine
  with an explicit return type.

* fix: honor review contracts for spillover, stop, logs, and templates

Spill when the primary mode cannot place a request, keep the spilled create id on ambiguous
  failures, and fail snapshot-on-stop instead of succeeding with no archive.


## v0.26.2 (2026-08-13)

### Bug Fixes

- Send init-only request stream in read_file_streaming
  ([`9c34a02`](https://github.com/coreweave/cwsandbox-client/commit/9c34a0279e8991ee171ac6bbff46c8b13d742946))

read_file_streaming sent a stdin-close frame immediately after the init frame. The streamed read
  command never consumes stdin, and the early close could race server-side stream setup,
  intermittently ending the transfer with exit status 137 after the first chunk.

Send only the init frame; the request stream half-closes when the generator returns, matching the
  stdin-less exec path. Add a regression test asserting the request stream carries exactly the init
  frame.


## v0.26.1 (2026-07-31)

### Bug Fixes

- Surface sandbox exit code via proto3 optional exit_code presence
  ([`90947c5`](https://github.com/coreweave/cwsandbox-client/commit/90947c58bbd6bf1df2f80d8c8669e727f5b7cf2c))

sandbox.returncode was always None: the old guard read a returncode attribute that never existed on
  GetSandboxResponse, and mock-based tests hid the field-name drift. The backend now serves the
  main-process exit code as `optional int32 exit_code = 13` (aviato #1490, BSR commit 033ca7a80802).

- Re-vendor proto stubs from buf.build at the new pins (picks up exit_code plus upstream
  volume/streaming proto changes). - _apply_sandbox_info reads the code via HasField("exit_code")
  presence for COMPLETED sandboxes observed by polling: 0 is meaningful and "not reported" is a real
  state (older gateways, gateway-initiated stops, containers that never ran), with a getattr
  fallback for stand-ins lacking presence tracking. - Bounded grace re-poll
  (EXIT_CODE_GRACE_POLLS=2) when a poll observes COMPLETED without a code: the runner flushes exit
  codes on a batched report (~5s cadence), so re-poll briefly before latching the terminal state,
  which freezes returncode. The re-poll is strictly best-effort: skipped for client-initiated stops
  and once a terminal state latches concurrently; a failed bonus poll returns the in-hand terminal
  response; each bonus poll is a single unretried Get on a short timeout, never the primary poll's
  retry envelope; and a waiter whose deadline expires mid-grace latches the in-hand terminal
  response instead of raising a spurious SandboxTimeoutError. - Tests: real-proto presence coverage
  (TestApplySandboxInfoRealProto) so field renames fail loudly; grace re-poll coverage incl.
  failure, status-flip, stop-path guards, and deadline-during-grace on both wait paths; mock helpers
  primed with per-status presence semantics.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>

### Continuous Integration

- Guard docstrings against typography that breaks docs generation
  ([`3e0c382`](https://github.com/coreweave/cwsandbox-client/commit/3e0c3820110eba10496ee853022d1853e42c8d45))

Add an AST-based guard that flags em dashes, en dashes, smart quotes, and ellipsis in docstrings
  under src/ (including PEP 257 attribute docstrings), skipping the generated _proto stubs. Wire it
  into a new PR workflow and the mise check aggregate so future docstrings stay clean.

### Documentation

- Remove em dashes from public docstrings
  ([`3bf2f60`](https://github.com/coreweave/cwsandbox-client/commit/3bf2f600d34e79d34767e2bb2c5d6b828a6f2baa))

The public docstrings are the source for an auto-generated API reference whose build rejects em
  dashes. Replace them with hyphens or colons. Scope is docstrings only; comment em dashes are left
  unchanged.


## v0.26.0 (2026-06-11)

### Bug Fixes

- **fss**: Harden snapshot lifecycle, retries, and error mapping
  ([`d80e6cc`](https://github.com/coreweave/cwsandbox-client/commit/d80e6cced342d627540cb25142f3970844b4a60c))

- snapshot() waits for RUNNING before archiving, matching exec/read_file/write_file -
  create-snapshot sets max_timeout_seconds when wait_for_ready (mirrors snapshot-on-stop) - bare
  gRPC NOT_FOUND on a snapshot op maps to SnapshotNotFoundError when a snapshot ID is in context -
  delete_snapshot treats NOT_FOUND on a retry as success (a committed delete whose response was
  lost) - list_snapshots retry restarts pagination from page 1 instead of resuming at the last
  page_token - doc/comment fixes (FileSystemSnapshot return type, keyword-only bucket-config args)
  and regression tests for each

- **fss**: Raise on incompatible snapshot-on-stop coalescing
  ([`ae4be3e`](https://github.com/coreweave/cwsandbox-client/commit/ae4be3e7c12dc561a86c2a7de8d1bb799a995e8b))

stop() coalesces concurrent callers onto a single shared _stop_task (first-caller-wins), discarding
  later callers' parameters. A stop(snapshot_on_stop=True) caller that joined an in-flight plain
  stop — or a sandbox already stopping/stopped — silently inherited "no snapshot": the sandbox was
  torn down with no archive, file_system snapshot_id stayed None, and .result() returned success.
  Silent data loss.

Detect the incompatible join under _stop_lock and raise the new SnapshotOnStopConflictError instead
  of coalescing. Coalescing is kept for every compatible case (plain joining plain, plain joining
  snapshot, snapshot joining snapshot, user-stop joining a server-initiated drain), preserving the
  idempotent-teardown contract the context manager and cleanup handlers rely on. Mirrors the
  backend's FailedPrecondition for a snapshot-on-stop that arrives after the sandbox has begun
  terminating.

Cases that now raise when snapshot_on_stop=True: a plain stop already in flight; a TERMINATING drain
  with no owned stop task (no snapshot RPC will be sent); already terminal with no snapshot
  captured. Already-terminal with a snapshot already captured stays a convergent no-op, and a
  never-started sandbox stays on the normal no-op path (no mount to archive).

Addresses PR #137 review finding #1.

- **fss**: Size snapshot-on-stop client deadline to cover the grace phase
  ([`430a1b3`](https://github.com/coreweave/cwsandbox-client/commit/430a1b3bbe7518cad905042f12e0829f18ea6996))

The backend runs a snapshot-on-stop in two sequential phases: it archives the mount (bounded by
  max_timeout_seconds) and THEN deletes the pod (bounded by graceful_shutdown_seconds). The client
  deadline was hard-set to the archive budget alone (DEFAULT_FSS_STOP_TIMEOUT_SECONDS + 5s ≈ 605s),
  ignoring the additive pod-delete grace — so a healthy stop whose archive runs long plus a real
  grace could exceed the client deadline and surface a spurious DEADLINE_EXCEEDED. The old 5s buffer
  was also smaller than the backend's ~30s gateway request slack, so a near-budget archive alone
  could trip it.

Decouple the proto field from the client deadline: - proto max_timeout_seconds stays
  DEFAULT_FSS_STOP_TIMEOUT_SECONDS (600, the archive budget; the backend defaults to this and does
  not cap it). - client deadline = archive budget + effective grace + slack, where effective grace
  substitutes the backend's 30s default when 0 is sent (sending 0 does not mean "no grace"), and
  slack (~35s) covers the backend's ~30s gateway request slack plus network round-trip. This keeps
  the client deadline ~5s past the backend's worst-case wall-clock at every grace value.

Adds DEFAULT_FSS_STOP_GRACE_FALLBACK_SECONDS and DEFAULT_FSS_STOP_CLIENT_SLACK_SECONDS (named +
  commented) and documents the grace semantics on stop(). No client-side graceful>300 validation;
  the backend rejects it.

Backend behavior confirmed against coreweave/aviato: 600s is a default, not a cap; the only hard cap
  is graceful_shutdown_seconds <= 300.

Addresses PR #137 review finding #7.

- **fss**: Stop retrying the client deadline on a wait-for-ready snapshot
  ([`c7b64d0`](https://github.com/coreweave/cwsandbox-client/commit/c7b64d099ad6cb96eff32135ded899d9a0cea2e3))

snapshot(wait_for_ready=True) uses a ~605s client deadline (just past the 600s server-side wait
  bound) and wraps the create in _retry_transient_rpc (30s inter-attempt budget). A client
  DEADLINE_EXCEEDED maps to SandboxRequestTimeoutError, which is retryable, and the loop bounds only
  the gap between attempts — not attempt duration — so a wedged backend that blows past its own
  wait-timeout triggers a second full ~605s attempt: ~1210s wall-clock vs the ~605s the ceiling
  implies.

A client deadline on a wait-for-ready create is the ceiling being hit, not a transient blip (that's
  UNAVAILABLE / RESOURCE_EXHAUSTED / throttle, which still retry). Treat it as terminal: add an
  optional non_retryable override to _retry_transient_rpc and pass SandboxRequestTimeoutError on the
  create call. The wait now ends at ~605s, and the surfaced error is unchanged
  (SandboxRequestTimeoutError — the snapshot may still finish server-side; poll get_snapshot()).
  Scoped to snapshot(); the stop path has no retry loop.

Addresses PR #137 review finding #8.

### Features

- **fss**: Add file-system snapshot support
  ([`83f60ca`](https://github.com/coreweave/cwsandbox-client/commit/83f60ca4b73b1434ab670e3dd82caa6ad4c9e537))

Wire the backend file-system snapshot (FSS) feature into the SDK.

- FileSystemSnapshotOptions mount config on run()/Session.sandbox()/ @session.function() and
  SandboxDefaults (mount_path, size, restore via file_system_snapshot_id) - snapshot() captures a
  mid-life snapshot and returns the new ID; stop(snapshot_on_stop=True) snapshots on shutdown and
  exposes the ID via the file_system_snapshot_id property - management classmethods: get_snapshot,
  list_snapshots, delete_snapshot, get_snapshot_bucket_config, set_snapshot_bucket_config -
  FileSystemSnapshot record plus status/trigger/bucket enums and the FileSystemSnapshotBucketConfig
  type - SandboxSnapshotError hierarchy mapped from CWSANDBOX_FSS_* reasons - bounded client-side
  transient retry for the FSS RPCs, reusing the poll loop's retry classification and AIP-193
  backoff; create auto-generates an idempotency key so a retried create dedups - vendored gateway
  proto stubs regenerated for the FSS messages and RPCs - unit and integration tests, an example,
  and docs


## v0.25.0 (2026-06-09)

### Bug Fixes

- **files**: Address review feedback on large-file handling
  ([`9396d21`](https://github.com/coreweave/cwsandbox-client/commit/9396d21a7801c7029d275fcd9c722d06a33c61b3))

Resolves the review on PR #133. Eight findings from @djenriquez, by severity:

Blockers:

- Truncation false-positive (read_file auto-fallback). _verify_no_truncation statted the file
  *after* the read, so a file appended to between cat's EOF and the stat made `expected` exceed what
  was legitimately delivered and raised a spurious truncation error — on the default read_file()
  32–256 MiB fallback, where in prod this check is the only truncation defense and the false
  positive sits on the critical path (e.g. read_file('/var/log/app.log') on a live log). Now the
  file's size is captured *before* the read: the read_file fallback feeds the server-reported
  pre-read size straight in (no extra stat round-trip), and read_file_streaming stats once up front.
  A concurrent append only grows the delivered count, so it can no longer look like a short read.
  The inverted docstring justification is corrected.

- stat timeout overshoot. The stat used the original caller budget, so a 600s read that spent 599s
  streaming could spend up to 10s more on the stat and blow past the deadline (the comment/docstring
  claimed otherwise). The streaming read now tracks an absolute monotonic deadline at op start; the
  pre-read stat draws from the *remaining* budget capped at STAT_INTEGRITY_TIMEOUT_SECONDS, and the
  read gets what's left.

- Sync iterable on the event loop. _write_file_streaming_async consumed a sync iterable by calling
  next() directly on the shared background loop, so a blocking source (file handle, NFS/FUSE read,
  network generator) stalled every other operation on that loop. Each next() (and chunk coercion)
  now runs in the default executor via a small async generator; the iterator advances one step per
  consumed item, so no prefetch buffer or hand-off race is needed and the downstream exec stdin
  queue still provides backpressure. The TypeError contract for bad chunks is preserved (raised in
  the worker, re-raised unchanged).

- Observed cap not clamped. _record_observed_cap cached the server cap with no upper bound and the
  old frame-safe limit had been deleted, so a cluster reporting a cap near/above the 100 MiB gRPC
  frame ceiling would route a sub-cap payload to the unary path and hit a frame-size reject.
  Restored MAX_FILE_UNARY_BYTES (channel limit − 1 MiB framing headroom) and clamp the effective cap
  to it in _file_op_cap; anything above streams instead.

Reason split:

- CWSANDBOX_FILE_TOO_LARGE covered two opposite conditions — a size-policy refusal (no data lost,
  switch to streaming) and a post-hoc short read (data lost, already streaming, "use
  read_file_streaming" is a no-op). Split the truncation case into its own CWSANDBOX_FILE_TRUNCATED
  reason while it is still unreleased (free now, breaking later).

Reviewer questions, resolved:

- STREAM_BACKPRESSURE no longer rides on .reason (the AIP-193 namespace). It now has its own
  .stream_code attribute on SandboxStreamBackpressureError; .reason is None there. The class remains
  the discriminator and existing `except SandboxExecutionError` handlers are unaffected.

- The streaming-read integrity check is gated by size band (TRUNCATION_CHECK_MIN_BYTES): silent
  truncation is a large-payload phenomenon, so below the band the pre-read stat is skipped entirely.
  The read_file fallback pays no stat at all (it reuses the server-reported size).

Docs:

- read_file's docstring no longer over-promises that all >256 MiB reads are refused: when the
  backend signals via resource exhaustion rather than a sized CWSANDBOX_FILE_TOO_LARGE the client
  can't know the remote size, so a very large file can still be buffered — callers are pointed at
  read_file_streaming. (The uncapped-buffer OOM on that branch is pre-existing and tracked
  separately.)

ruff + mypy clean; full unit suite green (1171 tests, +9 new covering the pre-read baseline,
  growing-file no-false-positive, frame-safe clamp, sync-iter executor offload, remaining-budget
  stat timeout, band gating, and stream_code).

### Chores

- Add djenriquez and brandonrjacobs as codeowners
  ([`ae523d5`](https://github.com/coreweave/cwsandbox-client/commit/ae523d5e571b36f272a25841885267f3a1bfff23))

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

### Documentation

- Add large-file streaming example
  ([`3b01836`](https://github.com/coreweave/cwsandbox-client/commit/3b01836dcc561ac9568ea3dcf6ca781388b3f68c))

Adds examples/large_file_streaming.py demonstrating how to stream large files without tripping
  backpressure, and registers it in examples/README.md.

The example shows: - the fast-drain read loop (read_file_streaming into a local file with only the
  write inline) that keeps up with the producer; - the slow-inline-work anti-pattern that overruns
  the buffer and raises SandboxStreamBackpressureError, clearly labeled as what NOT to do; -
  catching that error and recovering with the fast-drain pattern (it is not retryable as-is — the
  read pace must be fixed, or the work chunked, first).

- Keep streaming guidance free of internal implementation detail
  ([`23036ef`](https://github.com/coreweave/cwsandbox-client/commit/23036ef03c1141490b52f4c4862581b070d60463))

Scrub the user-facing read_file_streaming docstring and the large-file streaming example of
  implementation wording that doesn't belong in the public SDK surface: drop the internal queue-size
  constant name and "server frame size" mechanics, and reword "the stream's buffer fills and the
  server ends it" to describe the observable behavior (output produced faster than it's read; the
  stream is ended early). The actionable guidance — keep the read loop tight, move slow work off it,
  memory grows with how far behind you fall — is retained.

No behavior change; docstring/comment wording only.

### Features

- Surface truncated exec output as a typed error
  ([`8c910cf`](https://github.com/coreweave/cwsandbox-client/commit/8c910cfce14219ca4c08d9f4cb9ab9d3b04c26d1))

When a command runs to completion but some of its output is lost in transit, the server now ends the
  stream with a STREAM_TRUNCATED error instead of returning partial output alongside a success exit
  code. Map it to a new typed SandboxStreamTruncatedError (a SandboxExecutionError subclass)
  carrying the code on .stream_code, with guidance: for large output write to a file and retrieve it
  rather than streaming over stdout, and re-run only if the command is idempotent. No automatic
  retry — re-running streams over the same path and may truncate again, and may have side effects.

Mirrors the existing SandboxStreamBackpressureError handling; unknown codes still surface as a
  generic SandboxExecutionError.

- Typed file-too-large handling and streaming file APIs
  ([`6abd8ff`](https://github.com/coreweave/cwsandbox-client/commit/6abd8ffca1619903006d564646ce6bf2dda64763))

Large file operations previously failed with a generic SandboxError when the payload exceeded the
  backend's per-file size cap, with no typed signal and no working path for files in the 32-256 MiB
  range. This adds typed errors, a transparent streaming fallback for mid-size files, and dedicated
  streaming APIs for very large files — all without changing the behavior of small-file ops.

Behavior by payload size (read_file / write_file):

<= ~32 MiB unary call (unchanged) ~32-256 MiB transparently fall back to a streaming exec transfer;
  the first fallback per Sandbox logs once at INFO naming the explicit streaming method as the
  deterministic path > ~256 MiB refused with a typed SandboxFileError(CWSANDBOX_FILE_TOO_LARGE)
  pointing at the streaming APIs

New public surface:

- CWSANDBOX_FILE_TOO_LARGE error reason, surfaced as SandboxFileError with .filepath, .reason, and
  structured .metadata (size_bytes, max_size_bytes, operation). The metadata["operation"] value is
  the public method name (read_file / write_file / read_file_streaming) — never an internal RPC name
  — so callers can branch on it as a stable contract. - read_file_streaming(filepath) ->
  StreamReader[bytes] for chunked consumption of large files without buffering the whole payload. -
  write_file_streaming(filepath, source) accepting bytes, a sync Iterable[bytes], or an
  AsyncIterable[bytes], piped through the streaming exec channel without materializing the payload.
  Non-bytes-like chunks raise TypeError rather than being silently NUL-padded via bytes(int). -
  SandboxStreamBackpressureError (a SandboxExecutionError subclass): raised when output is produced
  faster than the consumer reads it and the stream is ended early. read_file, write_file, and the
  explicit *_streaming methods all surface this same typed error for this condition; it is never
  remasked into a generic SandboxFileError. carries reason == "STREAM_BACKPRESSURE".

Integrity and safety:

- After a streaming read, a shared post-read check (_verify_no_truncation) stats the file size and
  raises CWSANDBOX_FILE_TOO_LARGE if fewer bytes were delivered than the file holds, so a backend
  that silently truncates the channel cannot cause a partial read to be consumed as a complete file.
  The check skips when the file stats as size 0 (procfs/sysfs pseudo-files legitimately report 0)
  and only flags a short read (delivered < expected), so a concurrent append is not mistaken for
  truncation. The stat uses a short dedicated timeout so it cannot double the request's wall-clock
  budget on a slow channel. - read_file_streaming delivers a terminal error to the consumer with
  guaranteed delivery even when its bounded output queue is full, so a slow reader that triggers
  backpressure surfaces the error instead of hanging on an empty queue.

read_file / write_file docstrings document the size bands and the exceptions they can now raise.
  Backend coordination: the > cap refusal and the STREAM_BACKPRESSURE code depend on server-side
  behavior (coreweave/aviato#1172); the SDK degrades safely when the server does not send them.

### Refactoring

- Trim verbose/internal wording from user-facing messages
  ([`293ec57`](https://github.com/coreweave/cwsandbox-client/commit/293ec571ec6fb0c240eef82a2778cad4fa3db5d8))

Two runtime strings users see were wordy and named internal mechanisms:

- The mid-size fallback INFO log said "exceeded the unary file cap ... routing through streaming
  exec"; reworded to "is being streamed; prefer X() for large files" — same guidance, no internal
  mechanism names. - The truncation SandboxFileError message was tightened to "was truncated: got N
  of M bytes. Use read_file_streaming ... or read the file in smaller parts."

No behavior or API change; message text only. Full unit suite green.


## v0.24.0 (2026-05-26)

### Bug Fixes

- **logs**: Address inline review feedback on log-stream resume
  ([`20aa890`](https://github.com/coreweave/cwsandbox-client/commit/20aa8906964e3cd661ccf599dcbedcad2e322642))

Addresses the 5 inline review comments on PR #130 commit f05cf05.

1. tail_lines / since_time were re-emitted on every fresh-fallback re-init. A caller running
  `stream_logs(follow=True, tail_lines=100)` would see the last-100 window replayed on every
  SESSION_NOT_FOUND / REPLAY_GAP / RUNNER_* fallback, contradicting the in-code docstring that says
  fresh fallback "restarts from the current head with no replay of older bytes." Introduces an
  `is_first_attempt` flag threaded into the request_generator. tail_lines / since_time go on the
  first attempt only; timestamps (formatting flag, not replay window) persists across attempts.

2. The first transport error was never retried because the resume gate required `session_id` to be
  populated, which only happens after the first frame arrives. A flaky gateway connection at the
  opening edge of the tail therefore surfaced fatally. Drops the `session_id` guard; the outer
  `attempt < MAX_ATTEMPTS` is the only budget. When `session_id` is empty, the next attempt's
  request_generator falls into the empty-resume_id branch — a bounded fresh-init retry, which is the
  right behavior at the opening edge.

3. Exceptions raised inside the retry block were silently swallowed: the outer `finally`
  unconditionally enqueued the EOF sentinel before the outer `except` enqueued the exception.
  StreamReader stops iteration on the first None, so the exception was never surfaced to the
  consumer. Tracks `inner_exit_clean` and emits the sentinel only on the success path; on the
  failure path the outer `except` is the only thing that touches the queue.

4. `stub` was acquired once outside the retry loop and reused on every retry attempt. gRPC aio
  handles subchannel reconnect transparently in the common case, but if anything tears the channel
  down between attempts (the integration test forcibly closes it; `stop()` invalidates it during
  shutdown), the retry path silently calls `StreamLogs` on a dead stub. Moves the `channel`/`stub`
  acquisition inside the attempt loop; `_get_or_create_streaming_channel` returns the cached channel
  when it is still healthy, so this is free in the common case.

5. `_is_resumable_transport_error` dispatches on raw `grpc.StatusCode` only and skips the AIP-193
  reason metadata path that `_translate_rpc_error` consults. Not a live bug today (the backend does
  not attach `CWSANDBOX_*` reasons to streaming errors), but a forward-compat hazard worth
  documenting. Adds an inline note explaining the intentional divergence and what would need to
  change if the backend evolves to attach AIP-193 reasons to streaming errors.

Tests:

- TestStreamLogsReplayFiltersFirstAttemptOnly: asserts that `tail_lines` and `since_time` are only
  on the first attempt's init, that `timestamps` persists across attempts. -
  TestStreamLogsRetryFirstFrameTransportError: asserts that a transport error before the first frame
  triggers a fresh-init retry with empty resume fields. - TestStreamLogsExceptionOrderingAtEnd:
  asserts that an exception in per-attempt setup arrives at the queue without a preceding EOF
  sentinel. - TestStreamLogsStubReacquiredPerAttempt: asserts that
  `_get_or_create_streaming_channel` is called once per attempt via a counting channel factory.

Test plan: - mise run check (lint, format, mypy, 1134 unit tests, +6 new) — clean - mise run
  test:e2e against staging — 113 passed, 2 skipped (env-gated)

- **logs**: Align stream_logs resume with documented wire contract
  ([`f05cf05`](https://github.com/coreweave/cwsandbox-client/commit/f05cf05894c33cb6abe3e27d934dcac63169e9c9))

Address review feedback on PR #130. Brings the in-band error dispatcher in line with the wire
  contract documented in streaming_pb2.pyi (LogStreamError.code), preserves the gRPC cause on resume
  exhaustion, fixes a partial-line corruption bug on fresh-init fallback, and adds deterministic
  unit coverage for the resume state machine.

Wire-contract handling (src/cwsandbox/_sandbox.py):

- REPLAY_GAP: previously `continue`d the inner loop, which silently terminated the stream because
  the collector had already enqueued its end-of-iteration sentinel. Now triggers a fresh re-init
  from the current head, matching the .pyi prescription. - RUNNER_UNAVAILABLE / RUNNER_DRAINING:
  previously fell through to fatal SandboxError. Now route through the fresh re-init path, since the
  wire contract documents both as transient ("logs moved"). - INVALID_RESUME_OFFSET: previously fell
  back to fresh init. Now surfaces as a terminal SandboxError without retry — retrying with the same
  state would loop on a corrupt echoed offset. - SESSION_NOT_FOUND: unchanged (already routed to
  fresh init). - Consolidates fresh-reinit codes into a single _STREAMING_FRESH_REINIT_CODES set, so
  future wire-contract additions land in one place. - Drops the `attempt+1 < MAX_ATTEMPTS` gate from
  the resume / fresh branches: the outer `while attempt < MAX_ATTEMPTS` is now the only budget, so
  the synthesized SandboxUnavailableError on exhaustion is the single place that translates "budget
  spent" to a user-visible error.

Other fixes:

- Partial-line buffer was preserved across the fresh-init fallback, which could splice unrelated
  bytes into a stale partial line (e.g. "hello wor" + later "baz qux\n" emitted as "hello worbaz
  qux\n"). The buffer is now cleared on every fresh fallback path. - Resume-exhaustion previously
  synthesized SandboxUnavailableError with no __cause__. Now chains the underlying AioRpcError so
  the gRPC status code is reachable post-mortem, matching the `raise X from rpc_error` convention
  used elsewhere in the module. Also chains __cause__ on the translated-error path so behavior is
  uniform across resume and non-resume failure routes. - Removes grpc.StatusCode.CANCELLED from the
  resumable transport status set. CANCELLED is overwhelmingly a teardown signal (sandbox.stop(),
  call.cancel() in shutdown) and retrying it just burns the resume budget on a session that is being
  torn down on purpose. - Replaces a stale comment on the `complete` branch that described a drain
  step the code did not implement.

Tests (tests/unit/cwsandbox/test_sandbox.py, +410 lines):

- New TestStreamLogsResumeStateMachine drives _stream_logs_async end- to-end against a programmable
  stub that yields real protobuf messages and patches asyncio.sleep so backoff is instant. Covers:
  resume after transport error, fresh after SESSION_NOT_FOUND, REPLAY_GAP and RUNNER_UNAVAILABLE →
  fresh, INVALID_RESUME_OFFSET → terminal, exhaustion → SandboxUnavailableError with cause chain,
  and the partial-line buffer clear on fresh fallback. - New
  TestStreamLogsResumeTransportClassification covers the CANCELLED exclusion and UNKNOWN inclusion.
  - New TestStreamLogsInitWireShape asserts the SDK actually populates resume_session_id /
  resume_offset on the wire when resuming, and omits them on a fresh init. Supersedes the prior
  protoc round-trip tests, which were tautological — protobuf already guarantees field
  round-tripping; what matters is that the SDK populates the right fields at the right time.

Integration test (tests/integration/cwsandbox/test_sandbox.py):

- Hardens test_stream_logs_reconnects_after_transient_disconnect so the post-disconnect assertion
  cannot be satisfied purely from buffered items in the reader's queue. Requires counter values
  strictly greater than first_batch[-1] + 5 — within the 30s post-disconnect deadline the live tail
  will always advance past this threshold, but a reader paused with several seconds of backlog
  cannot. Defers deterministic state-machine assertions to the unit tests above.

Test plan: - mise run check (lint, format, mypy, 1128 unit tests) — clean - mise run test:e2e
  against staging — 113 passed, 2 skipped (env-gated)

### Chores

- Update CODEOWNERS to Applied Aviato
  ([`ef17a1a`](https://github.com/coreweave/cwsandbox-client/commit/ef17a1a4d412dc362f5d56317c07cd172f334d92))

- **proto**: Regenerate streaming stubs with resume fields
  ([`3ff826b`](https://github.com/coreweave/cwsandbox-client/commit/3ff826b0876d1ac2c3e8e33450a1cc8e0782f472))

Pulls in the new wire fields on the streaming protocol: - LogStreamData.session_id,
  LogStreamData.offset (cumulative byte count) - LogStreamInit.resume_session_id,
  LogStreamInit.resume_offset - ExecStreamInit.resume_session_id - StreamingExecReady.session_id

Generated at protobuf 5.26.1 to keep the no-runtime-version-check policy documented in
  scripts/update-protos.sh.

### Documentation

- Flush stdout in async TerminalSession example
  ([`fa7f9ae`](https://github.com/coreweave/cwsandbox-client/commit/fa7f9aee9b299a3a37196b2b68be559fef094518))

### Features

- **logs**: Auto-resume stream_logs across transient disconnects
  ([`d307da3`](https://github.com/coreweave/cwsandbox-client/commit/d307da31401a7195699bf767f65a4c5f6cb578d1))

stream_logs(follow=True) now captures session_id and the cumulative byte offset from each
  LogStreamData frame and, on a transient transport error (UNAVAILABLE / CANCELLED / INTERNAL /
  UNKNOWN), reconnects with resume_session_id + resume_offset so the live tail continues without the
  caller seeing the disconnect.

Server replies of SESSION_NOT_FOUND or INVALID_RESUME_OFFSET drop the resume state and fall back to
  a fresh init; REPLAY_GAP is treated as a non-fatal warning. Servers that don't speak the resume
  wire protocol emit session_id="" and the resume branch is never entered, so behavior is unchanged
  against older backends.

Three new e2e tests cover the wire shape (session_id + cumulative offset), the in-band
  SESSION_NOT_FOUND reject contract for unknown resume tokens, and end-to-end recovery across a
  forced disconnect. Eight unit tests cover the transport-error classifier and the wire field
  accessors.

Also fixes three latent _sandbox_id closure-narrowing issues that the stricter regenerated proto
  stubs surfaced.


## v0.23.3 (2026-05-21)

### Bug Fixes

- Add file operation exec fallback
  ([`108f860`](https://github.com/coreweave/cwsandbox-client/commit/108f860ea01b0eb2d3cbb2120ecaeea8b65c84aa))


## v0.23.2 (2026-05-20)

### Bug Fixes

- Reject bare string sandbox tags ([#126](https://github.com/coreweave/cwsandbox-client/pull/126),
  [`90a1a9d`](https://github.com/coreweave/cwsandbox-client/commit/90a1a9d0683cb7143f52b59f5168a86a7c3d74d0))


## v0.23.1 (2026-05-20)

### Bug Fixes

- Raise gRPC message limit
  ([`152bc7d`](https://github.com/coreweave/cwsandbox-client/commit/152bc7dd62bb911fca97985b5bf542437d97eb61))


## v0.23.0 (2026-05-08)

### Documentation

- Clarify mounted_files are read-only at runtime
  ([`d0b6895`](https://github.com/coreweave/cwsandbox-client/commit/d0b68955a75347189805cf7f2c1f867b4e6c3caf))

Update docstrings across Sandbox.run(), Session.sandbox(), and @session.function() to document that
  mounted files are read-only and suggest using write_file() for writable files.

https://claude.ai/code/session_01BrtogWK3Y6KWdcLNsKxxJV

### Features

- Remove pickle serialization from remote functions
  ([`12056f3`](https://github.com/coreweave/cwsandbox-client/commit/12056f3b8efaed7f1beb723ee318e98e60c7839a))

BREAKING CHANGE: `Serialization`, `FunctionSerializationError`, and the `serialization=` keyword
  argument on `Session.function()` and `RemoteFunction` are removed. JSON is the only serialization
  mode for remote functions; arguments, closures, captured globals, and return values must be
  JSON-serializable.

### Breaking Changes

- `serialization`, `FunctionSerializationError`, and the `serialization=` keyword argument on
  `Session.function()` and `RemoteFunction` are removed. JSON is the only serialization mode for
  remote functions; arguments, closures, captured globals, and return values must be
  JSON-serializable.


## v0.22.0 (2026-04-29)

### Features

- Add poll retry budget and RPC timeout configuration
  ([`db6c818`](https://github.com/coreweave/cwsandbox-client/commit/db6c818c48ce6a5fe4f95a39988ee0423f5aa21d))

Plumbing for the upcoming retry wrapper. Two SandboxDefaults fields:

- poll_retry_budget_seconds (30s): wall-clock retry budget. Separate from request_timeout_seconds
  because one is cumulative across attempts, the other is per-call. - poll_rpc_timeout_seconds
  (15s): per-call poll Get deadline so a wedged poll fails fast instead of riding the broader
  request timeout.

_validate_poll_config rejects NaN/inf/negative at every construction site; NaN would silently defeat
  the wall-clock deadline check once the retry loop lands.

- Add retryable/fatal exception subclasses for poll translation
  ([`720db5f`](https://github.com/coreweave/cwsandbox-client/commit/720db5fb9f41a7a15528cd84d2c56a9688c34a82))

SandboxNotRunningError and SandboxTimeoutError each span retryable and fatal cases (UNAVAILABLE vs
  CANCELLED; DEADLINE_EXCEEDED vs command timeout). Class-based dispatch can't distinguish them
  today, blocking the upcoming poll retry classifier.

Add four subclasses and wire the translator to emit them: SandboxUnavailableError,
  SandboxRequestTimeoutError, SandboxCommandTimeoutError, SandboxResourceExhaustedError. Umbrella
  parents are preserved so existing except clauses still catch.

- Retry post-stop NOT_FOUND before surfacing backend ambiguity
  ([`1adca9b`](https://github.com/coreweave/cwsandbox-client/commit/1adca9b3802650676d1b7ead93d26850db31cab7))

The backend persists terminal state for stopped sandboxes, so post-stop Get should return COMPLETED
  or FAILED. NOT_FOUND here is a narrow race with the backend's terminal-state write, or rollout
  skew.

On post-stop NOT_FOUND (_stop_owned or _missing_ok_observe path), retry Get within
  NOT_FOUND_AFTER_STOP_RETRY_BUDGET_SECONDS (2s). If the race resolves, waiters see the real
  terminal. If NOT_FOUND persists, raise SandboxTerminalStateUnavailableError so callers see the
  ambiguity explicitly rather than a fabricated terminal.

The retry lives in _do_poll_complete, not _classify_poll_error, because NOT_FOUND retryability is
  contextual (stop-state-machine-aware), not class-based. External-delete NOT_FOUND still surfaces
  immediately.

- Retry transient errors in the sandbox-status poll loop
  ([`50dcbb9`](https://github.com/coreweave/cwsandbox-client/commit/50dcbb97cff8f503d7fda5c61a725dafd1eabd6a))

A single UNAVAILABLE/DEADLINE_EXCEEDED blip or RESOURCE_EXHAUSTED spike previously propagated as a
  fatal SandboxError even when the sandbox itself was healthy. Wrap the shared _running_task /
  _complete_task with _poll_with_retry; _classify_poll_error dispatches on subclass, with
  SandboxNotFoundError short-circuiting to fatal.

Retry state lives in the coroutine, not on self, because concurrent waiters share the poll task.

Honors AIP-193 retry_delay when present (capped so a misconfigured server can't stall). Decorrelated
  jitter on the no-hint path prevents fleet-wide synchronization during regional outages.


## v0.21.0 (2026-04-23)

### Features

- Paginate sandbox listings ([#118](https://github.com/coreweave/cwsandbox-client/pull/118),
  [`12eaf38`](https://github.com/coreweave/cwsandbox-client/commit/12eaf386f55e451177fc45618292868d55fe4bd0))

Regenerate gateway protos with the ListSandboxes pagination fields and route Sandbox.list() through
  a shared paginate_async helper. Reuse the helper for discovery list RPCs so all paginated list
  calls share deadline, loop-detection, and max-page handling.

This prevents high-volume listings from silently stopping at the server's first-page cap.


## v0.20.0 (2026-04-22)

### Chores

- **proto**: Regenerate stubs with profile_names fields
  ([`cd5e6bc`](https://github.com/coreweave/cwsandbox-client/commit/cd5e6bced2c53cd7739909577eb9159da6815aea))

Bump buf.build plugin pins so the vendored stubs pick up two newly added proto fields:
  StartSandboxRequest.profile_names (field 33) and ListSandboxesRequest.profile_names (field 7). The
  previous pins predated these fields and produced stubs that silently dropped them.

Refs: https://github.com/coreweave/cwsandbox-client/issues/110

### Features

- Add profile_names field support across SDK surfaces
  ([`5acc816`](https://github.com/coreweave/cwsandbox-client/commit/5acc816abb0a646914e4faaf2c97cc9a33edd0bf))

Adds a name-based profile selector alongside the existing ID-based profile_ids. profile_names is the
  preferred form; profile_ids remains supported and both may be combined.

The two selectors resolve independently through None/empty/defaults precedence: setting one
  explicitly does not suppress the other's default. Threaded through SandboxDefaults,
  Sandbox.run/list, Session.sandbox/list, @session.function, and cwsandbox ls with a new
  --profile-name flag.

Requires a backend version that accepts the new wire fields; older backends silently drop
  profile_names.

Closes #110


## v0.19.3 (2026-04-22)

### Refactoring

- **tests**: Use Discovery API for pin-targeting tests
  ([`52a6472`](https://github.com/coreweave/cwsandbox-client/commit/52a64722eb3dd907176fdf8c01784a0b5d386ac0))

The legacy test_sandbox_with_runway_and_runner_ids spun up a throwaway sandbox purely to read
  profile_id/runner_id, then started a second sandbox pinned to those IDs. That takes ~74s
  end-to-end. The Discovery API exposes the same information via a sub-second unary RPC, so there is
  no reason to keep burning a sandbox just to read it back.

Replace the single test with three focused pin-targeting tests - profile only, runner only, combined
  - each sourcing its IDs from a new module-scoped discovered_infrastructure fixture. The fixture
  calls list_runners(), filters to healthy runners that advertise at least one profile, and honors
  configured_runner_ids so the --cwsandbox-runner-ids allowlist and the fixture pick cannot
  conflict.

Each new test asserts exact equality on the pinned fields. The legacy assertions only checked "is
  not None", which would pass even when the backend silently ignored the pin; the recent
  feat/close-e2e-runner-pin-bypass-gap PR fixed that gap for minimal-defaults tests, and this change
  extends the same bar to the pin-targeting tests themselves.

test_sandbox_with_empty_runway_and_runner_ids is unchanged: its whole purpose is to verify that
  empty lists clear defaults, which is orthogonal to pin semantics.


## v0.19.2 (2026-04-22)

### Bug Fixes

- Trap SIGTERM in default keep-alive command
  ([`6e70120`](https://github.com/coreweave/cwsandbox-client/commit/6e7012035a1de4f34902b09acd103c176b182027))

`tail -f /dev/null` runs as PID 1 and the kernel does not deliver default signal actions to PID 1
  unless a handler is installed. Stops silently waited out the full terminationGracePeriodSeconds
  (30s) before SIGKILL, which tripped SUNK's scheduler-epilog timeout at ~28s and drained a
  production node.

Replace the default with a shell-trapped variant:

/bin/sh -c 'trap "exit 0" TERM INT; sleep infinity & wait'

The trap installs an explicit SIGTERM handler; `sleep infinity &` plus `wait` lets the shell block
  on a signal-interruptible primitive. Clean exit 0 keeps stop-initiated termination mapped to
  COMPLETED.

Scratch/distroless images without /bin/sh are already incompatible with shell-based defaults and
  must supply their own command (this was also true of the old default).

### Documentation

- **tests**: Drop outdated xdist single-runner caveat
  ([`7c0a373`](https://github.com/coreweave/cwsandbox-client/commit/7c0a373948d61dd7241f4aaf1127620f46241f4e))

The e2e test runners handle parallel worker loads without the queueing concern the caveat described.
  Keeping the note misleads future readers into dropping concurrency unnecessarily.


## v0.19.1 (2026-04-21)

### Bug Fixes

- **tests**: Close e2e runner-pin bypass in minimal-defaults tests
  ([`7268276`](https://github.com/coreweave/cwsandbox-client/commit/72682762f021587d06b9ec115ce6bfefb636ec04))

Six e2e tests bypass the CWSANDBOX_TEST_RUNNER_IDS / --cwsandbox-runner-ids pin because they
  construct their own SandboxDefaults or call Sandbox.run() without defaults. During runner-scoped
  rollouts these tests can land on unrelated runners and produce false failures masquerading as
  regressions in the PR under test.

Expose a session-scoped configured_runner_ids fixture as the test-facing interface, refactor
  sandbox_defaults to consume it, and wire the minimal-defaults tests to forward the pin via
  Sandbox.run() kwargs. Keep the "minimal SandboxDefaults" intent of each bypass test intact by
  forwarding at the call site rather than injecting into the constructor. Switch the burstable-QoS
  test to sandbox_defaults.with_overrides(resources=...) so it inherits the pin transitively. Add
  placement assertions for both forwarding patterns (call-site kwarg and defaults-inherited) so the
  bypass is self-verifying when a pin is configured.

Tighten assertions on test_sandbox_with_runway_and_runner_ids to check equality with the discovered
  profile_id / runner_id rather than non-None. tests/AGENTS.md now names this test as the legitimate
  opt-out exemplar, so the assertions need to actually verify the targeting semantic rather than
  pass whenever any sandbox starts.

Document the fixture and a contract in tests/AGENTS.md so future tests comply without reintroducing
  the bypass.


## v0.19.0 (2026-04-21)

### Features

- Add ErrorInfo parser and carry structured fields on CWSandboxError
  ([`ecde028`](https://github.com/coreweave/cwsandbox-client/commit/ecde0283b3dc7584a3de477211bf13ccc307b8c6))

Parse google.rpc.Status details from gRPC trailing metadata per AIP-193 and surface ErrorInfo.reason
  / ErrorInfo.metadata / RetryInfo.retry_delay on CWSandboxError. The parser is defensive and never
  raises, so callers can still fall back to status-code-only handling when details are absent or
  malformed.

RetryInfo.retry_delay converts via protobuf's Duration.ToTimedelta() and returns None when the value
  would overflow Python's timedelta. Default-constructed empty RetryInfo{} entries are skipped so
  consumers can distinguish "retry advisory present" from "no hint".

- Consume ErrorInfo in shared gRPC error translators
  ([`55f006a`](https://github.com/coreweave/cwsandbox-client/commit/55f006a27a5c50898286cb726b0a67c39a83708c))

Wire the AIP-193 parser into the shared transport translator and the discovery domain translator so
  every CWSandbox exception that originates from a gRPC error carries the parsed reason / metadata /
  retry_delay alongside the existing message. Discovery NOT_FOUND paths now thread structured fields
  into RunnerNotFoundError / ProfileNotFoundError consistently with the sandbox translator.

Callers that have already parsed trailing metadata can pass the parsed result to the translator;
  otherwise it parses internally.

- Map CWSANDBOX_* reasons to specific sandbox exceptions
  ([`5fc2151`](https://github.com/coreweave/cwsandbox-client/commit/5fc21514c648a80a0eddfb9d8c4341e2f41590cb))

Translate CWSANDBOX_FILE_*, CWSANDBOX_SANDBOX_NOT_FOUND, CWSANDBOX_COMMAND_TIMEOUT, and
  CWSANDBOX_*_UNAVAILABLE reasons to SandboxFileError / SandboxNotFoundError / SandboxTimeoutError /
  SandboxNotRunningError when the ErrorInfo carries the CoreWeave domain. The domain gate namespaces
  reason-based mapping so third-party gRPC intermediaries can't accidentally collide with
  CWSANDBOX_* strings.

CWSANDBOX_RUNNER_NOT_FOUND is intentionally not mapped - it represents internal state inconsistency
  rather than a user-facing missing sandbox, so it falls through to the status-code path and keeps
  the reason attribute for introspection.

SandboxFileError.filepath falls back to ErrorInfo.metadata["filepath"] when the caller doesn't
  supply one, so file-op exceptions from the backend can still name the offending path.


## v0.18.0 (2026-04-20)

### Features

- **tests**: Pin e2e sandboxes to specific runner(s)
  ([`a8b7e41`](https://github.com/coreweave/cwsandbox-client/commit/a8b7e4149ae563d9b6d8282e1ce8b2066f128e00))

Engineers rolling out runner-side changes need to verify behavior against only the affected
  runner(s). Before this, `sandbox_defaults` left `runner_ids=None` and every e2e sandbox was
  auto-scheduled, forcing ad-hoc conftest edits to target a runner.

Add a pytest CLI flag `--cwsandbox-runner-ids=<csv>` and env var `CWSANDBOX_TEST_RUNNER_IDS` that
  feed into `sandbox_defaults.runner_ids`. CLI wins over env; passing the flag empty clears the env
  for a single invocation. A session-scoped autouse fixture calls `list_runners()` once to fail fast
  on unknown IDs, naming the source (CLI vs env) in the error. When no targeting is configured the
  fixture returns immediately - no discovery call, no added latency, byte-identical to the prior
  default.

Scope is intentionally narrow: only `runner_ids` is touched. `container_image`, `resources`, `tags`,
  and `max_lifetime_seconds` remain as they were.


## v0.17.0 (2026-04-17)

### Bug Fixes

- Update DEFAULT_BASE_URL from cw-sandbox.com to api.cwsandbox.com
  ([`f52364f`](https://github.com/coreweave/cwsandbox-client/commit/f52364ff2ca334ba6bc72bd93620f1509d712e94))

DNS migrated from gateway.cw-sandbox.com to api.cwsandbox.com as part of the cw-sandbox.com →
  cwsandbox.com domain consolidation.

### Documentation

- Remove local MkDocs and GitHub Pages infrastructure
  ([`c1c1058`](https://github.com/coreweave/cwsandbox-client/commit/c1c10582e5b4175455938f2c6b184bcc9d3182f5))

Remove the local MkDocs/GitHub Pages docs setup from this repo and point users to the canonical docs
  site instead.

This change: - removes MkDocs configuration and GitHub Pages publishing infrastructure - removes
  local tutorial/guide/API docs content that was only used by the MkDocs site - updates repository
  docs to point to https://docs.coreweave.com/products/coreweave-sandbox/client - keeps
  docs/README.md as a minimal pointer to the external docs site instead of a full landing page -
  removes docs-tooling lockfile entries tied to the old local docs build

API reference is no longer built in this repo with mkdocstrings. The replacement lives in
  coreweave/docs: the generate-cwsandbox-api-ref.yaml workflow generates Mintlify MDX API reference
  pages from cwsandbox source using Griffe for a given release tag and opens a PR in the docs repo.

### Features

- Add TERMINATING status and _Stopping lifecycle state
  ([`3f96b9a`](https://github.com/coreweave/cwsandbox-client/commit/3f96b9ac9ca1dc7c33c774954783947dd5045e7f))

Handle SANDBOX_STATUS_TERMINATING=9 from the backend proto. Add _Stopping lifecycle state, shared
  _stop_task pattern, and _stop_owned provenance for raise_on_termination. Bump vendored proto stubs
  from BSR.

- Rename aviato → sandbox (align with server rebrand)
  ([`b3027eb`](https://github.com/coreweave/cwsandbox-client/commit/b3027eb21fc900a85b5c42501fb00e62bab4f26b))

Update vendored proto stubs and SDK to match the server-side rename from aviato/v1beta1 to
  sandbox/v1beta2:

- Proto: atc_pb2 → gateway_pb2, ATCService → GatewayService, ATCStreamingService →
  GatewayStreamingService - Public API: tower_ids → runner_ids, runway_ids → profile_ids,
  tower_group_id → runner_group_id - CLI flags: --tower-id → --runner-id, --runway-id → --profile-id
  - All gRPC service paths updated to coreweave.sandbox.v1beta2.*

Generated stubs from aviato repo's `make buf-gen-python` output. All 658 unit tests pass.

- Rename discovery API (Tower/Runway -> Runner/Profile)
  ([`5a25996`](https://github.com/coreweave/cwsandbox-client/commit/5a259960c8dfd56b05f7d9dbf508753b1ff783f0))

Align public types and functions with v1beta2 proto rename.


## v0.16.0 (2026-04-07)

### Chores

- Add .worktreeinclude for Claude Code worktrees
  ([`a9c6a2d`](https://github.com/coreweave/cwsandbox-client/commit/a9c6a2d0b6336e2bd23ab0494e86d9e49906250b))

Ensures .env is automatically copied into new worktrees created by Claude Code, so auth credentials
  are available without manual setup.

### Continuous Integration

- Add commitlint workflow to validate PR commits
  ([`a2fdcfa`](https://github.com/coreweave/cwsandbox-client/commit/a2fdcfa12af4e1fa74d6904c99164a43561e482d))

The pre-commit hook enforces conventional commit messages locally, but CI only checked the PR title
  (via action-semantic-pull-request in lint-pr.yaml). This left a gap where non-conforming commit
  messages could land in main through squash-less merges.

Add a commitlint workflow that validates every commit in a PR against the same conventional commit
  types configured in .pre-commit-config.yaml. The workflow and config follow the established
  pattern used across other organization repositories.

### Features

- Add ResourceOptions type and K8s quantity parser
  ([`a635a04`](https://github.com/coreweave/cwsandbox-client/commit/a635a04cb633f8d6742481ff54cdc7c0f67b2e5e))

Support separate resource requests and limits for Burstable QoS pods, which is needed for the
  overcommit feature. GPU remains a top-level field since GPU overcommit is not supported by the
  backend.

New modules: - _quantity.py: Kubernetes quantity parser using stdlib Decimal, handles SI and binary
  suffixes with validation - _resources.py: Centralized normalization handling ResourceOptions,
  nested dicts, and flat dict backward compatibility

ResourceOptions is a frozen dataclass with requests, limits, and gpu fields, following the same
  immutable pattern as NetworkOptions and Secret.

Includes unit tests covering quantity parsing, validation, and resource normalization logic.

- Wire ResourceOptions through SDK entry points and gRPC
  ([`4f15e10`](https://github.com/coreweave/cwsandbox-client/commit/4f15e105dd21481b3fd742135c19e8673ae09cce))

Accept ResourceOptions alongside plain dicts for the resources parameter across all public entry
  points (Sandbox.__init__, Sandbox.run, Session.sandbox, Session.function, RemoteFunction,
  SandboxDefaults).

Flat resource dicts are normalized to Guaranteed QoS ResourceOptions via normalize_resources() in
  Sandbox.__init__. ResourceOptions instances map to the new resource_limits/resource_requests proto
  fields (31/32) while legacy dicts pass through to the old resources field for backward compat.

GPU configuration is mapped identically into both proto fields. Response properties
  (resource_limits, resource_requests) are extracted from StartSandboxResponse when the backend
  echoes them back.

SandboxDefaults.from_dict() preserves ResourceOptions instances rather than flattening them to plain
  dicts.


## v0.15.0 (2026-04-06)

### Chores

- **proto**: Add discovery stubs and bump BSR pins to 20260402
  ([`13cebcb`](https://github.com/coreweave/cwsandbox-client/commit/13cebcbed75a156f76ef33056340a47946db5159))

Add discovery_pb2.py, discovery_pb2.pyi, and discovery_pb2_grpc.py to the vendored proto directory
  for the new DiscoveryService (ListAvailableTowers, GetAvailableTower, ListRunways, GetRunway).

Bump BSR version pins from 20260306 (b06c7779a62f) to 20260402 (69e6fe070d98), which also updates
  the existing ATC stubs with upstream changes. Generalize validate_protobuf_version to check all
  *_pb2.py files instead of only atc_pb2.py.

### Features

- **discovery**: Add Discovery API for tower and runway introspection
  ([`45067d9`](https://github.com/coreweave/cwsandbox-client/commit/45067d9016bf4fa09df5ddb96798c40662e9383b))

Add module-level sync functions (list_towers, get_tower, list_runways, get_runway) that query the
  backend DiscoveryService via gRPC. Returns frozen dataclass types (Tower, TowerResources, Runway,
  IngressMode, EgressMode) with auto-pagination, error translation, and input validation.

Client-side filtering for ingress/egress modes and tower capacity is included as a workaround until
  backend support lands (coreweave/aviato#571, coreweave/aviato#572).

Includes TowerNotFoundError and RunwayNotFoundError exceptions, format_bytes/format_cpu utilities,
  77 unit tests, 23 integration tests, example script, and AGENTS.md documentation.

Closes #47


## v0.14.0 (2026-04-03)

### Documentation

- Update AGENTS.md for accuracy and best practices
  ([`4b692a1`](https://github.com/coreweave/cwsandbox-client/commit/4b692a132b57380a54f4bed8321dd9ae8d79aaa9))

Remove redundant "sleep infinity" from code examples - the SDK default command already keeps
  sandboxes alive. Fix stale documentation: update auth section to match pluggable auth mode system,
  correct cwsandbox.result() to cwsandbox.results(), add TerminalSession to Waitable type alias, and
  remove hardcoded test counts that go stale.

### Features

- Remove python<3.14 constraint ([#99](https://github.com/coreweave/cwsandbox-client/pull/99),
  [`a4775d8`](https://github.com/coreweave/cwsandbox-client/commit/a4775d8d77981a609878a4528189080a3517cdf5))

* feat: remove python<3.14 constraint

* chore: Add <4 to python version


## v0.13.0 (2026-04-02)

### Chores

- **ci**: Remove Cloudsmith publish step from release workflow
  ([`1efc31f`](https://github.com/coreweave/cwsandbox-client/commit/1efc31f95a21f930c978062eff7a88c27c7ad701))

The coreweave/actions OIDC actions can no longer be resolved, causing publish-cloudsmith to fail on
  every release since 2026-03-24. Now that packages are distributed via PyPI (#79), the Cloudsmith
  step is redundant.

### Features

- **auth**: Allow register auth mode
  ([`f381366`](https://github.com/coreweave/cwsandbox-client/commit/f381366c05892a5edf1ca104de0825f8524f97b4))

- **auth**: Register one active auth mode, no chain
  ([`efa9c23`](https://github.com/coreweave/cwsandbox-client/commit/efa9c23b368b37d08cfece1be01d2accdc91394c))

No more chain of auth modes. Use the registered auth mode directly.

- **auth**: Remove builtin wandb auth and update doc
  ([`fe6c474`](https://github.com/coreweave/cwsandbox-client/commit/fe6c47490050ed5444152c8e281dc99df31859c0))


## v0.12.2 (2026-03-31)

### Bug Fixes

- Correct team slug in CODEOWNERS
  ([`165a3f1`](https://github.com/coreweave/cwsandbox-client/commit/165a3f11537cfa9035d18442d9e9cee30bf144cc))

The CODEOWNERS file referenced @coreweave/appliedtraining which does not match the actual GitHub
  team slug (applied-training). This prevented automatic review assignment on PRs.

### Chores

- Add 7-day package cooldown via uv exclude-newer
  ([`ce9896a`](https://github.com/coreweave/cwsandbox-client/commit/ce9896ad8280b2e8158680fc63d3438145f2f85c))

Supply chain security measure that prevents uv from resolving packages published within the last 7
  days, giving the community time to detect and remove malicious versions before they reach our
  environment.


## v0.12.1 (2026-03-26)

### Bug Fixes

- Widen protobuf dependency to >=5,<7 ([#92](https://github.com/coreweave/cwsandbox-client/pull/92),
  [`b8e5e5a`](https://github.com/coreweave/cwsandbox-client/commit/b8e5e5aabe3fae56009caf33bc0511130e4ec7cb))

A customer reported that their training codebase uses protobuf 5 and hit a version conflict with
  cwsandbox requiring >=6.33.5. An audit of ~25 ML training frameworks shows protobuf v5 is the
  common ground for PyTorch-based stacks: most don't constrain protobuf at all, and the few that do
  (Composer <5.30, vLLM >=5.29.6) target v5.

Frameworks audited include DeepSpeed, Megatron-LM, TRL, Accelerate, Transformers, torchtitan, verl,
  NeMo, Composer, LLM Foundry, Axolotl, LLaMA-Factory, Unsloth, vLLM, SGLang, Ray, PyTorch
  Lightning, PEFT, OpenRLHF, W&B, TensorBoard, and others. Only TensorFlow HEAD requires protobuf
  v6+, but TF environments are separate from PyTorch training.

Use buf.build plugin version 26.1.0 (protobuf 5.26.1) to generate proto stubs that predate the
  ValidateProtobufRuntimeVersion check introduced in 5.27.0. This removes the runtime version
  pinning from generated stubs, allowing protobuf >=5,<7 as the dependency range. Both protobuf 5.x
  and 6.x pass the full unit test suite. A CI matrix job verifies compatibility with both major
  versions.


## v0.12.0 (2026-03-25)

### Bug Fixes

- **sandbox**: Always enqueue output sentinel on cancellation
  ([`e680f4c`](https://github.com/coreweave/cwsandbox-client/commit/e680f4c3751eb2793f06d8ad8ec1fec57818369f))

CancelledError is a BaseException, bypassing the except Exception handler. The `if not cancelled`
  guard in the finally block skipped the output_queue sentinel, leaving StreamReader consumers
  hanging forever. Remove the guard so the sentinel is always enqueued.

Fixes both _exec_streaming_async and _exec_streaming_tty_async.

### Documentation

- Add interactive shells guide
  ([`1ecd912`](https://github.com/coreweave/cwsandbox-client/commit/1ecd91289362164060488f425b358bafcab6ef2d))

Cover SDK shell() usage, terminal resize, stdin/stdout streaming, and a comparison table for
  choosing between exec and shell.

### Features

- **cli**: Add shell command
  ([`0838e2a`](https://github.com/coreweave/cwsandbox-client/commit/0838e2a15ef2c4232db9a63bffc8c923b69d2107))

Remote debugging and interactive workflows need direct terminal access to sandboxes without writing
  Python.

Add `cwsandbox sh` with raw mode, SIGWINCH resize, and terminal state restore on exit.

- **sandbox**: Add TTY exec and shell method
  ([`8ff5de4`](https://github.com/coreweave/cwsandbox-client/commit/8ff5de4106c47895f70297aa3ac14c2c2f5d8483))

Add _exec_streaming_tty_async for raw-byte TTY streaming with resize support, and the public shell()
  method that returns a TerminalSession. Widen _on_exec_complete to accept TerminalResult.

- **types**: Add terminal types
  ([`94e55a5`](https://github.com/coreweave/cwsandbox-client/commit/94e55a53e858b66074ae6a8a8bdf778bf00cb612))

Make StreamReader a Generic[_S] parameterized over str (text streams) and bytes (raw TTY output).
  Add TerminalResult and TerminalSession types for interactive TTY sessions. Update Waitable type
  alias and __all__ exports.

### Testing

- **sandbox**: Add TTY streaming tests
  ([`2602959`](https://github.com/coreweave/cwsandbox-client/commit/2602959d7ce458cb4dfafd9656a52d98447b0af5))

Cover _exec_streaming_tty_async paths: happy path, server errors, gRPC transport errors, stdin
  forwarding, resize, and early failure propagation. Fold TestShellCancellation into the new class
  with shared helpers to reduce setup duplication.

- **sandbox**: Add xfail test for cancelled TTY session output hang
  ([`8d665d8`](https://github.com/coreweave/cwsandbox-client/commit/8d665d87ebdc19fe3026adab742dd394ec2e12ff))

Demonstrates a bug where cancelling a TerminalSession future leaves the output StreamReader hanging
  forever. The CancelledError path in _exec_streaming_tty_async skips the output_queue sentinel (`if
  not cancelled`), so consumers block indefinitely.

The fix is to remove the `if not cancelled` guard so the sentinel is always enqueued. Cross-review
  confirmed no double-sentinel risk.

Marked xfail(strict=True) — will flip to XPASS once the guard is removed, signaling the marker
  should be dropped.


## v0.11.2 (2026-03-24)

### Bug Fixes

- Enforce keyword args on NetworkOptions and Secret
  ([#90](https://github.com/coreweave/cwsandbox-client/pull/90),
  [`60d8fd7`](https://github.com/coreweave/cwsandbox-client/commit/60d8fd72d1a9e14087e5ffcaaa247d1130b329e4))


## v0.11.1 (2026-03-24)

### Bug Fixes

- Enforce click version to be >=8.2 ([#89](https://github.com/coreweave/cwsandbox-client/pull/89),
  [`1139ba4`](https://github.com/coreweave/cwsandbox-client/commit/1139ba4b8ef0a7654e21bce843c27cfe9eca78ef))


## v0.11.0 (2026-03-24)

### Features

- Add secrets support on Session and Sandbox
  ([#78](https://github.com/coreweave/cwsandbox-client/pull/78),
  [`061b32d`](https://github.com/coreweave/cwsandbox-client/commit/061b32d465a6a16ff40e5a34982dbf1d428ddedd))

---------

Co-authored-by: NavarrePratt <npratt@coreweave.com>


## v0.10.0 (2026-03-24)

### Documentation

- Broken relative links in PyPI readme
  ([#80](https://github.com/coreweave/cwsandbox-client/pull/80),
  [`cc9a9d5`](https://github.com/coreweave/cwsandbox-client/commit/cc9a9d5c6ba3f34886741c71901a8209c9abcc8d))

### Features

- Add annotations support to Sandbox, Session, and Function
  ([`0dcac5d`](https://github.com/coreweave/cwsandbox-client/commit/0dcac5de7891b0abbcf3a0dfec20480e059c1008))

Wire Kubernetes pod annotations through the full SDK surface: SandboxDefaults, Sandbox.run(),
  Session.sandbox(), and @session.function(). Annotations merge with defaults where explicit keys
  win, matching the environment_variables pattern.

Sent as pod_annotations in the gRPC StartSandboxRequest. Backend does not yet echo annotations in
  responses (tracked separately), so e2e round-trip verification is deferred.


## v0.9.0 (2026-03-12)

### Features

- **ci**: Publish to pypi ([#79](https://github.com/coreweave/cwsandbox-client/pull/79),
  [`db69a2e`](https://github.com/coreweave/cwsandbox-client/commit/db69a2ef0c38ba12b4472835e5569eda5f741b14))

* feat(ci): publish to pypi

* chore(ci): remove uv install step for pypi publish job

* chore(ci): update job name


## v0.8.2 (2026-03-11)

### Bug Fixes

- **auth**: Allow wandb entity and project to be optional
  ([#76](https://github.com/coreweave/cwsandbox-client/pull/76),
  [`321a00b`](https://github.com/coreweave/cwsandbox-client/commit/321a00b515bdb055cff4f27c80525a9cab931cc7))

* Optionally send the x-entity-id and x-project-name headers when entity and project are specified
  in the environment

* Change the environment variable lookup from WANDB_ENTITY_NAME to WANDB_ENTITY

* Change the environment variable lookup from WANDB_PROJECT_NAME to WANDB_PROJECT


## v0.8.1 (2026-03-11)

### Bug Fixes

- Bump vendored protos to b06c7779a62f
  ([#77](https://github.com/coreweave/cwsandbox-client/pull/77),
  [`69aed76`](https://github.com/coreweave/cwsandbox-client/commit/69aed7617350c001c0baa6258d62793bf7fdd1bc))


## v0.8.0 (2026-03-10)

### Bug Fixes

- **cli**: Close stderr stream on exec failure
  ([`f68a6a8`](https://github.com/coreweave/cwsandbox-client/commit/f68a6a8f5e87d6481534f25ec5b31699397a9f85))

Use StreamReader.close() to unblock the stderr drain thread when stdout iteration raises, preventing
  the thread from hanging.

### Documentation

- Add logging guide and update CLI quickstart
  ([`22ee9b7`](https://github.com/coreweave/cwsandbox-client/commit/22ee9b7600b78f9417c896754f0b51882b37de5d))

Add docs/guides/logging.md covering stream_logs() usage patterns. Update CLI quickstart with logs
  command examples and cross-references.

- Standardize docstrings and export RemoteFunction
  ([`5188b37`](https://github.com/coreweave/cwsandbox-client/commit/5188b37cdabcf6411d75a62b6b62a1074093bae9))

Prepare public API docstrings for auto-generation in CW public docs. Add Attributes/Examples
  sections for structured parsing. Export RemoteFunction for type annotation support.

### Features

- **cli**: Add logs command
  ([`a9175ca`](https://github.com/coreweave/cwsandbox-client/commit/a9175ca2166c5289a0385c3b8fb4d9424db80c97))

Add `cwsandbox logs <sandbox-id>` for streaming container logs. Supports --follow, --tail, --since,
  and --timestamps options.

- **sandbox**: Add stream_logs method
  ([`613605c`](https://github.com/coreweave/cwsandbox-client/commit/613605c9da18a1f73295dc2b2d627feea7baa5da))

Add stream_logs() for streaming container logs via gRPC bidirectional streaming. Supports follow
  mode, tail lines, since-time filtering, and server-side timestamps. Uses bounded queues for
  backpressure in long-lived follow streams.

- **types**: Add StreamReader.close()
  ([`354b24d`](https://github.com/coreweave/cwsandbox-client/commit/354b24d78e2263752ed7345d23afaf6956ecf6ff))

Add close() method to StreamReader for tearing down background producers. Accepts an optional cancel
  callback invoked on first close; subsequent calls are idempotent.


## v0.7.0 (2026-03-09)

### Documentation

- Add CLI quickstart guide
  ([`e48aa6c`](https://github.com/coreweave/cwsandbox-client/commit/e48aa6cd3da3bada997154d0cab7179db2620b0d))

Cover installation, ls/exec usage, and JSON output for scripting.

### Features

- **cli**: Add exec command
  ([`d3b7b3d`](https://github.com/coreweave/cwsandbox-client/commit/d3b7b3db8c5c35ddd0514928e7a25bc9e169d850))

Add `cwsandbox exec <sandbox-id> <command>` for running commands in sandboxes with real-time
  stdout/stderr streaming. Supports --cwd and --timeout options.

Update conftest make_process helper to use real event loops for thread-safe stream iteration in
  tests.

- **cli**: Add list command
  ([`22935db`](https://github.com/coreweave/cwsandbox-client/commit/22935dbc75ea463e2927bd339392c93f0d85fbb6))

Add `cwsandbox ls` with table and JSON output formats. Supports filtering by --status, --tag,
  --runway-id, and --tower-id.

- **cli**: Scaffold CLI with Click entry point
  ([`51480d8`](https://github.com/coreweave/cwsandbox-client/commit/51480d894e7d619588993162d8d10cf9d6d77df2))

Managing sandboxes currently requires writing Python scripts for every operation. A CLI enables
  quick terminal workflows — listing, executing, and inspecting sandboxes — without boilerplate.

Add the cwsandbox CLI framework as an optional dependency with a Click group, __main__ entry point,
  and ImportError fallback when Click is not installed.


## v0.6.3 (2026-03-03)

### Bug Fixes

- Honor base_url when using `session.list()`
  ([`7600dd4`](https://github.com/coreweave/cwsandbox-client/commit/7600dd414521b26c3b8d976d726ee23c6f8a6635))

`Session` currently strongly asserts `base_url`, which gets passed to `Sandbox` as an explicit
  parameter.

In this pr, we set `Session` `base_url` to `None` when using the default, so `Sandbox` uses its
  evaluation logic to determine which value to use


## v0.6.2 (2026-02-27)

### Bug Fixes

- Update default base URL to atc.cw-sandbox.com
  ([`5ccee3e`](https://github.com/coreweave/cwsandbox-client/commit/5ccee3e97b107cc457c40195502a84bffaba3026))

The cwaviato.com domain is being retired in favor of cw-sandbox.com.


## v0.6.1 (2026-02-27)

### Bug Fixes

- Sync uv.lock during semantic-release version bump
  ([`fdac3c6`](https://github.com/coreweave/cwsandbox-client/commit/fdac3c68239df82a9b48405e8c1f2b482ec286b8))

The release workflow bumps pyproject.toml but never regenerates the lock file, leaving uv.lock stale
  after every release. This also caused uv to resolve the now-yanked grpcio 1.78.1.

Update build_command to run `uv lock && git add uv.lock` before `uv build` so the lock file is
  included in the release commit. Follows the pattern established in coreweave/bonectl.

Also refreshes uv.lock: resolves grpcio to 1.78.0 (1.78.1 was yanked for breaking gcloud serverless
  environments) and syncs the package version from 0.5.0 to 0.6.0.


## v0.6.0 (2026-02-27)

### Chores

- Add GitHub issue templates for bug reports and feature requests
  ([`10ddcc1`](https://github.com/coreweave/cwsandbox-client/commit/10ddcc1e331bc92a47c5c151199a52749ddd4df0))

Structured YAML-based issue forms to help external contributors file well-structured reports once
  the repo goes public.

### Refactoring

- Vendor proto stubs, remove buf.build registry dependency
  ([`1fd6bb5`](https://github.com/coreweave/cwsandbox-client/commit/1fd6bb5133bae0dd51b2a6b9b67dc117082ff29c))

Vendor the generated protobuf/gRPC stubs directly into src/cwsandbox/_proto/ so the published wheel
  is self-contained. Users install from a single package index with no buf.build configuration
  required.

- Vendor atc and streaming proto stubs into src/cwsandbox/_proto/ - Rewrite all imports from
  coreweave.aviato.v1beta1 to cwsandbox._proto - Replace coreweave-aviato-grpc-python (buf.build)
  with googleapis-common-protos (PyPI) for google.api imports - Bump protobuf pin to >=6.33.5 to
  match generated code - Add scripts/update-protos.sh for refreshing vendored stubs - Update
  mise.toml dev tasks and DEVELOPMENT.md

BREAKING CHANGE: The coreweave.aviato.v1beta1 import path is no longer available. Use
  cwsandbox._proto for direct proto access (internal API).

### Breaking Changes

- The coreweave.aviato.v1beta1 import path is no longer available. Use cwsandbox._proto for direct
  proto access (internal API).


## v0.5.0 (2026-02-27)

### Refactoring

- Rename package from aviato to cwsandbox
  ([`59bc899`](https://github.com/coreweave/cwsandbox-client/commit/59bc899e3aa575f2c76629fb79d4b0257dc73d20))

Rename the Python SDK from "Aviato" to "CoreWeave Sandbox" (cwsandbox) to align with CW product
  naming for public release.

- Move src/aviato/ to src/cwsandbox/ and all test directories - Rename public identifiers: imports,
  env vars (CWSANDBOX_API_KEY, CWSANDBOX_BASE_URL), exceptions (CWSandboxError hierarchy), W&B
  metric namespace (cwsandbox/*) - Update 67 SPDX headers from aviato-client to cwsandbox-client -
  Update REUSE.toml, CI workflows, mkdocs config, mise task runner - Update all documentation and
  examples

Backend references unchanged: atc.cwaviato.com endpoint, coreweave-aviato-grpc-python proto package,
  coreweave.aviato.v1beta1 proto imports.

BREAKING CHANGE: all imports, env vars, and exception names changed. No backward compatibility
  layer.

### Breaking Changes

- All imports, env vars, and exception names changed. No backward compatibility layer.


## v0.4.0 (2026-02-26)

### Bug Fixes

- **sandbox**: Add lock for exec statistics
  ([`d281eb4`](https://github.com/coreweave/cwsandbox-client/commit/d281eb486cb06b14ba07c429b463482fe580b803))

Concurrent callbacks from the background event loop can corrupt _exec_count and related counters
  when multiple operations complete simultaneously.

Protect all exec statistics with a threading.Lock.

- **sandbox**: Cache shutdown task in stdin loop
  ([`5b9fa78`](https://github.com/coreweave/cwsandbox-client/commit/5b9fa7816f6f950a06f2032de61c44f9b064376d))

The shutdown_task was recreated every iteration of the stdin forwarding loop, wasting resources.
  Worse, cancelling and recreating it could miss the event being set between iterations.

Cache the task and skip cancelling it in the pending-task cleanup.

### Chores

- Update ruff pre-commit hook to v0.14.10 and fix formatting
  ([`430311b`](https://github.com/coreweave/cwsandbox-client/commit/430311ba49d147e55bdf03efe53b9115483acb0b))

Align pre-commit ruff version with project dependency (v0.8.3 → v0.14.10) to resolve formatting
  disagreements between pre-commit and CI checks.

### Features

- **types**: Propagate exceptions in StreamReader
  ([`3b94574`](https://github.com/coreweave/cwsandbox-client/commit/3b94574ef3e2bad0f7a70d0a2eef2d31614b4f41))

StreamReader can only yield values or signal completion. Background producers have no way to
  communicate errors — they must silently drop them.

Widen the queue type from `str | None` to `str | Exception | None`. When an Exception is dequeued,
  it is re-raised to the consumer and the reader is marked exhausted.

### Refactoring

- **sandbox**: Widen exec queue types
  ([`ab79d7a`](https://github.com/coreweave/cwsandbox-client/commit/ab79d7af52225c9fbe9164e47ff4348e072e0fb5))

StreamReader now propagates exceptions from the queue (6e64f5e). The exec queue type annotations
  must match to allow exceptions to flow through to the consumer.


## v0.3.0 (2026-02-25)

### Documentation

- Update get_status() for terminal sandbox caching
  ([`00f588a`](https://github.com/coreweave/cwsandbox-client/commit/00f588afc426827f1b47474ea60261572524eded))

Reflect that get_status() now returns cached status for terminal sandboxes (COMPLETED, FAILED,
  TERMINATED) without an RPC, since terminal states are immutable.

### Features

- **sandbox**: Add _LifecycleState sealed type and transition helpers
  ([`27c3c23`](https://github.com/coreweave/cwsandbox-client/commit/27c3c2370f55497954ec7e8430ab1733db911a04))

Introduce frozen dataclass variants for each sandbox lifecycle phase: _NotStarted, _Starting,
  _Running, and _Terminal. These will replace the four independent instance variables (_sandbox_id,
  _status, _stopped, _returncode) with a single _state field that makes invalid combinations
  unrepresentable.

Add _lifecycle_state_from_info() builder, _apply_sandbox_info() for protobuf response parsing with
  monotonicity guard and source-aware returncode handling, _is_done property, and
  _raise_or_return_for_terminal helper.

Includes comprehensive unit tests (test_lifecycle.py) covering all state variants, transitions,
  guards, and edge cases.

### Refactoring

- **sandbox**: Replace lifecycle variables with _LifecycleState
  ([`cc327e5`](https://github.com/coreweave/cwsandbox-client/commit/cc327e5c567b044167201bae0dbc0344d3227ca5))

Replace four independent instance variables (_sandbox_id, _status, _stopped, _returncode) with a
  single self._state: _LifecycleState field.

Key changes: - Rewrite _from_sandbox_info to route through _apply_sandbox_info - Consolidate five
  status-setting locations into _apply_sandbox_info - Migrate all 17 _stopped guard sites to
  _is_done property checks - Migrate all 3 _stopped write sites to state transitions - Update
  property accessors to extract from _state with fallbacks - Unlock get_status() for terminal
  sandboxes (returns cached, no RPC) - Add fast-path terminal checks in wait methods - Delete
  _stopped workaround and its TODO comment - Remove google.protobuf.timestamp_pb2 import (now
  handled internally)

The _stopped boolean was a client-side workaround because the backend previously discarded sandbox
  records after stop(). Now that the backend persists terminal states, the client queries
  authoritative status directly. Invalid state combinations (e.g. status=RUNNING + stopped=True) are
  structurally impossible with the sealed type.

No public API changes. All 527 unit tests pass.


## v0.2.0 (2026-02-24)

### Bug Fixes

- **e2e**: Fix session terminal status filter test
  ([`a67c923`](https://github.com/coreweave/cwsandbox-client/commit/a67c9234c9259f1294cae5352a6a3bfa176dfa83))

Create sandbox outside session context manager so session.close() doesn't call stop() on it, which
  would change the status from COMPLETED to TERMINATED — causing the status="completed" filter to
  miss it.

- **e2e**: Relax session status assertion and add terminal filter test
  ([`6e50509`](https://github.com/coreweave/cwsandbox-client/commit/6e50509c0133714ed913b1685538bdd2f41d0e53))

- Relax include_stopped status assertion in session test to match sandbox test — DB records may have
  stale status - Add test_session_list_terminal_status_filter for parity with
  test_sandbox_list_terminal_status_filter

- **e2e**: Relax status assertions for DB-backed sandbox records
  ([`528fb5c`](https://github.com/coreweave/cwsandbox-client/commit/528fb5cb4fedec4c45cf488ad3447d581ca1f96d))

The backend DB fallback may return stale or unspecified statuses: - List with include_stopped
  returns the DB record's status at write time (e.g. "creating"), not the final terminal status -
  from_id DB fallback may return UNSPECIFIED for the status field

Relax assertions to match actual backend behavior.

- **list**: Address PR review feedback for include_stopped
  ([`db4e72a`](https://github.com/coreweave/cwsandbox-client/commit/db4e72a66b14590a24cf3bd0ee7d54fb39c670a9))

- Bump coreweave-aviato-grpc-python to 1.78.1 which includes the include_stopped proto field (field
  6) on ListSandboxesRequest - Remove try/except fallback and set include_stopped directly via
  request_kwargs instead of post-construction assignment - Fix docstring: replace "or a terminal
  status filter is used" with accurate description of backend behavior - Make unit tests
  unconditionally assert on include_stopped field instead of conditionally checking if the proto
  field exists - Add list_stopped_sandboxes.py example script demonstrating the include_stopped
  parameter with both Sandbox and Session APIs

- **list**: Address second round of PR review feedback
  ([`6348615`](https://github.com/coreweave/cwsandbox-client/commit/6348615aa48d5e7b4d92fc7d5887a266482333a8))

- Use definitive docstring wording for terminal status auto-widening in both Sandbox.list() and
  Session.list() — the backend always widens the DB query for terminal status filters - Add --create
  step to list_stopped_sandboxes.py example so users can create sandboxes first, then observe them
  with --include-stopped

- **sandbox**: Mark terminal sandboxes as stopped in _from_sandbox_info
  ([`69e21db`](https://github.com/coreweave/cwsandbox-client/commit/69e21dbf68b59eab6cfb9c025063ffa2bb9bf173))

Sandboxes reconstructed via _from_sandbox_info (from list/get responses) now have _stopped=True when
  their status is terminal (completed, failed, terminated). This prevents unnecessary stop RPCs when
  session.close() cleans up adopted terminal sandboxes.

### Code Style

- Apply ruff formatting to example and integration tests
  ([`bae3e31`](https://github.com/coreweave/cwsandbox-client/commit/bae3e3111e1627d0da1c9a6869ec7a9f355bd653))

- Apply ruff formatting to list_stopped_sandboxes example
  ([`96a2514`](https://github.com/coreweave/cwsandbox-client/commit/96a251462607221c967aff5c85cbffb2ebb8133a))

### Documentation

- Remove architecture-revealing language from integration tests
  ([`b6742a5`](https://github.com/coreweave/cwsandbox-client/commit/b6742a541aaee1caa2beca1268e0f633d6a5c285))

Remove references to DB, cache, and other internal architecture details from test comments and
  AGENTS.md to prepare for public repository.

- Remove architecture-revealing language from public-facing code
  ([`a62df68`](https://github.com/coreweave/cwsandbox-client/commit/a62df688c26f89cdbe1c1164051793b62700ae77))

Remove references to "persistent storage" from docstrings and examples to avoid leaking internal
  architecture details in the public repository.

### Features

- **list**: Add include_stopped parameter to Sandbox.list() and Session.list()
  ([`d61c6f1`](https://github.com/coreweave/cwsandbox-client/commit/d61c6f1a195856bc57917bdaee16840286e4ef91))

The backend now excludes terminal sandboxes (completed, failed, terminated) from default List
  results. Add include_stopped parameter (default False) that tells the server to include terminal
  sandboxes from persistent DB storage.

Handles forward-compatibility with the proto package: the include_stopped field (proto field 6) is
  set via try/except since the published proto package may not yet include it.

### Testing

- **e2e**: Add integration tests for DB-backed List/Get behavior
  ([`c0180db`](https://github.com/coreweave/cwsandbox-client/commit/c0180db79ad9ae4261d47c56bbb5b401ca8c689c))

Add e2e tests validating backend changes from aviato PRs #242-248: - Default list excludes terminal
  sandboxes (completed/failed/terminated) - list(include_stopped=True) returns terminal sandboxes
  from persistent DB - Terminal status filter (e.g., status="completed") returns stopped sandboxes -
  from_id() returns stopped sandboxes via DB fallback (was NOT_FOUND before) -
  Session.list(include_stopped=True) passes parameter through correctly

Also update AGENTS.md to document the new include_stopped parameter and the updated from_id()
  behavior for stopped sandboxes.


## v0.1.1 (2026-02-18)

### Bug Fixes

- **examples**: Read sandbox_id after auto-start in swebench runner
  ([`1bbee6c`](https://github.com/coreweave/cwsandbox-client/commit/1bbee6cfe80c446a7e43f16932a55d846bb60c02))

session.sandbox() returns an unstarted sandbox with no ID yet. Move the sandbox_id read to after
  write_file, which triggers auto-start and populates the ID from the backend.


## v0.1.0 (2026-02-18)

### Bug Fixes

- Address PR 36 review feedback
  ([`f39a95a`](https://github.com/coreweave/cwsandbox-client/commit/f39a95af7c2c67f24ef81a1a622df2a7d1839af0))

- Remove unused TYPE_CHECKING import and empty conditional block - Replace fixed time.sleep(3) with
  polling loop for W&B API sync (10 attempts at 1s intervals, exits early when data available) - Add
  netrc support to has_wandb_credentials() by reusing _read_api_key_from_netrc() from _auth.py

- Update exec() to handle raw bytes stdout/stderr from protobuf change
  ([#9](https://github.com/coreweave/cwsandbox-client/pull/9),
  [`1786292`](https://github.com/coreweave/cwsandbox-client/commit/1786292cbba960d15eddbf44a399f84ca9de6069))

- **AGENTS**: Reference AGENTS.md and not CLAUDE.md
  ([`10ec479`](https://github.com/coreweave/cwsandbox-client/commit/10ec479a9ea530198289d81b473baaefee100ba8))

- **auth**: Pass gRPC auth metadata directly, remove interceptors
  ([`095def9`](https://github.com/coreweave/cwsandbox-client/commit/095def90e6e5c05b29b48fe16405b551eec4176c))

gRPC auth interceptors silently fail when nest_asyncio patches the event loop, causing 403 errors in
  ART training. The streaming exec code already worked around this by passing metadata directly.

Replace interceptor-based auth with direct metadata passing on all gRPC calls. Add
  resolve_auth_metadata() helper that returns metadata as lowercase key-value tuples ready for gRPC.
  Remove AuthInterceptor, create_auth_interceptors(), and the interceptors parameter from
  create_channel().

### Build System

- **deps**: Replace ConnectRPC with gRPC transport
  ([`d8c285a`](https://github.com/coreweave/cwsandbox-client/commit/d8c285a78ce6292d6538ba47a933a54710b14d61))

Switch from coreweave-aviato-connectrpc-python + httpx + h2 to coreweave-aviato-grpc-python +
  grpcio. The gRPC SDK provides native bidirectional streaming needed for stdin support, eliminating
  the HTTP/2 workaround that ConnectRPC required.

Add grpc-stubs (type stubs) and httpx (integration test networking) to dev dependencies.

- **deps**: Update gRPC proto package to 1.78.0.1
  ([`343ac1b`](https://github.com/coreweave/cwsandbox-client/commit/343ac1b48919d0cc297cb45f739ebdc12498c9fe))

Update coreweave-aviato-grpc-python from 1.76.0.2 to 1.78.0.1 which includes the merged stdin
  streaming protos (ExecStreamRequest stdin/ close/resize oneofs, ExecStreamResponse ready signal).

Validated against staging with tower v0.14.1: - 434 unit tests pass - 72 integration tests pass
  (including all 19 stdin streaming tests) - All 14 example scripts pass

- **deps**: Upgrade connectrpc to 0.8.1, add httpx and protobuf
  ([`f70efbf`](https://github.com/coreweave/cwsandbox-client/commit/f70efbf103bef30b352ae9bcd4c2f504d391e718))

Upgrade coreweave-aviato-connectrpc-python from 0.6.0 to 0.8.1 which includes the new
  interceptor-based auth pattern and pyqwest HTTP client. Add httpx and protobuf as explicit
  dependencies.

### Chores

- Add applied training as codeowners ([#25](https://github.com/coreweave/cwsandbox-client/pull/25),
  [`ee76ffb`](https://github.com/coreweave/cwsandbox-client/commit/ee76ffb267b9b94068064dde43e3e1357c9a3aff))

- Add wandb optional dependency and tooling config
  ([`d1b901c`](https://github.com/coreweave/cwsandbox-client/commit/d1b901cafe08437d492b871f4cdf2742670949ae))

- Add wandb as optional dependency in [project.optional-dependencies] - Update uv.lock with wandb
  and transitive dependencies - Add wandb/ directory to gitignore (local run artifacts)

- Apply ruff formatting
  ([`89614ec`](https://github.com/coreweave/cwsandbox-client/commit/89614ec4608400a204de61bf3a8c54a82f2e9239))

Run ruff format to ensure consistent code style across the codebase.

- Update project configuration and documentation
  ([#22](https://github.com/coreweave/cwsandbox-client/pull/22),
  [`c36e8b8`](https://github.com/coreweave/cwsandbox-client/commit/c36e8b843e3031ea20598c52a21c2160fb06ff0c))

* chore: update project configuration and documentation

Add mise.toml for task running: - mise run check: format, lint, typecheck, test - mise run test:e2e:
  integration tests - mise run test:e2e:parallel: parallel integration tests

Update READMEs and CLAUDE.md files for AI-assisted development. Update project metadata and
  .gitignore patterns.

* refactor(api): update all .get() usages to .result()

Complete the OperationRef.get() to .result() migration across the entire codebase:

- Update src/aviato/_session.py and _function.py source code - Update all docstrings to reference
  .result() instead of .get() - Update integration tests to use .result() - Update unit tests
  including mock assertions - Update all example scripts - Update all README files and CLAUDE.md
  documentation - Update docs/guides/ documentation files

This is the final branch in the refactoring stack, completing the migration to a consistent
  .result() API for blocking on OperationRef values. Process now inherits from OperationRef, so both
  use .result().

* docs: update CLAUDE.md files for aviato.result() rename

Update documentation to reflect the rename of aviato.get() to aviato.result() for API consistency.

* docs: remove references to deleted example files

Remove stale references to list_sandboxes.py and kwargs_validation_demo.py from the examples
  documentation, as these files no longer exist.

* docs: rename CLAUDE.md to AGENTS.md with symlinks

Migrate to tool-agnostic AGENTS.md naming convention while maintaining backwards compatibility via
  symlinks. This addresses PR feedback about not over-indexing on Claude-specific tooling.

Changes: - Rename all 5 CLAUDE.md files to AGENTS.md - Create CLAUDE.md -> AGENTS.md symlinks for
  backwards compatibility - Update header and intro to be tool-agnostic - Update internal
  cross-references to use AGENTS.md

- Update protos for 20251229 update ([#14](https://github.com/coreweave/cwsandbox-client/pull/14),
  [`0a22945`](https://github.com/coreweave/cwsandbox-client/commit/0a22945cef4aed8c18f22f18fe22a416175db4f5))

- **dev**: Add local proto development and lint tasks
  ([`29eb7ec`](https://github.com/coreweave/cwsandbox-client/commit/29eb7ec70036db27f3314a84af513974f8e5cbdd))

Add mise tasks for working with locally-generated protos from the backend repo (dev:local-protos,
  dev:revert-protos) and no-sync variants of lint/typecheck/test that preserve local proto installs.

Also add top-level lint, typecheck, and check tasks as convenience aliases.

- **docs**: Add SWEBench guide to docs site
  ([#33](https://github.com/coreweave/cwsandbox-client/pull/33),
  [`dc94c55`](https://github.com/coreweave/cwsandbox-client/commit/dc94c55933b34d445510476c3970302e43ad9893))

* docs: add SWE-bench guide to mkdocs navigation

The SWE-bench evaluation guide was added in commit 29df2b8 but was not included in the mkdocs.yml
  nav, so it did not appear in published docs.

* docs: add mkdocs.yml update guidance to AGENTS.md

Remind contributors to update mkdocs.yml nav when adding new documentation files to prevent
  omissions in site navigation.

- Add note in AGENTS.md Design Documentation section - Add step 7 to docs/guides/AGENTS.md Writing
  New Guides

- **mise**: Simplify task configuration
  ([`add0e96`](https://github.com/coreweave/cwsandbox-client/commit/add0e96be01a83c552da48d777199dff618bde91))

The check task ran sequentially via inline commands, and install used the older uv pip workflow.

Use depends for parallel task execution in check. Update install to use uv sync which is the
  idiomatic uv approach. Remove redundant ci task alias.

### Code Style

- Fix unsorted import block in wandb example
  ([`7caba13`](https://github.com/coreweave/cwsandbox-client/commit/7caba13357d14fc1699ab52b27d496d41ccfcb0f))

### Continuous Integration

- Add release pipeline, CI checks, and commit linting
  ([`fc5ee6c`](https://github.com/coreweave/cwsandbox-client/commit/fc5ee6cbfc14913ba297765d550a33083cda7b6d))

Release pipeline (.github/workflows/release.yaml): - Two-job workflow triggered on push to main -
  Job 1 (release): app token, version bump, build, GitHub Release - Job 2 (publish-cloudsmith): OIDC
  token, publish to Cloudsmith - Concurrency group prevents race conditions from rapid pushes

CI workflow (.github/workflows/ci.yaml): - Single-job PR quality gate: format, lint, typecheck, unit
  tests - Uses .python-version file for consistent Python 3.11

Commit message enforcement: - conventional-pre-commit hook validates local commit messages -
  lint-pr.yaml validates PR titles via action-semantic-pull-request - Allowed types match
  semantic-release config

Foundation: - .python-version: pin Python 3.11 - pyproject.toml: requires-python bumped to
  >=3.11,<3.14 - src/aviato/__init__.py: add __version__ for runtime access - pyproject.toml:
  python-semantic-release config with build_command

### Documentation

- Add code fences to docstring examples
  ([`ed445e4`](https://github.com/coreweave/cwsandbox-client/commit/ed445e47fe8ac270d63f53bf4b070ebc6ce32e67))

Docstring examples rendered as plain text in mkdocstrings because they lacked explicit code block
  markers. This made the API reference harder to read and prevented syntax highlighting.

Wrap all docstring examples in ```python fences so mkdocstrings renders them with proper formatting
  and syntax highlighting.

- Add contributing guidelines and commit standards
  ([`7499eba`](https://github.com/coreweave/cwsandbox-client/commit/7499eba2d02c6d247239d80ea445a1d7c568e0bf))

Establish formal contribution guidelines to set clear expectations for code quality, testing,
  documentation, and commit practices. These documents provide a foundation for maintaining
  consistency as the project grows and more contributors join.

The commit guidelines enforce atomic commits and conventional commit format, which will improve code
  review efficiency and make the project history more navigable.

- Add DEVELOPMENT.md and consolidate dev documentation
  ([`c9f8d17`](https://github.com/coreweave/cwsandbox-client/commit/c9f8d1703df188eb8b8818ec1f810227f857da92))

Development instructions were scattered across AGENTS.md, README.md, and required manual discovery.
  New contributors had to piece together setup steps from multiple files.

Create a dedicated DEVELOPMENT.md with comprehensive setup, workflow, and testing documentation.
  Update other files to reference it, reducing duplication and providing a single source of truth
  for development onboarding.

- Add MkDocs documentation site
  ([`4980f43`](https://github.com/coreweave/cwsandbox-client/commit/4980f43a04fefcda84f00a1f39282aa389ed0586))

The project lacked hosted documentation, making it difficult for users to discover the API and
  understand usage patterns without reading source code directly.

Set up MkDocs with Material theme and mkdocstrings to auto-generate API documentation from
  docstrings. A GitHub Actions workflow deploys to GitHub Pages on pushes to main.

- Add RL training guide and examples
  ([`c164565`](https://github.com/coreweave/cwsandbox-client/commit/c16456531a014806589be1ccf60268439b465ca1))

Add comprehensive RL training guide covering code execution rewards, TRL GRPO integration, and
  multi-step agent rollouts with ART (Agent Rollout Trainer). Includes runnable examples:
  reward_function.py for basic sandbox-based reward computation, trl_grpo_integration.py for TRL
  trainer integration, and the full ART framework with rollout engine, tool execution, and tests.

- Add sandbox lifecycle guide
  ([`2560d57`](https://github.com/coreweave/cwsandbox-client/commit/2560d5781c405ee89fc76d7c55bb2ed3b0331bbd))

Covers sandbox lifecycle states with mermaid diagram, creation patterns (Sandbox.run vs
  session.sandbox), auto-start behavior, waiting strategies, stop vs delete semantics, reconnection
  caveats, and under-the-hood architecture.

Positioned first in the Guides nav as the hub guide that links to sync-vs-async, sessions,
  cleanup-patterns, and troubleshooting.

- Add SPDX license header policy to CLAUDE.md
  ([`726cb59`](https://github.com/coreweave/cwsandbox-client/commit/726cb59ca0b8a7b7fe9777b7692966dad9f9edf6))

Agents creating new files were skipping license headers because CLAUDE.md had no instructions about
  them. Add a "License Headers" section documenting which license applies where, header formats for
  Python and Markdown files, and the reuse lint validation command. References CONTRIBUTING.md for
  the full policy.

- Add tutorial section for onboarding
  ([`cc9d7e4`](https://github.com/coreweave/cwsandbox-client/commit/cc9d7e425194e66cf6a56f2f72c2546437898fb0))

Add 8-part tutorial covering sandbox basics through cleanup, and update mkdocs.yml navigation.

- Add wandb integration example
  ([`3df65b7`](https://github.com/coreweave/cwsandbox-client/commit/3df65b76ce6a8026b1577e4caf8de7918fc5038a))

Add wandb_integration.py demonstrating: - Session with report_to="wandb" for automatic metrics -
  Exec statistics tracking - Custom metric logging via session.log_metrics()

Update examples/AGENTS.md with example documentation.

- Rename sandbox-config.md to sandbox-configuration.md
  ([`a88c8df`](https://github.com/coreweave/cwsandbox-client/commit/a88c8df396cf50539e794ed9a343817c78405f9f))

- Rewrite sync-vs-async guide with tabbed pairs
  ([`1a2cd24`](https://github.com/coreweave/cwsandbox-client/commit/1a2cd240f5cbda4fa8df753f9adf7697f74e35fd))

Restructure the guide to show consistent sync/async pairs for every SDK operation using
  pymdownx.tabbed content tabs. Each operation now has a side-by-side Sync/Async tab showing
  .result() vs await patterns.

Key changes: - Add pymdownx.tabbed extension to mkdocs.yml - Add OperationRef core concept section
  with event loop warning - Add auto-start behavior documentation - Exhaustive tabbed pairs for all
  operations: sandbox lifecycle, exec, file I/O, discovery (list/from_id/delete), session methods,
  streaming, stdin, and remote functions - Clarify Sandbox.run() blocks (calls start().result()), so
  async code should use Sandbox() constructor + async with instead - Document sync-only APIs:
  wait(), get_status(), aviato.results(), aviato.wait() - Update parallel execution section with
  session.sandbox() and collected start() ref patterns - Add error handling section linking to
  troubleshooting guide

- **exec**: Add stdin streaming documentation and examples
  ([`5e1f3e2`](https://github.com/coreweave/cwsandbox-client/commit/5e1f3e28d5edb70f256ef105cfcee4a7b3895b5c))

Add stdin streaming section to the execution guide covering StreamWriter methods, multiple writes,
  interactive Python, combined stdin/stdout streaming, EOF-dependent commands, and async usage.

Add examples/stdin_streaming.py with six sync demos and one async demo. Update AGENTS.md for gRPC
  backend, StreamWriter type, and stdin parameter on exec().

- **guides**: Fix code examples to use correct API patterns
  ([`82c99fa`](https://github.com/coreweave/cwsandbox-client/commit/82c99fab0140548175bd07f020b0d3849fc1f8bc))

Update guide examples to properly import and use SandboxDefaults

### Features

- Add authentication mechanism for W&B SaaS
  ([`74e1d3b`](https://github.com/coreweave/cwsandbox-client/commit/74e1d3be5ebcfe2693b573e947b813e544ca7b42))

- Add environment variable support
  ([`44ccc7e`](https://github.com/coreweave/cwsandbox-client/commit/44ccc7e14be84d106a6787e2e0b3cf579263e868))

- Add environment variable support ([#6](https://github.com/coreweave/cwsandbox-client/pull/6),
  [`580862d`](https://github.com/coreweave/cwsandbox-client/commit/580862d60c033afe7d38a28c3c1c435af5417f2e))

- Initial implementation of the aviato Python SDK
  ([#1](https://github.com/coreweave/cwsandbox-client/pull/1),
  [`e860000`](https://github.com/coreweave/cwsandbox-client/commit/e86000055d036242fc6ea6b516a1046149c505d9))

* feat: Initial implementation of the aviato Python SDK

Python client library for creating and managing Aviato sandboxes with: - Sandbox lifecycle
  management (create, exec, file I/O, stop) - Session-based sandbox pooling - @session.function()
  decorator for remote Python execution - Async-first API with context manager support

Includes unit/integration tests, examples, and documentation.

* fix(docs): Update to use new results formatting

* fix(sandbox): Handle container-image defaults through create()

- SandboxDefaults container image was being overridden by the default env var if you didn't pass
  container_image directly

* fix(sandbox): Use 'stopped' flag in del warning

* fix(examples): Remove nonexistent 'write_file' return value

* fix(docs): Use ExecResult's stderr for text format

* fix(function): Match only on '@<obj>.function()' decorators

* fix(session): Use exception group when closing sandboxes

* feat: Add FunctionSerializationError with verbose message

* chore: Relax python env requirements

* fix: Add buffer to client-side timeout on exec calls

User supplied timeout is given to the backend, we want that to trigger only when the command takes
  not to long. The user shouldn't need to account for round trip time

* fix(session): 'zip' with 'strict=True' when closing

- **auth**: Add AuthHeaderInterceptor for connectrpc auth
  ([`c2cb5f1`](https://github.com/coreweave/cwsandbox-client/commit/c2cb5f113000f9537090aa6af45ee08fd07844ae))

Add _AuthHeaderInterceptor class and create_auth_interceptors() function to support the new
  connectrpc interceptor-based authentication pattern. This replaces the previous httpx
  session-based header injection.

- **examples**: Add SWE-bench evaluation example
  ([#30](https://github.com/coreweave/cwsandbox-client/pull/30),
  [`29df2b8`](https://github.com/coreweave/cwsandbox-client/commit/29df2b8e23f85bc49ae56f0c6cab4005621411d4))

Add a complete example demonstrating how to run SWE-bench evaluations using Aviato's parallel
  sandbox execution. The script uses Session and ThreadPoolExecutor to run multiple evaluation
  instances concurrently.

Key features: - Pulls pre-built images from Epoch AI's GHCR registry - Supports gold patches for
  validation or custom predictions - Configurable parallelism, timeout, and dataset selection -
  Produces SWE-bench compatible report files - Per-instance sandbox cleanup with fire-and-forget
  stop pattern

- **exec**: Add stdin streaming support to exec
  ([`d5a751f`](https://github.com/coreweave/cwsandbox-client/commit/d5a751f6b3bf21b90de3f68d08f2f338d6d8d25c))

Enable sending input to running commands via exec(stdin=True). When enabled, Process.stdin provides
  a StreamWriter with write(), writeline(), and close() methods backed by a bounded asyncio.Queue
  for backpressure.

The request_generator coordinates with the server through a ready/shutdown event protocol: it waits
  for a StreamingExecReady response before sending stdin data, and terminates when the process exits
  or the shutdown event fires. Large writes are chunked into 64KB pieces. The generator's natural
  completion signals gRPC to half-close the send direction.

- **exec**: Migrate Sandbox RPCs from ConnectRPC to gRPC
  ([`e47adfa`](https://github.com/coreweave/cwsandbox-client/commit/e47adfab501145e623ebfb2473e2c3238443936a))

Replace ConnectRPC client with gRPC channel/stub pattern across all Sandbox operations. Add
  _translate_rpc_error() to map gRPC status codes to the existing Aviato exception hierarchy.

Key changes: - Unary RPCs (Start, Get, Stop, List, Delete, RetrieveFile, AddFile) now use
  ATCServiceStub with per-call timeout - Streaming exec uses ATCStreamingServiceStub with a
  dedicated channel and request iterator pattern for proper half-close semantics - Auth metadata
  passed directly to streaming calls (interceptors do not work with request iterators in gRPC) -
  Streaming channel created lazily with double-checked locking

- **function**: Report sandbox creation to session reporter
  ([`1496526`](https://github.com/coreweave/cwsandbox-client/commit/1496526643d03fc1a4eb733f65f5a9c0d0c83ea6))

Wire RemoteFunction to report sandbox creation events through the session reporter when executing
  remote functions.

- **network**: Add gRPC channel management and rewrite auth interceptors
  ([`c9d1339`](https://github.com/coreweave/cwsandbox-client/commit/c9d1339b6aaf5127b4a317017749ad892577d0b8))

Add _network.py with parse_grpc_target() for URL-to-target conversion and create_channel() for
  secure/insecure async channel creation.

Rewrite _auth.py to replace ConnectRPC _AuthHeaderInterceptor with gRPC AuthInterceptor implementing
  both UnaryUnaryClientInterceptor and StreamStreamClientInterceptor. Metadata keys are normalized
  to lowercase per gRPC requirements.

- **sdk**: Add infrastructure filtering and public service properties
  ([#29](https://github.com/coreweave/cwsandbox-client/pull/29),
  [`6260bbf`](https://github.com/coreweave/cwsandbox-client/commit/6260bbfca30d49b1d39fe30706c7755df068d22f))

* feat(sandbox): add service_address and exposed_ports properties

Capture service_address and exposed_ports from StartSandboxResponse and expose them as read-only
  properties on the Sandbox class. These fields are needed for network-accessible sandboxes (SSH,
  web services).

- Initialize fields to None in __init__ and _from_sandbox_info - Capture from response in
  _start_async (empty string becomes None) - Add properties with docstrings explaining availability
  conditions - Add unit tests covering all scenarios

* feat(sdk): add runway_ids and tower_ids parameters

Add runway_ids and tower_ids parameters to Sandbox.run(), Session.sandbox(), Session.function(), and
  RemoteFunction for infrastructure filtering.

These parameters allow targeting specific runways or towers when creating sandboxes, useful for
  workloads requiring specific hardware or regions.

- **sdk**: Add NetworkOptions for typed network configuration
  ([`e0f0df6`](https://github.com/coreweave/cwsandbox-client/commit/e0f0df67527502c9181f8ce9ee9bd5207677eac8))

Add NetworkOptions dataclass for typed network configuration with ingress/egress modes and exposed
  ports. Accept both NetworkOptions and dict for flexibility.

Changes: - Add NetworkOptions frozen dataclass with ingress_mode, exposed_ports, egress_mode -
  Accept both NetworkOptions and dict for network parameter (dict auto-converts) - Add network field
  to SandboxDefaults for shared configuration - Add applied_ingress_mode and applied_egress_mode
  properties - Ensure client connections are properly closed in async methods - Add comprehensive
  unit and integration tests - Update documentation with usage examples

The network parameter now works in three places: - Sandbox.run(network=...) -
  Session.sandbox(network=...) - @session.function(network=...)

- **session**: Add report_to parameter and exec statistics
  ([`0d9d065`](https://github.com/coreweave/cwsandbox-client/commit/0d9d06589b9f0b7861b3b49bc3a644203450cac6))

Add metrics reporting integration to Session and Sandbox:

- Session accepts report_to parameter (Reporter protocol or "wandb") - Dynamic W&B auto-detection
  when report_to="wandb" is specified - Sandbox tracks startup time and exec statistics - exec()
  passes stats_callback to Process for automatic reporting - Session.log_metrics() for custom metric
  logging

Updates unit tests for new parameters and behavior.

- **session**: Add Session class and function decorator
  ([#21](https://github.com/coreweave/cwsandbox-client/pull/21),
  [`4dcf2b2`](https://github.com/coreweave/cwsandbox-client/commit/4dcf2b26cf78aad108c4a4d0aeb8dbd482a68617))

* feat(session): add Session class and function decorator

Session provides multi-sandbox management with shared defaults: - session.sandbox(): Create sandbox
  with session defaults - session.function(): Decorator for remote function execution -
  session.adopt(): Register existing sandbox for cleanup - session.list()/from_id(): Find and
  reconnect to sandboxes - Context manager for automatic cleanup of all sandboxes

RemoteFunction enables serverless-style execution: - func.remote(): Execute in sandbox, return
  OperationRef - func.map(): Parallel execution across inputs - func.local(): Local execution for
  testing - Serialization modes: JSON (default) or PICKLE

* refactor(session): update .get() to .result() in session docs/tests

Update docs/guides/sessions.md, docs/guides/remote-functions.md, and
  tests/unit/aviato/test_session.py to use the new .result() method instead of .get() for blocking
  on OperationRef values.

* fix(session): update .get() to .result() in session module

Complete the API rename from .get() to .result() in the session module and its tests, which was
  missed in the earlier refactor.

- Update Session.__exit__ to call .close().result() - Update all docstring examples to use .result()
  - Fix integration tests to use .result() pattern - Fix unit test mock assertions to check .result
  calls

* docs(guides): fix .map() examples to use tuple arguments

The .map() method expects an iterable of argument tuples, not bare values. Update examples to wrap
  single arguments in tuples.

* fix: update .get() to .result() in docstrings and examples

Address Copilot review comments. OperationRef uses .result() method, not .get().

* docs(remote-functions): update get() to results() function

Use aviato.results() for collecting multiple OperationRef results, consistent with the API rename in
  earlier commits.

* remove unused _cleanup_async method from Session

- **tests**: Add W&B integration tests
  ([`7d2c1f2`](https://github.com/coreweave/cwsandbox-client/commit/7d2c1f238cd45c6a6f546410c64b646467d169c3))

Add integration tests for W&B reporting functionality: - Session with report_to="wandb" creates and
  manages W&B runs - Exec statistics are reported automatically - Custom metrics via
  session.log_metrics() - Graceful handling when W&B is not configured

- **types**: Add stats_callback to Process for exec tracking
  ([`a51059c`](https://github.com/coreweave/cwsandbox-client/commit/a51059c1b1627e5cafc863a05ca56d02c82808e0))

Add optional stats_callback parameter to Process class for collecting execution statistics. Callback
  receives ExecStats dataclass containing timing, command, and result information. Thread-safe
  recording ensures callbacks complete before result() returns.

- **wandb**: Add per-sandbox metrics and lazy run detection
  ([`4c0a7f3`](https://github.com/coreweave/cwsandbox-client/commit/4c0a7f3c711df11e0652d3b2aa1e1d7ef7a99014))

Enhance WandbReporter for RL training workflows where sandbox metrics need to be tracked per-sandbox
  and logged at training steps.

- Per-sandbox exec count tracking via sandbox_id parameter - Startup time statistics (min/max/avg)
  across all sandboxes - Completion rate and failure rate derived metrics - Lazy wandb run
  detection: metrics collect even if wandb.init() is called after Session creation (common in
  training loops) - Session reporter is Optional (None when report_to=[]) - Cache
  is_wandb_available() at module level

Fix Process._record_stats() race condition where concurrent.futures.Future.set_result() notifies
  waiting threads before invoking done callbacks. The main thread's .result() could return before
  the stats callback executed, causing missing metrics. Move callback invocation inside _stats_lock
  to guarantee the callback has completed before _record_stats() returns.

- **wandb**: Add WandbReporter and detection utilities
  ([`2d0d047`](https://github.com/coreweave/cwsandbox-client/commit/2d0d047181e1bfc465fe3f072589ae11693e2467))

Add optional Weights & Biases integration for tracking sandbox metrics:

- WandbReporter: collects exec stats, sandbox lifecycle events, and custom metrics with automatic
  W&B run management - Detection utilities: is_wandb_available(), is_wandb_active() for runtime
  environment detection - Graceful degradation when wandb package not installed

Includes comprehensive unit tests for both modules.

### Refactoring

- **sandbox**: Decouple start lifecycle from construction
  ([`d314b53`](https://github.com/coreweave/cwsandbox-client/commit/d314b53b082c9cb5a17bdf9ca690e1d81e5843dc))

Decouple sandbox construction from starting to fix a cross-event-loop bug (RuntimeError: Task got
  Future attached to a different loop) that occurs when using `await sandbox` with nest_asyncio. The
  root cause: Sandbox.__await__() was the only async entrypoint that bypassed _LoopManager, calling
  gRPC directly on the caller's event loop using a channel created on the background loop.

API changes: - session.sandbox() no longer calls start() automatically - start() returns
  OperationRef[None] (was blocking, returned None) - Operations (exec, read_file, write_file, wait)
  auto-start if needed - Context managers (__enter__, __aenter__) auto-start if needed - `await
  sandbox` starts if needed, then waits for RUNNING - Sandbox.run() still starts automatically
  (unchanged)

Implementation: - start() uses _loop_manager.run_async() instead of run_sync() - Add
  _ensure_started_async() lazy-start guard to all operations - Fix __await__ routing through
  _loop_manager with asyncio.wrap_future() - Acquire _start_lock in _stop_async() to handle
  start/stop races - Move sandbox creation metric from _start_async to session.sandbox() - Add
  cross-event-loop regression tests verifying all async entrypoints route through _loop_manager

- **sandbox**: Deduplicate status polling across concurrent waiters
  ([`b2f4a13`](https://github.com/coreweave/cwsandbox-client/commit/b2f4a13a16d81438e253b4099dd732701fb5f7f8))

Multiple concurrent operations (exec, read_file, write_file) each called _wait_until_running_async
  independently, causing N*M redundant GetSandbox API calls when N operations were queued on a
  sandbox still starting up.

Introduce a shared asyncio.Task pattern for both _wait_until_running_async and
  _wait_until_complete_async. The first waiter creates a polling task; subsequent waiters join via
  asyncio.shield(), eliminating redundant polls.

Design: - asyncio.shield prevents one waiter's timeout/cancel from killing the shared poll -
  _do_poll_complete returns SandboxStatus instead of raising, so per-waiter raise_on_termination is
  preserved - Done callbacks clear task on failure to allow retry, and suppress "Task exception was
  never retrieved" warnings - _stop_async cancels polling tasks; waiters translate CancelledError to
  SandboxNotRunningError

Closes #23

- **sandbox**: Make wait_until_complete return OperationRef
  ([`8e100a5`](https://github.com/coreweave/cwsandbox-client/commit/8e100a5ba129e47ece5dc5ead18954a80f676313))

Change wait_until_complete() to return OperationRef[Sandbox] instead of Sandbox directly, enabling
  async usage via await alongside sync usage via .result(). Follows the same pattern as the start()
  method.

Update callers in tests to use .result() and update docs to reflect the new return type.

- **sdk**: Use interceptors, pyqwest HTTP/2, rename service to network
  ([`1d04186`](https://github.com/coreweave/cwsandbox-client/commit/1d0418617c784ff1c55cf77e477a2af2f17e6785))

Major refactoring of SDK internals: - Replace httpx.AsyncClient with connectrpc interceptors for
  auth - Use pyqwest HTTP/2 transport for streaming exec - Add timeout_ms to all ConnectRPC client
  instantiations - Add max_timeout_seconds to stop requests - Remove _close_client() method (no
  longer needed without httpx session) - Rename 'service' parameter to 'network' for proto
  compatibility - Add explicit type annotations for runway_ids and tower_ids - Update
  DEFAULT_CLIENT_TIMEOUT_BUFFER_SECONDS comment

docs: update sandbox configuration for service to network rename

Update the sandbox configuration guide to use 'network' parameter instead of 'service', reflecting
  the proto compatibility change.

test(sdk): fix async mock patterns and add interceptor tests

Update tests for the new interceptor-based auth pattern: - Replace resolve_auth patches with
  create_auth_interceptors patches - Remove mock_auth.return_value.headers setup (no longer needed)
  - Update TestSandboxAuth to verify interceptor usage - Update service kwarg to network in kwargs
  validation test - Add tests for _AuthHeaderInterceptor and create_auth_interceptors()

- **types**: Introduce sync/async hybrid type system
  ([#18](https://github.com/coreweave/cwsandbox-client/pull/18),
  [`5eab345`](https://github.com/coreweave/cwsandbox-client/commit/5eab3451a74523ce13d9d4065d868bb2407253a7))

* refactor(types): introduce sync/async hybrid type system

Add core types for the new lazy-start model: - OperationRef[T]: Generic wrapper bridging Future to
  asyncio - Process: Handle for running commands with streaming support - ProcessResult: Completed
  process with stdout/stderr/returncode - StreamReader: Dual sync/async iterable for output
  streaming - Serialization: Enum for function serialization modes - ExecResult: Legacy type
  (removed in PR 3)

These types enable sync code to work with async operations via .get()/.result() or await, without
  requiring users to manage event loops.

* fix(types): address PR review feedback from Copilot

- Fix TimeoutError caching bug in Process._ensure_result: timeouts are no longer cached, allowing
  callers to retry with a longer timeout - Use explicit 'is not None' checks for exception type
  narrowing in wait() and result() methods - Add missing test coverage for Process.result() with
  timeout parameter - Simplify StreamReader.__next__ by removing unnecessary async wrapper - Clean
  up test imports to use single 'from concurrent.futures' import

* fix(docs): Clarify diff between OperationRef and Process

* refactor(types): rename OperationRef.get() to .result() and add Process inheritance

- Rename OperationRef.get() to .result() for consistency with concurrent.futures.Future API - Make
  Process inherit from OperationRef[ProcessResult] establishing proper type hierarchy - Process now
  inherits __await__ from parent instead of duplicating - Update all tests and documentation to use
  .result()

BREAKING CHANGE: OperationRef.get() has been removed. Use .result() instead.

* fix(docs): Correct comment in docstring
