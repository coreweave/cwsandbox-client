# cwsandbox-client

A Python client library for CWSandboxes.

## Documentation

See the [documentation site](https://docs.coreweave.com/products/coreweave-sandbox/client) for the full tutorial, guides, and API reference.

## Quick Start

```python
from cwsandbox import Sandbox

# Quick one-liner with factory method (sync/async hybrid API)
sb = Sandbox.run("echo", "Hello, World!")
sb.stop().result()  # Block for completion

# Context manager for automatic cleanup
with Sandbox.run("sleep", "infinity", container_image="python:3.11") as sb:
    result = sb.exec(["python", "-c", "print(2 + 2)"]).result()
    print(result.stdout)  # 4

# Also works in async contexts
async with Sandbox.run("sleep", "infinity") as sb:
    result = await sb.exec(["python", "-c", "print(2 + 2)"])
    print(result.stdout)  # 4
```

## Command-line interface

Install the optional CLI to inspect and manage existing sandboxes from your terminal:

```bash
pip install "cwsandbox[cli]"
export CWSANDBOX_API_KEY="your-api-key"
export SANDBOX_ID="your-sandbox-id"
```

```bash
# Discover and inspect sandboxes
cwsandbox ls
cwsandbox get "$SANDBOX_ID"

# Run a command or open an interactive shell
cwsandbox exec "$SANDBOX_ID" python -c "print('hello')"
cwsandbox sh "$SANDBOX_ID"

# Inspect the main process logs, then stop the sandbox
cwsandbox logs "$SANDBOX_ID" --tail 100 --timestamps
cwsandbox stop "$SANDBOX_ID"
```

To authenticate with W&B instead, install `cwsandbox[cli,wandb]` and pass
`--auth wandb` (or set `CWSANDBOX_AUTH=wandb`). Credentials come from
`WANDB_API_KEY` or `wandb login`; choose the entity and project with
`WANDB_ENTITY` and `WANDB_PROJECT`:

```bash
WANDB_ENTITY=my-team cwsandbox --auth wandb ls
```

The CLI operates on sandboxes created with the Python SDK or another client. Run
`cwsandbox --help` or `cwsandbox <command> --help` for all commands and options.

## Private file-system snapshots

Snapshots are shared with the tenant organization by default. The sandbox owner can restrict restore to their identity by choosing `user` each time they take a snapshot. New snapshots of a restored sandbox use the organization default unless you specify `user` again.

```python
from cwsandbox import FileSystemSnapshotOptions, ResourceScope, Sandbox

with Sandbox.run(file_system_snapshot=FileSystemSnapshotOptions(mount_path="/workspace")) as sb:
    snapshot = sb.create_snapshot(scope=ResourceScope.USER).result()
    print(snapshot.scope, snapshot.create_user_id)
    private = Sandbox.list_snapshots(scope="user", source_sandbox_id=sb.sandbox_id).result()
```

`sb.snapshot(scope="user")` returns just the ID. Use `sb.stop(snapshot_on_stop=True, snapshot_scope="user")` to apply the same visibility to all scratch volumes at shutdown. Reuse the same scope when retrying a request ID. Omitting the list filter returns all snapshots visible to you.

```bash
cwsandbox snapshots create "$SANDBOX_ID" --scope user
cwsandbox snapshots list --scope user
cwsandbox stop "$SANDBOX_ID" --snapshot-on-stop --snapshot-scope user
```

Organization administrators can inspect and delete user snapshots for quota management. Anyone using the same credentials shares the same identity. If you provide your own storage bucket, apply the required bucket policy to protect the archives.

## Sandbox data connections

Exec, log, and file operations prefer a sandbox-scoped direct mTLS connection.
Lifecycle and management operations continue to use the CWSandbox API. The SDK
generates the private key in memory, sends only a certificate signing request,
and never sends API bearer credentials to the sandbox data endpoint.

The default `auto` policy uses a short direct-connect budget, then falls back to
the API gateway. It also falls back if direct credential negotiation returns an
`INTERNAL` error, before sending the data operation. Authentication and permission
errors remain fatal. You can require either path for validation or rollback:

```python
from cwsandbox import DataPlaneMode, Sandbox, SandboxDefaults

# Fail instead of falling back, useful when validating direct connectivity.
with Sandbox.run(data_plane_mode=DataPlaneMode.DIRECT) as sb:
    print(sb.exec(["echo", "direct"]).result().stdout)

# Disable direct access for a group of sandboxes.
defaults = SandboxDefaults(data_plane_mode=DataPlaneMode.GATEWAY)
with Sandbox.run(defaults=defaults) as sb:
    print(sb.exec(["echo", "gateway"]).result().stdout)
```

Direct credentials are scoped to the requested operation and created lazily.
Active streams retain their connection, while a process-wide bounded
idle-channel cache prevents large collections of inactive sandbox objects from
retaining one socket per sandbox.

While a streaming call is active, the SDK sends HTTP/2 keepalive pings after
60 seconds of silence and waits up to 20 seconds for a reply. A proxy can
answer a ping even when the command has stalled. Use an exec timeout to
bound how long the command can take.

If `exec()` raises `SandboxStreamInterruptedError`, the command may have run.
Check its effects before repeating it. A direct exec that has submitted
the command only retries an explicit shard retirement rejection before
the first response. Existing `SandboxExecutionError` handlers also catch
this exception.

When plain `stop()` loses its reply to a connection failure, the SDK checks
the sandbox status before retrying. If shutdown has started, it waits for
completion. A stop that requests a snapshot is never retried automatically.

The CLI accepts `--data-plane-mode=auto|direct|gateway` on `exec`, `logs`, `sh`,
`files read`, and `files write`, with `auto` as the default. Use `gateway` to skip
direct credential negotiation, or `direct` to require a direct connection:

```bash
cwsandbox exec --data-plane-mode=gateway "$SANDBOX_ID" -- nvidia-smi
cwsandbox logs --data-plane-mode=gateway "$SANDBOX_ID" --tail 100
cwsandbox sh --data-plane-mode=direct "$SANDBOX_ID"
cwsandbox files read --data-plane-mode=gateway "$SANDBOX_ID" /tmp/output.txt
```

For `exec`, put CLI options before `--` and the remote command after it.

## Authentication

Authentication defaults to `AuthStrategy.COREWEAVE_API_KEY`, which reads
`CWSANDBOX_API_KEY` and sends it as a Bearer token. The strategy argument is
optional, so existing callers do not need to change.

To use W&B credentials, install the optional integration and select it
explicitly. Credential resolution is delegated to the W&B SDK and supports an
active W&B session, `WANDB_API_KEY`, and the host-specific entry in `.netrc`:

```bash
pip install "cwsandbox[wandb]"
```

```python
from cwsandbox import AuthStrategy, Sandbox

with Sandbox.run(auth=AuthStrategy.WANDB) as sb:
    ...
```

Sandboxes are created in your default W&B entity unless you choose one. To pick
an entity (for example, a team in a different organization) or a project, pass
`WandbAuth`:

```python
from cwsandbox import Sandbox, WandbAuth

with Sandbox.run(auth=WandbAuth(entity="my-team")) as sb:
    ...
```

The entity is resolved in this order: `WandbAuth(entity=...)`, the active
`wandb.run`, then W&B settings such as `WANDB_ENTITY`. `AuthStrategy.WANDB`
is the same as `WandbAuth()`.

W&B authentication is sent in the `x-wandb-api-key` header; it is not treated
as a CoreWeave Bearer token.

## Embedding in a long-running host

Scripts and CLIs keep the default: the first owned sandbox registers `atexit`
and, on the main thread, SIGINT/SIGTERM handlers so a signal can stop Sessions
and exit.

Long-running hosts that already own process lifecycle should disable those
signal handlers before creating a sandbox. `atexit` still runs on normal
process exit. The host is responsible for graceful shutdown and for explicitly
stopping sandboxes it owns.

```python
import cwsandbox

cwsandbox.disable_signal_handlers()
```

```bash
CWSANDBOX_DISABLE_SIGNAL_HANDLERS=1
```

Accepted environment values: `1`, `true`, `yes`, `on` (case-insensitive).
Configure the API or environment variable before the first owned sandbox;
changing the variable afterward has no effect.

## Development

See [DEVELOPMENT.md](https://github.com/coreweave/cwsandbox-client/blob/main/DEVELOPMENT.md) for setup and workflow.

For code standards and commit guidelines, see [CONTRIBUTING.md](https://github.com/coreweave/cwsandbox-client/blob/main/CONTRIBUTING.md).

## License
- The CWSandbox Client library is licensed under the Apache-2.0 license.
- The CWSandbox Client examples are licensed under the BSD-3-Clause license.
