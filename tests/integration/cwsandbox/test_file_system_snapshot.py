# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Integration tests for file-system snapshots (FSS).

These tests require a running CWSandbox backend AND an organization that is
enabled for FSS (the feature is gated by a per-org allowlist). When the org is
not enabled, the backend returns ``CWSANDBOX_FSS_NOT_SUPPORTED`` and these tests
skip rather than fail — so they only error when the FSS logic is actually
exercised.

Set CWSANDBOX_BASE_URL and CWSANDBOX_API_KEY before running.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Generator
from contextlib import contextmanager

import pytest

from cwsandbox import (
    AuthHeaders,
    FileSystemSnapshot,
    FileSystemSnapshotOptions,
    FileSystemSnapshotStatus,
    FileSystemSnapshotTrigger,
    ResourceScope,
    Sandbox,
    SandboxDefaults,
)
from cwsandbox._auth import resolve_auth_metadata
from cwsandbox._defaults import DEFAULT_BASE_URL
from cwsandbox._network import create_channel, parse_grpc_target
from cwsandbox._proto import sandbox_pb2, sandbox_pb2_grpc
from cwsandbox.exceptions import SnapshotNotFoundError, SnapshotNotSupportedError

MOUNT_PATH = "/workspace"


@contextmanager
def skip_if_fss_unsupported() -> Generator[None, None, None]:
    """Skip the test if the org is not enabled for FSS.

    FSS is gated per-organization on the backend; an org not on the allowlist
    gets ``SnapshotNotSupportedError``. Wrapping the FSS calls in this context
    means the test only fails when FSS is actually enabled and the logic runs.
    """
    try:
        yield
    except SnapshotNotSupportedError:
        pytest.skip("Organization is not enabled for file-system snapshots (FSS)")


def _fss_options(**overrides: object) -> FileSystemSnapshotOptions:
    kwargs: dict[str, object] = {"mount_path": MOUNT_PATH, "size": "1Gi"}
    kwargs.update(overrides)
    return FileSystemSnapshotOptions(**kwargs)  # type: ignore[arg-type]


def _wait_until_settled(snapshot_id: str, timeout: float = 300.0) -> FileSystemSnapshot:
    """Poll get_snapshot until the snapshot leaves CREATING."""
    deadline = time.monotonic() + timeout
    while True:
        record = Sandbox.get_snapshot(snapshot_id).result()
        if record.status != FileSystemSnapshotStatus.CREATING or time.monotonic() > deadline:
            return record
        time.sleep(2)


@pytest.fixture
def fss_defaults(sandbox_defaults: SandboxDefaults) -> SandboxDefaults:
    """Defaults with a longer lifetime for snapshot workflows.

    The shared ``sandbox_defaults`` uses a 60s lifetime for fast cleanup, but a
    snapshot needs the source sandbox to stay RUNNING through start + exec +
    archive, which exceeds 60s. Each test still stops its sandboxes promptly
    (via the context manager / finally), so the larger lifetime is only a
    ceiling, not added runtime. The runner pin and tags are preserved.
    """
    return sandbox_defaults.with_overrides(max_lifetime_seconds=600)


def test_snapshot_and_restore(fss_defaults: SandboxDefaults) -> None:
    """Snapshot a seeded mount, then restore it into a fresh sandbox."""
    created_snapshot_id: str | None = None
    with skip_if_fss_unsupported():
        with Sandbox.run(
            "sleep",
            "infinity",
            defaults=fss_defaults,
            file_system_snapshot=_fss_options(),
        ) as source:
            source.exec(["sh", "-c", f"echo restored-content > {MOUNT_PATH}/marker.txt"]).result()
            created_snapshot_id = source.snapshot().result()
            record = Sandbox.get_snapshot(created_snapshot_id).result()
            assert record.status == FileSystemSnapshotStatus.READY
            assert record.source_sandbox_id == source.sandbox_id

        try:
            with Sandbox.run(
                "sleep",
                "infinity",
                defaults=fss_defaults,
                file_system_snapshot=_fss_options(file_system_snapshot_id=created_snapshot_id),
            ) as restored:
                result = restored.exec(["cat", f"{MOUNT_PATH}/marker.txt"]).result()
                assert result.returncode == 0
                assert result.stdout.strip() == "restored-content"
        finally:
            if created_snapshot_id:
                Sandbox.delete_snapshot(created_snapshot_id, missing_ok=True).result()


def test_create_snapshot_returns_record(fss_defaults: SandboxDefaults) -> None:
    """create_snapshot() returns the full record, READY when waited on."""
    created_snapshot_ids: list[str] = []
    with skip_if_fss_unsupported():
        with Sandbox.run(
            "sleep",
            "infinity",
            defaults=fss_defaults,
            file_system_snapshot=_fss_options(),
        ) as source:
            try:
                source.exec(["sh", "-c", f"echo record > {MOUNT_PATH}/record.txt"]).result()

                ready = source.create_snapshot().result()
                created_snapshot_ids.append(ready.file_system_snapshot_id)
                assert ready.file_system_snapshot_id
                assert ready.status == FileSystemSnapshotStatus.READY
                assert ready.source_sandbox_id == source.sandbox_id
                assert ready.trigger == FileSystemSnapshotTrigger.MANUAL
                assert ready.scope == ResourceScope.TENANT_ORG

                pending = source.create_snapshot(wait_for_ready=False).result()
                created_snapshot_ids.append(pending.file_system_snapshot_id)
                assert pending.file_system_snapshot_id
                assert pending.file_system_snapshot_id != ready.file_system_snapshot_id
                assert pending.status in (
                    FileSystemSnapshotStatus.CREATING,
                    FileSystemSnapshotStatus.READY,
                )
                assert pending.source_sandbox_id == source.sandbox_id
                # The backend rejects deleting a CREATING snapshot, and stopping
                # the source mid-archive fails it, so let it settle first.
                settled = _wait_until_settled(pending.file_system_snapshot_id)
                assert settled.status == FileSystemSnapshotStatus.READY
            finally:
                for snapshot_id in created_snapshot_ids:
                    Sandbox.delete_snapshot(snapshot_id, missing_ok=True).result()


def test_snapshot_on_stop(fss_defaults: SandboxDefaults) -> None:
    """stop(snapshot_on_stop=True) captures a snapshot and exposes its ID."""
    created_snapshot_id: str | None = None
    with skip_if_fss_unsupported():
        sandbox = Sandbox.run(
            "sleep",
            "infinity",
            defaults=fss_defaults,
            file_system_snapshot=_fss_options(),
        )
        try:
            sandbox.exec(["sh", "-c", f"echo bye > {MOUNT_PATH}/farewell.txt"]).result()
            sandbox.stop(snapshot_on_stop=True, snapshot_scope=ResourceScope.USER).result()
            created_snapshot_id = sandbox.file_system_snapshot_id
            assert created_snapshot_id, "expected a snapshot ID after snapshot-on-stop"

            fetched = Sandbox.get_snapshot(created_snapshot_id).result()
            assert fetched.file_system_snapshot_id == created_snapshot_id
            assert fetched.scope == ResourceScope.USER
            assert fetched.create_user_id
            assert fetched.status == FileSystemSnapshotStatus.READY
        finally:
            sandbox.stop(missing_ok=True).result()
            if created_snapshot_id:
                Sandbox.delete_snapshot(created_snapshot_id, missing_ok=True).result()


def test_list_get_delete_snapshot(fss_defaults: SandboxDefaults) -> None:
    """Snapshot management: list (filtered), get, and delete."""
    with skip_if_fss_unsupported():
        with Sandbox.run(
            "sleep",
            "infinity",
            defaults=fss_defaults,
            file_system_snapshot=_fss_options(),
        ) as source:
            source.exec(["sh", "-c", f"echo x > {MOUNT_PATH}/x.txt"]).result()
            snapshot_id = source.snapshot(scope="user").result()

        try:
            listed = Sandbox.list_snapshots(
                source_sandbox_id=source.sandbox_id, scope=ResourceScope.USER
            ).result()
            assert [s.file_system_snapshot_id for s in listed] == [snapshot_id]
            assert listed[0].scope == ResourceScope.USER
            shared = Sandbox.list_snapshots(
                source_sandbox_id=source.sandbox_id, scope=ResourceScope.TENANT_ORG
            ).result()
            assert not shared

            # get_snapshot returns the same record.
            fetched = Sandbox.get_snapshot(snapshot_id).result()
            assert fetched.file_system_snapshot_id == snapshot_id
            assert fetched.scope == ResourceScope.USER
            assert fetched.create_user_id == listed[0].create_user_id
        finally:
            Sandbox.delete_snapshot(snapshot_id, missing_ok=True).result()

        # After deletion, get raises SnapshotNotFoundError.
        with pytest.raises(SnapshotNotFoundError):
            Sandbox.get_snapshot(snapshot_id).result()


def test_snapshot_visibility_for_another_user(
    fss_defaults: SandboxDefaults, request: pytest.FixtureRequest
) -> None:
    """Another non-admin user in the same organization can only restore the shared snapshot."""
    if not os.getenv("CWSANDBOX_TEST_PEER_API_KEY"):
        pytest.skip("no second user configured for snapshot isolation")
    peer = fss_defaults.with_overrides(
        auth=AuthHeaders(
            headers={"Authorization": f"Bearer {os.environ['CWSANDBOX_TEST_PEER_API_KEY']}"},
            strategy="api_key",
        )
    )

    def register_cleanup(snapshot_id: str) -> None:
        request.addfinalizer(lambda: Sandbox.delete_snapshot(snapshot_id, missing_ok=True).result())

    with (
        skip_if_fss_unsupported(),
        Sandbox.run(defaults=fss_defaults, file_system_snapshot=_fss_options()) as source,
    ):
        source.write_file(f"{MOUNT_PATH}/marker", b"shared content").result()
        assert source.sandbox_id
        ids = {}
        for scope in (ResourceScope.TENANT_ORG, ResourceScope.USER):
            record = source.create_snapshot(scope=scope, wait_for_ready=False).result()
            assert record.source_sandbox_id == source.sandbox_id
            snapshot_id = record.file_system_snapshot_id
            register_cleanup(snapshot_id)
            settled = _wait_until_settled(snapshot_id)
            assert settled.status == FileSystemSnapshotStatus.READY
            assert settled.scope == scope
            ids[scope] = snapshot_id

    visible = Sandbox.list_snapshots(source_sandbox_id=source.sandbox_id, auth=peer.auth).result()
    assert {item.file_system_snapshot_id for item in visible} == {ids[ResourceScope.TENANT_ORG]}
    with Sandbox.run(
        defaults=peer,
        file_system_snapshot=_fss_options(file_system_snapshot_id=ids[ResourceScope.TENANT_ORG]),
    ) as restored:
        assert restored.read_file(f"{MOUNT_PATH}/marker").result() == b"shared content"
    with pytest.raises(SnapshotNotFoundError):
        with Sandbox.run(
            defaults=peer,
            file_system_snapshot=_fss_options(file_system_snapshot_id=ids[ResourceScope.USER]),
        ) as denied:
            denied.wait()


async def _raw_list_snapshot_sources(source_sandbox_id: str) -> list[tuple[str, str]]:
    """Call ListFileSystemSnapshots directly, bypassing the SDK's client-side filter.

    Returns ``(file_system_snapshot_id, source_sandbox_id)`` for the first page.
    """
    base_url = (os.environ.get("CWSANDBOX_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    target, is_secure = parse_grpc_target(base_url)
    channel = create_channel(target, is_secure)
    try:
        stub = sandbox_pb2_grpc.SandboxServiceStub(channel)  # type: ignore[no-untyped-call]
        response = await stub.ListFileSystemSnapshots(
            sandbox_pb2.ListFileSystemSnapshotsRequest(source_sandbox_id=source_sandbox_id),
            metadata=resolve_auth_metadata(None, base_url=base_url),
            timeout=60,
        )
    finally:
        await channel.close(grace=None)
    return [
        (s.file_system_snapshot_id, s.source_sandbox_id) for s in response.file_system_snapshots
    ]


def test_list_snapshots_filters_by_source(fss_defaults: SandboxDefaults) -> None:
    """The server applies source_sandbox_id, and list_snapshots returns only that source."""
    snapshot_ids: dict[str, str] = {}
    with skip_if_fss_unsupported():
        try:
            for _ in range(2):
                with Sandbox.run(
                    "sleep",
                    "infinity",
                    defaults=fss_defaults,
                    file_system_snapshot=_fss_options(),
                ) as source:
                    source.exec(["sh", "-c", f"echo x > {MOUNT_PATH}/x.txt"]).result()
                    snapshot_ids[source.sandbox_id] = source.snapshot().result()

            (first, first_snapshot), (second, second_snapshot) = snapshot_ids.items()
            listed = Sandbox.list_snapshots(source_sandbox_id=first).result()
            listed_ids = {s.file_system_snapshot_id for s in listed}
            assert first_snapshot in listed_ids
            assert second_snapshot not in listed_ids
            assert all(s.source_sandbox_id == first for s in listed)

            # The SDK also filters on the client, so check the raw RPC to prove
            # the server applied the filter.
            raw = asyncio.run(_raw_list_snapshot_sources(first))
            assert first_snapshot in {snapshot_id for snapshot_id, _ in raw}
            assert all(source == first for _, source in raw)
        finally:
            for snapshot_id in snapshot_ids.values():
                Sandbox.delete_snapshot(snapshot_id, missing_ok=True).result()
