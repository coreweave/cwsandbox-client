# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Volume management and attachment through the public SDK."""

import os
from collections.abc import Iterator
from uuid import uuid4

import pytest

from cwsandbox import (
    CWSandboxError,
    ManagedVolumeSource,
    PvcVolumeSource,
    RegisteredVolumeOptions,
    Sandbox,
    SandboxDefaults,
    Volume,
    VolumeInUseError,
    VolumeLocality,
    VolumeNotFoundError,
    VolumeState,
    VolumeTypeNotSupportedError,
)


def _volume_id() -> str:
    return f"sdk-e2e-{uuid4().hex[:16]}"


def test_volume_lookup_and_filter() -> None:
    """Read access and error mapping also work for callers without admin rights."""
    with pytest.raises(VolumeNotFoundError) as exc:
        Volume.get(_volume_id()).result()
    assert exc.value.reason == "CWSANDBOX_VOLUME_NOT_FOUND"
    ready = Volume.list(states=[VolumeState.READY]).result()
    assert all(volume.state == VolumeState.READY for volume in ready)


@pytest.fixture
def managed_volume() -> Iterator[Volume]:
    volume_id = _volume_id()
    try:
        volume = Volume.create(
            volume_id,
            source=ManagedVolumeSource(),
            description="SDK integration test",
            request_id=str(uuid4()),
        ).result()
    except CWSandboxError as exc:
        # Only explicit capability denials on initial registration are optional.
        if exc.reason == "CWSANDBOX_PERMISSION_DENIED" and (
            "volume registration requires the sandbox_admin action" in str(exc)
            or "bucket volumes are not enabled for this organization" in str(exc)
        ):
            pytest.skip("managed volume registration is unavailable to this identity")
        if isinstance(exc, VolumeTypeNotSupportedError) and "volumes are not enabled" in str(exc):
            pytest.skip("volumes disabled for this organization")
        if (
            exc.reason == "CWSANDBOX_PRECONDITION_FAILED"
            and "managed storage is not configured" in str(exc)
        ):
            pytest.skip("managed storage is not configured")
        raise
    try:
        assert volume.volume_id == volume_id
        yield volume.wait_until_ready(timeout=60).result()
    finally:
        volume.delete(allow_missing=True).result()


def test_managed_volume_lifecycle(managed_volume: Volume) -> None:
    volume = managed_volume
    volume_id = volume.volume_id
    assert volume.state == VolumeState.READY
    assert volume.locality == VolumeLocality.GLOBAL
    assert volume.managed is not None and volume.pvc is None
    assert volume.description == "SDK integration test"
    assert volume.attached_sandbox_count == 0

    updated = volume.update(description="updated").result()
    assert updated.description == "updated"
    assert Volume.get(volume.volume_id).result().description == "updated"
    volume.validate().result()
    volume.wait_until_ready(timeout=60).result()
    ready = Volume.list(states=[VolumeState.READY]).result()
    assert [v.description for v in ready if v.volume_id == volume.volume_id] == ["updated"]
    volume.delete().result()
    # A successful retry can return the original handle after deletion finished.
    try:
        current = Volume.get(volume_id).result()
    except VolumeNotFoundError:
        return
    assert current.state == VolumeState.DELETING


def test_managed_volume_persists_across_sandboxes(
    managed_volume: Volume,
    sandbox_defaults: SandboxDefaults,
) -> None:
    volume_id = managed_volume.volume_id
    mount = RegisteredVolumeOptions(name="data", volume_id=volume_id, mount_path="/data")
    payload = uuid4().hex.encode()
    with Sandbox.run(defaults=sandbox_defaults, volumes=[mount]) as writer:
        writer.wait()
        assert writer.sandbox_id
        writer.write_file("/data/marker", payload).result()
        assert Volume.get(volume_id).result().attached_sandbox_count == 1
        with pytest.raises(VolumeInUseError):
            managed_volume.delete().result()
        discovered = Sandbox.from_id(writer.sandbox_id).result()
        assert discovered.attached_volume_ids == (volume_id,)
        listed = Sandbox.list(volume_ids=[volume_id]).result()
        page = Sandbox.list_page(volume_ids=[volume_id], page_size=1).result()
        for matches in (listed, page.sandboxes):
            assert [item.sandbox_id for item in matches] == [writer.sandbox_id]
            assert matches[0].attached_volume_ids == (volume_id,)
        assert not Sandbox.list(volume_ids=[_volume_id()]).result()

    assert Volume.get(volume_id).result().attached_sandbox_count == 0
    readonly = RegisteredVolumeOptions(
        name="data",
        volume_id=volume_id,
        mount_path="/data",
        read_only=True,
    )
    with Sandbox.run(defaults=sandbox_defaults, volumes=[readonly]) as reader:
        assert reader.read_file("/data/marker").result() == payload
        assert reader.exec(["touch", "/data/write-denied"]).result().returncode != 0


def test_register_read_only_pvc(
    configured_runner_ids: tuple[str, ...] | None,
    sandbox_defaults: SandboxDefaults,
) -> None:
    """Use only a dedicated test claim. Deleting the registration leaves the claim intact."""
    runner = os.getenv("CWSANDBOX_TEST_VOLUME_RUNNER_ID")
    namespace = os.getenv("CWSANDBOX_TEST_VOLUME_NAMESPACE")
    claim = os.getenv("CWSANDBOX_TEST_VOLUME_CLAIM")
    if not any((runner, namespace, claim)):
        pytest.skip("no test PVC configured")
    assert runner and namespace and claim, "set all three CWSANDBOX_TEST_VOLUME_* variables"
    if configured_runner_ids and runner not in configured_runner_ids:
        pytest.skip("test PVC runner is outside the configured runner list")
    source = PvcVolumeSource(runner_id=runner, namespace=namespace, claim_name=claim)
    volume = Volume.create(_volume_id(), source=source, read_only=True).result()
    try:
        volume.wait_until_ready(timeout=60).result()
        assert volume.locality == VolumeLocality.CLUSTER_LOCAL
        assert volume.pvc is not None and volume.pvc.claim_name == claim
        assert volume.read_only
        registered = Volume.list(runner_ids=[runner]).result()
        assert volume.volume_id in {v.volume_id for v in registered}
        mount = RegisteredVolumeOptions(
            name="pvc",
            volume_id=volume.volume_id,
            mount_path="/data",
            read_only=True,
        )
        defaults = sandbox_defaults.with_overrides(runner_ids=(runner,))
        with Sandbox.run(defaults=defaults, volumes=[mount]) as sandbox:
            assert sandbox.exec(["mountpoint", "-q", "/data"]).result().returncode == 0
            check = "import os; print(bool(os.statvfs('/data').f_flag & os.ST_RDONLY))"
            assert sandbox.exec(["python", "-c", check]).result().stdout.strip() == "True"
    finally:
        volume.delete(allow_missing=True).result()
