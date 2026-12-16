# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Verify create options by observing the running workload."""

import os
from uuid import uuid4

import pytest

from cwsandbox import (
    ImagePullCredentials,
    ObjectStorageAccess,
    Sandbox,
    SandboxDefaults,
    SandboxNotFoundError,
    Secret,
    SecurityContext,
)
from tests.integration.conftest import retry_on_disconnect

pytestmark = retry_on_disconnect


def test_mounted_file_and_security_context(sandbox_defaults: SandboxDefaults) -> None:
    payload = b"\x00mount\xff\n"
    path = "/etc/sdk-test/input.bin"
    with Sandbox.run(
        defaults=sandbox_defaults,
        mounted_files=[{"mount_path": path, "file_content": payload}],
        environment_variables={"SDK_TEST": "configured"},
        working_dir="/tmp",
        security_context=SecurityContext(
            run_as_user=1000, run_as_group=1000, allow_privilege_escalation=False
        ),
        create_retry_budget_seconds=10,
        poll_retry_budget_seconds=10,
    ) as sandbox:
        result = sandbox.exec(["sh", "-c", "id -u && id -g && pwd && printenv SDK_TEST"]).result()
        assert result.returncode == 0
        assert result.stdout.splitlines() == ["1000", "1000", "/tmp", "configured"]
        assert sandbox.read_file(path).result() == payload


def test_missing_template_reports_reason(sandbox_defaults: SandboxDefaults) -> None:
    runners = sandbox_defaults.runner_ids
    with pytest.raises(SandboxNotFoundError) as exc:
        with Sandbox.run_from_template(
            str(uuid4()),
            defaults=sandbox_defaults,
            runner_ids=list(runners) if runners else None,
            max_lifetime_seconds=sandbox_defaults.max_lifetime_seconds,
        ) as sandbox:
            sandbox.wait()
    assert exc.value.reason == "CWSANDBOX_SANDBOX_TEMPLATE_NOT_FOUND"


def test_template_container_override(sandbox_defaults: SandboxDefaults) -> None:
    template_id = os.getenv("CWSANDBOX_TEST_TEMPLATE_ID")
    if not template_id:
        pytest.skip("no test template configured")
    tag = f"template-{uuid4().hex[:12]}"
    # Templates inherit placement and lifetime from the template unless overridden.
    runners = sandbox_defaults.runner_ids
    with Sandbox.run_from_template(
        template_id,
        "infinity",
        command="sleep",
        container_image="python:3.11",
        defaults=sandbox_defaults,
        runner_ids=list(runners) if runners else None,
        max_lifetime_seconds=sandbox_defaults.max_lifetime_seconds,
        environment_variables={"TEMPLATE_MARKER": tag},
        tags=[tag],
    ) as sandbox:
        assert sandbox.exec(["printenv", "TEMPLATE_MARKER"]).result().stdout.strip() == tag
        if runners:
            assert sandbox.runner_id in runners
        listed = Sandbox.list(tags=[tag]).result()
        assert [entry.sandbox_id for entry in listed] == [sandbox.sandbox_id]


def test_secret_environment_mapping(sandbox_defaults: SandboxDefaults) -> None:
    """Verify a dedicated nonempty test secret without printing its contents."""
    store = os.getenv("CWSANDBOX_TEST_SECRET_STORE")
    name = os.getenv("CWSANDBOX_TEST_SECRET_NAME")
    if not name:
        pytest.skip("no test secret configured")
    assert store and name, "configure both test secret variables"
    secret = Secret(store=store, name=name, env_var="SDK_TEST_SECRET")
    with Sandbox.run(defaults=sandbox_defaults, secrets=[secret]) as sandbox:
        result = sandbox.exec(["sh", "-c", 'test -n "$SDK_TEST_SECRET"']).result()
        assert result.returncode == 0


def test_object_storage_read_only_injection(sandbox_defaults: SandboxDefaults) -> None:
    """Inspect the workload's credential configuration without fetching a credential."""
    bucket = os.getenv("CWSANDBOX_TEST_BUCKET")
    if not bucket:
        pytest.skip("no test bucket configured")
    storage = ObjectStorageAccess(buckets=[bucket], permission="read")
    with Sandbox.run(defaults=sandbox_defaults, object_storage_access=storage) as sandbox:
        check = (
            'test -n "$AWS_CONTAINER_CREDENTIALS_FULL_URI" && '
            'test -s "$AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"'
        )
        assert sandbox.exec(["sh", "-c", check]).result().returncode == 0


def test_private_image_credentials(sandbox_defaults: SandboxDefaults) -> None:
    """Pull a dedicated private image with a credential reference from the test store."""
    image = os.getenv("CWSANDBOX_TEST_PRIVATE_IMAGE")
    name = os.getenv("CWSANDBOX_TEST_PULL_SECRET")
    if not image and not name:
        pytest.skip("no private test image configured")
    store = os.getenv("CWSANDBOX_TEST_SECRET_STORE")
    assert image and name and store, "configure a private image, pull secret and secret store"
    registry, separator, _ = image.partition("/")
    assert separator, "private test image must include the registry host"
    credentials = ImagePullCredentials(registry=registry, store=store, name=name)
    with Sandbox.run(
        "sleep",
        "300",
        defaults=sandbox_defaults,
        container_image=image,
        image_pull_credentials=credentials,
    ) as sandbox:
        assert sandbox.exec(["echo", "ready"]).result().stdout.strip() == "ready"
