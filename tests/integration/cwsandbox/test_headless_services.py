# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Integration tests for headless_services.

Set CWSANDBOX_API_KEY (and optionally CWSANDBOX_BASE_URL) before running.
"""

from __future__ import annotations

import time
from urllib.parse import urlsplit

import pytest

from cwsandbox import (
    Sandbox,
    SandboxDefaults,
    SandboxValidationError,
    Service,
    ServiceVisibility,
    list_runners,
)
from tests.integration.conftest import retry_on_disconnect
from tests.integration.cwsandbox.conftest import _SESSION_TAG

pytestmark = retry_on_disconnect

_OWN_ADDRESS = "import socket; print(socket.gethostbyname(socket.gethostname()))"


@pytest.mark.parametrize("headless", [True, False])
def test_headless_services_read_back_and_service_url(
    sandbox_defaults: SandboxDefaults, headless: bool
) -> None:
    """The value reads back; headless URLs point at the sandbox's own address."""
    if not list_runners(service_visibility=ServiceVisibility.CUSTOM.value):
        pytest.skip("No runner supports CUSTOM service visibility")
    defaults = sandbox_defaults.with_overrides(max_lifetime_seconds=300)
    service = Service(port=8080, name="http", visibility=ServiceVisibility.CUSTOM)

    with Sandbox.run(defaults=defaults, services=[service], headless_services=headless) as sandbox:
        assert sandbox.headless_services is headless
        sandbox.wait()

        deadline = time.monotonic() + 60.0
        while not sandbox.service_urls and time.monotonic() < deadline:
            time.sleep(1)
            sandbox.get_status()
        assert sandbox.service_urls, "service_urls stayed empty for 60s"
        host = urlsplit(sandbox.service_urls[0][2]).hostname
        own_address = sandbox.exec(["python", "-c", _OWN_ADDRESS]).result().stdout.strip()
        assert (host == own_address) is headless
        assert sandbox.headless_services is headless

        assert Sandbox.from_id(sandbox.sandbox_id).result().headless_services is headless
        listed = [
            s
            for s in Sandbox.list(tags=[_SESSION_TAG]).result()
            if s.sandbox_id == sandbox.sandbox_id
        ]
        assert [s.headless_services for s in listed] == [headless]


def test_headless_services_rejects_public_service_without_endpoint(
    sandbox_defaults: SandboxDefaults,
) -> None:
    """The backend rejects headless with a PUBLIC service that has no endpoint."""
    service = Service(port=8080, name="http", visibility=ServiceVisibility.PUBLIC)

    with pytest.raises(SandboxValidationError) as exc_info:
        Sandbox.run(defaults=sandbox_defaults, services=[service], headless_services=True)

    assert exc_info.value.reason == "CWSANDBOX_INVALID_REQUEST"
    assert [v.field for v in exc_info.value.field_violations] == ["spec.headless_services"]
