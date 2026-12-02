# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Integration test for Sandbox.purge.

Purge stops every matching sandbox the caller can reach, so this test only
purges by a tag that is unique to the run, previews with a dry run first, and
never uses purge_all.

Set CWSANDBOX_API_KEY (and optionally CWSANDBOX_BASE_URL) before running.
"""

from __future__ import annotations

import time
import uuid

from cwsandbox import Sandbox, SandboxDefaults, SandboxStatus

_STOPPING_OR_TERMINAL = {
    SandboxStatus.TERMINATING,
    SandboxStatus.COMPLETED,
    SandboxStatus.FAILED,
    SandboxStatus.TERMINATED,
}


def _wait_for_stopping(sandbox: Sandbox, timeout: float = 30.0) -> SandboxStatus:
    deadline = time.monotonic() + timeout
    status = sandbox.get_status()
    while status not in _STOPPING_OR_TERMINAL and time.monotonic() < deadline:
        time.sleep(1)
        status = sandbox.get_status()
    return status


def test_purge_by_unique_tag(sandbox_defaults: SandboxDefaults) -> None:
    """A dry run counts this run's sandboxes and stops nothing; a purge stops them."""
    run_tag = f"purge-run-{uuid.uuid4().hex}"
    defaults = sandbox_defaults.with_overrides(
        tags=sandbox_defaults.merge_tags([run_tag]),
        max_lifetime_seconds=300,
    )
    created: list[Sandbox] = []
    try:
        for _ in range(2):
            created.append(Sandbox.run(defaults=defaults))
        for sandbox in created:
            sandbox.wait()

        preview = Sandbox.purge([run_tag], dry_run=True).result()
        assert preview.purge_count == 2
        assert preview.failed_sandbox_ids == ()
        for sandbox in created:
            assert sandbox.get_status() == SandboxStatus.RUNNING

        result = Sandbox.purge([run_tag]).result()
        assert result.purge_count == 2
        assert result.failed_sandbox_ids == ()
        for sandbox in created:
            assert _wait_for_stopping(sandbox) in _STOPPING_OR_TERMINAL

        # Stopping sandboxes are skipped, so nothing is left to purge.
        assert Sandbox.purge([run_tag], dry_run=True).result().purge_count == 0
    finally:
        for sandbox in created:
            sandbox.stop(missing_ok=True).result()
