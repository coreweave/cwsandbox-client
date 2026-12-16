# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Shared integration options, retry policy, and GitHub Actions reporting."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cwsandbox.exceptions import SandboxUnavailableError


def _is_disconnect(error: BaseException | None) -> bool:
    # gRPC surfaces socket errors as UNAVAILABLE without a server ErrorInfo reason.
    if not isinstance(error, SandboxUnavailableError) or error.reason is not None:
        return False
    message = str(error).lower()
    return any(
        detail in message for detail in ("connection reset by peer", "socket closed", "broken pipe")
    )


# Opt in only when each attempt owns its resources. A lost response can
# mean the command already ran, so always start the test over.
retry_on_disconnect = pytest.mark.flaky(
    reruns=2,
    reruns_delay=1,
    reruns_delay_backoff_factor=2,
    condition=_is_disconnect,
)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Write recovered tests once, after xdist has collected all worker reports."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary or hasattr(terminalreporter.config, "workerinput"):
        return

    errors = {report.nodeid for report in terminalreporter.getreports("error")}
    recovered = sorted(
        f"- `{report.nodeid}` passed on attempt {report.rerun + 1}\n"
        for report in terminalreporter.getreports("passed")
        if getattr(report, "rerun", 0) and report.nodeid not in errors
    )
    if recovered:
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write("### Integration tests that passed on retry\n\n")
            output.writelines(recovered)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register CWSandbox integration test options.

    The default for ``--cwsandbox-runner-ids`` is ``None`` (the sentinel for
    "flag not passed"), which is distinct from ``""`` ("flag passed empty,
    clear the env var").
    """
    group = parser.getgroup("cwsandbox", "CWSandbox integration tests")
    group.addoption(
        "--cwsandbox-runner-ids",
        action="store",
        default=None,
        metavar="RUNNER_IDS",
        help=(
            "Comma-separated runner IDs to pin e2e sandboxes to. Overrides "
            "CWSANDBOX_TEST_RUNNER_IDS. Pass empty (--cwsandbox-runner-ids=) "
            "to clear the env var and auto-schedule."
        ),
    )
