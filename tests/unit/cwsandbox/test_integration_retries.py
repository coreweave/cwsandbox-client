# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Exercise the integration retry policy without creating real sandboxes."""

from pathlib import Path

import pytest

from cwsandbox.exceptions import SandboxTimeoutError, SandboxUnavailableError
from tests.integration import conftest as integration

pytest_plugins = ["pytester"]


@pytest.mark.parametrize(
    "error",
    [
        AssertionError("Connection reset by peer"),
        SandboxTimeoutError("timed out"),
        SandboxUnavailableError("backend unavailable"),
        SandboxUnavailableError("Socket closed", reason="CWSANDBOX_BACKEND_UNAVAILABLE"),
    ],
)
def test_only_transport_disconnects_qualify(error: Exception) -> None:
    assert not integration._is_disconnect(error)


def test_retry_isolation_and_summary(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = pytester.path / "summary.md"
    summary.write_text("Earlier results\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    pytester.makeconftest(Path(integration.__file__).read_text())
    pytester.makepyfile(
        test_retry="""
        from types import SimpleNamespace
        import pytest
        import pytest_rerunfailures
        from cwsandbox.exceptions import SandboxUnavailableError
        from conftest import retry_on_disconnect

        delays = []
        pytest_rerunfailures.time = SimpleNamespace(sleep=delays.append)
        attempts = []

        @pytest.fixture
        def sandbox():
            attempts.append("start")
            yield
            attempts.append("stop")

        @retry_on_disconnect
        def test_recovered(sandbox):
            if len(attempts) < 5:
                raise SandboxUnavailableError(
                    "Service unavailable: recvmsg:Connection reset by peer"
                )
            assert attempts == ["start", "stop", "start", "stop", "start"]
            assert delays[-2:] == [1, 2]

        @retry_on_disconnect
        def test_exhausted():
            raise SandboxUnavailableError("Socket closed")

        @retry_on_disconnect
        def test_assertion():
            assert False

        def test_unmarked():
            raise SandboxUnavailableError("Socket closed")
        """
    )
    result = pytester.runpytest_subprocess("-n", "2", "-q", timeout=30)
    result.assert_outcomes(passed=1, failed=3)
    result.stdout.fnmatch_lines(["*4 rerun*"])
    assert summary.read_text().splitlines() == [
        "Earlier results",
        "### Integration tests that passed on retry",
        "",
        "- `test_retry.py::test_recovered` passed on attempt 3",
    ]
