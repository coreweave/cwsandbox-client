# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Run CLI commands in their own process to isolate their global auth settings."""

import subprocess
import sys


def cli(*args: str, expected_exit: int = 0) -> bytes:
    # Use the same install and identity as the SDK that created these resources.
    command = [sys.executable, "-m", "cwsandbox", "--auth", "coreweave_api_key"]
    result = subprocess.run([*command, *args], capture_output=True, timeout=60)
    assert result.returncode == expected_exit, result.stderr.decode(errors="replace")
    return result.stdout
