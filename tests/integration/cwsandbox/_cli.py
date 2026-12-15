# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Run CLI commands in their own process to isolate their global auth settings."""

import os
import subprocess


def cli(*args: str, expected_exit: int = 0) -> bytes:
    command = ["cwsandbox"]
    auth = os.environ.get("CWSANDBOX_AUTH")
    if not auth and os.environ.get("CWSANDBOX_API_KEY"):
        auth = "coreweave_api_key"
    if auth:
        command.extend(["--auth", auth])
    result = subprocess.run([*command, *args], capture_output=True, timeout=60)
    assert result.returncode == expected_exit, result.stderr.decode(errors="replace")
    return result.stdout
