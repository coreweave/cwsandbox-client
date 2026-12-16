# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Exercise the installed CLI against an SDK-created sandbox."""

import json
from pathlib import Path
from uuid import uuid4

from cwsandbox import Sandbox, SandboxDefaults
from tests.integration.cwsandbox._cli import cli


def test_cli_discovery_files_and_exit_code(
    sandbox_defaults: SandboxDefaults, tmp_path: Path
) -> None:
    tag = f"cli-{uuid4().hex[:12]}"
    with Sandbox.run(defaults=sandbox_defaults, tags=[tag]) as sandbox:
        sandbox.wait()
        sid = sandbox.sandbox_id
        assert sid
        assert json.loads(cli("get", sid, "-o", "json"))["sandbox_id"] == sid
        rows = json.loads(cli("ls", "--tag", tag, "-o", "json"))
        assert [row["sandbox_id"] for row in rows] == [sid]

        local = tmp_path / "data.bin"
        local.write_bytes(b"\x00\xffroundtrip\n")
        remote = "/tmp/data.bin"
        cli("files", "write", sid, remote, str(local))
        assert cli("files", "read", sid, remote) == local.read_bytes()
        assert cli("exec", sid, "--", "sh", "-c", "printf done; exit 7", expected_exit=7) == b"done"

        cli("stop", sid)
        assert not Sandbox.list(tags=[tag]).result()
        cli("delete", sid, "--missing-ok")
