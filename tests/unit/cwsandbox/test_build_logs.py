# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client

"""Unit tests for Sandbox.get_build_logs and BuildLogs (Compose build logs)."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from google.protobuf import duration_pb2, timestamp_pb2
from google.rpc import error_details_pb2, status_pb2

from cwsandbox import BuildLogs, Sandbox, SandboxStatus
from cwsandbox._proto import sandbox_pb2
from cwsandbox._sandbox import _Terminal
from cwsandbox.exceptions import (
    SandboxError,
    SandboxNotFoundError,
    SandboxNotRunningError,
    SandboxUnavailableError,
)

_UUID = "6f1c1f9e-3b0a-4c55-9d1e-0a6c2b7e9f10"
_SIGNATURE = "sekret-signature-0123456789abcdef"
_QUERY = f"X-Amz-Credential=key%2F20261130&X-Amz-Signature={_SIGNATURE}"
_EXPIRES = datetime(2026, 11, 30, 12, 5, tzinfo=UTC)
_LOG = b"#5 [build 2/3] RUN make\nmake: *** [all] Error 2 \xff\n"


def _presigned(base: str, path: str = "/log") -> str:
    return f"{base}{path}?{_QUERY}"


def _rpc_error(
    code: grpc.StatusCode,
    reason: str,
    *,
    message: str = "boom",
    metadata: dict[str, str] | None = None,
    retry_seconds: int | None = None,
) -> grpc.RpcError:
    status = status_pb2.Status(code=code.value[0], message=message)
    status.details.add().Pack(
        error_details_pb2.ErrorInfo(reason=reason, domain="cwsandbox.com", metadata=metadata)
    )
    if retry_seconds is not None:
        status.details.add().Pack(
            error_details_pb2.RetryInfo(retry_delay=duration_pb2.Duration(seconds=retry_seconds))
        )
    status_bytes = status.SerializeToString()

    class _Err(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return code

        def details(self) -> str:
            return message

        def trailing_metadata(self) -> tuple[tuple[str, bytes], ...]:
            return (("grpc-status-details-bin", status_bytes),)

    return _Err()


def _sandbox(*, sandbox_id: str | None = _UUID) -> Sandbox:
    sandbox = Sandbox(command="sleep", args=["infinity"], request_timeout_seconds=42.0)
    if sandbox_id is not None:
        sandbox._sandbox_id = sandbox_id
        sandbox._state = _Terminal(sandbox_id=sandbox_id, status=SandboxStatus.FAILED)
    return sandbox


@contextlib.contextmanager
def _rpc(stub: MagicMock) -> Iterator[MagicMock]:
    """Route the channel get_build_logs opens to ``stub``; yield that channel."""
    channel = MagicMock()
    channel.close = AsyncMock()
    with (
        patch("cwsandbox._sandbox.parse_grpc_target", return_value=("test:443", True)),
        patch("cwsandbox._sandbox.create_channel", return_value=channel),
        patch("cwsandbox._sandbox.sandbox_pb2_grpc.SandboxServiceStub", return_value=stub),
    ):
        yield channel


def _get_build_logs(stub: MagicMock, service: str = "api") -> BuildLogs:
    with _rpc(stub):
        return _sandbox().get_build_logs(service).result()


def _response(url: str, *, expire: datetime | None = _EXPIRES) -> Any:
    response = sandbox_pb2.GetSandboxBuildLogsResponse(url=url)
    if expire is not None:
        response.expire_time.CopyFrom(timestamp_pb2.Timestamp(seconds=int(expire.timestamp())))
    return response


def _stub(response: Any = None, *, error: grpc.RpcError | None = None) -> MagicMock:
    stub = MagicMock()
    stub.GetSandboxBuildLogs = (
        AsyncMock(side_effect=error) if error else AsyncMock(return_value=response)
    )
    return stub


class _LogServer:
    """Local stand-in for object storage; records every request it gets."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.requests.append((self.path, dict(self.headers.items())))
                route = self.path.split("?", 1)[0]
                if route == "/log":
                    self._reply(200, _LOG)
                elif route == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", f"/elsewhere?{_QUERY}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    # Object storage error bodies can echo the request.
                    self._reply(403, f"<Error>AccessDenied {self.path}</Error>".encode())

            def _reply(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def log_server() -> Iterator[_LogServer]:
    server = _LogServer()
    yield server
    server.close()


def _assert_no_url(text: str, url: str) -> None:
    assert url not in text
    assert _SIGNATURE not in text


class TestGetBuildLogsRequest:
    def test_maps_request_and_response(self, mock_api_key: str) -> None:
        url = _presigned("https://storage.example.com")
        stub = _stub(_response(url))

        logs = _get_build_logs(stub)

        stub.GetSandboxBuildLogs.assert_awaited_once()
        call = stub.GetSandboxBuildLogs.await_args
        assert call.args[0] == sandbox_pb2.GetSandboxBuildLogsRequest(
            sandbox_id=_UUID, service="api"
        )
        assert call.kwargs["timeout"] == 42.0
        assert call.kwargs["metadata"] == (("authorization", f"Bearer {mock_api_key}"),)
        assert logs == BuildLogs(url=url, expire_time=_EXPIRES)

    def test_expire_time_is_utc_datetime(self) -> None:
        logs = _get_build_logs(_stub(_response("https://storage.example.com/log")))

        assert logs.expire_time == _EXPIRES
        assert logs.expire_time is not None
        assert logs.expire_time.utcoffset() == timedelta(0)

    def test_missing_expire_time_is_none(self) -> None:
        logs = _get_build_logs(_stub(_response("https://storage.example.com/log", expire=None)))

        assert logs.expire_time is None

    async def test_awaitable(self) -> None:
        with _rpc(_stub(_response("https://storage.example.com/log"))):
            logs = await _sandbox().get_build_logs("api")

        assert isinstance(logs, BuildLogs)

    @pytest.mark.parametrize("fails", [False, True])
    def test_closes_its_channel(self, fails: bool) -> None:
        """A stopped sandbox's channel is not reopened, and the call's own is closed."""
        stub = (
            _stub(error=_rpc_error(grpc.StatusCode.NOT_FOUND, "CWSANDBOX_BUILD_LOGS_NOT_FOUND"))
            if fails
            else _stub(_response("https://storage.example.com/log"))
        )
        sandbox = _sandbox()

        with _rpc(stub) as channel, contextlib.suppress(SandboxNotFoundError):
            sandbox.get_build_logs("api").result()

        channel.close.assert_awaited_once()
        assert sandbox._channel is None

    def test_empty_service_rejected_before_rpc(self) -> None:
        stub = _stub(_response("https://storage.example.com/log"))

        with _rpc(stub), pytest.raises(ValueError, match="service"):
            _sandbox().get_build_logs("")
        stub.GetSandboxBuildLogs.assert_not_called()

    def test_unstarted_sandbox_raises_without_rpc(self) -> None:
        stub = _stub(_response("https://storage.example.com/log"))

        with _rpc(stub), pytest.raises(SandboxNotRunningError, match="has not been started"):
            _sandbox(sandbox_id=None).get_build_logs("api").result()
        stub.GetSandboxBuildLogs.assert_not_called()


class TestGetBuildLogsErrors:
    def test_not_found(self) -> None:
        message = "no failed build logs for this sandbox and service"
        stub = _stub(
            error=_rpc_error(
                grpc.StatusCode.NOT_FOUND, "CWSANDBOX_BUILD_LOGS_NOT_FOUND", message=message
            )
        )

        with pytest.raises(SandboxNotFoundError) as excinfo:
            _get_build_logs(stub)

        err = excinfo.value
        assert err.reason == "CWSANDBOX_BUILD_LOGS_NOT_FOUND"
        assert err.sandbox_id == _UUID
        # The server's wording, not "Sandbox '<id>' not found": the sandbox may exist.
        assert message in str(err)
        assert "'api'" in str(err)

    def test_pending_is_unavailable_with_retry_delay(self) -> None:
        stub = _stub(
            error=_rpc_error(
                grpc.StatusCode.UNAVAILABLE, "CWSANDBOX_BUILD_LOGS_PENDING", retry_seconds=5
            )
        )

        with pytest.raises(SandboxUnavailableError) as excinfo:
            _get_build_logs(stub)

        assert excinfo.value.reason == "CWSANDBOX_BUILD_LOGS_PENDING"
        assert excinfo.value.retry_delay == timedelta(seconds=5)
        stub.GetSandboxBuildLogs.assert_awaited_once()

    @pytest.mark.parametrize(
        ("code", "reason", "metadata"),
        [
            (
                grpc.StatusCode.FAILED_PRECONDITION,
                "CWSANDBOX_BUILD_LOGS_UNAVAILABLE",
                {"capture_error": "capture_unavailable", "archive_error": "archive_missing"},
            ),
            (grpc.StatusCode.FAILED_PRECONDITION, "CWSANDBOX_BUILD_LOGS_EXPIRED", {}),
            (grpc.StatusCode.UNIMPLEMENTED, "CWSANDBOX_NOT_IMPLEMENTED", {}),
        ],
    )
    def test_terminal_reasons_are_sandbox_error(
        self, code: grpc.StatusCode, reason: str, metadata: dict[str, str]
    ) -> None:
        stub = _stub(error=_rpc_error(code, reason, metadata=metadata))

        with pytest.raises(SandboxError) as excinfo:
            _get_build_logs(stub)

        assert type(excinfo.value) is SandboxError
        assert excinfo.value.reason == reason
        assert excinfo.value.metadata == metadata
        assert excinfo.value.retry_delay is None


class TestBuildLogsRedaction:
    def test_repr_str_and_format_redact_url(self) -> None:
        url = _presigned("https://storage.example.com")
        logs = BuildLogs(url=url, expire_time=_EXPIRES)

        for text in (repr(logs), str(logs), f"{logs}", format(logs), repr([logs])):
            _assert_no_url(text, url)
            assert "<redacted>" in text
        assert repr(_EXPIRES) in repr(logs)
        assert logs.url == url

    def test_nothing_logs_the_url(
        self, caplog: pytest.LogCaptureFixture, log_server: _LogServer
    ) -> None:
        caplog.set_level(logging.DEBUG)
        url = _presigned(log_server.base)
        bad_url = _presigned(log_server.base, "/expired")
        logs = _get_build_logs(_stub(_response(url)))
        logging.getLogger("cwsandbox").info("got %s", logs)
        logs.read().result()
        with pytest.raises(SandboxError):
            BuildLogs(url=bad_url).read().result()

        assert caplog.records
        for record in caplog.records:
            _assert_no_url(record.getMessage(), url)
            _assert_no_url(record.getMessage(), bad_url)

    @pytest.mark.parametrize(
        ("path", "failure"),
        [("/expired", "HTTP 403"), ("/redirect", "HTTP 302")],
    )
    def test_http_failure_hides_url(self, log_server: _LogServer, path: str, failure: str) -> None:
        url = _presigned(log_server.base, path)

        with pytest.raises(SandboxError) as excinfo:
            BuildLogs(url=url).read().result()

        err = excinfo.value
        assert failure in str(err)
        _assert_no_url(str(err), url)
        _assert_no_url(repr(err.args), url)
        # No urllib error (which holds the URL) is chained.
        assert err.__cause__ is None
        assert err.__context__ is None

    @pytest.mark.parametrize(
        "url",
        [
            f"file:///etc/passwd?{_QUERY}",
            f"https://storage.example.com/log?{_QUERY}\r\nX: y",
            f"http://127.0.0.1:1/log?{_QUERY}",
        ],
        ids=["non-http-scheme", "control-chars", "connection-refused"],
    )
    def test_local_failure_hides_url(self, url: str) -> None:
        with pytest.raises(SandboxError) as excinfo:
            BuildLogs(url=url).read(timeout_seconds=5).result()

        err = excinfo.value
        _assert_no_url(str(err), url)
        assert err.__cause__ is None
        assert err.__context__ is None


class TestBuildLogsRead:
    def test_reads_text_without_sdk_credentials(
        self, log_server: _LogServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CWSANDBOX_API_KEY", "api-key")
        monkeypatch.setenv("WANDB_API_KEY", "wandb-key")
        url = _presigned(log_server.base)

        text = BuildLogs(url=url, expire_time=_EXPIRES).read().result()

        assert text == _LOG.decode("utf-8", errors="replace")
        assert "�" in text
        [(path, headers)] = log_server.requests
        assert path == f"/log?{_QUERY}"
        lowered = {name.lower() for name in headers}
        assert not lowered & {"authorization", "x-api-key", "x-wandb-api-key", "cookie"}

    async def test_awaitable(self, log_server: _LogServer) -> None:
        text = await BuildLogs(url=_presigned(log_server.base)).read()

        assert text.startswith("#5 [build 2/3]")

    def test_does_not_follow_redirect(self, log_server: _LogServer) -> None:
        with pytest.raises(SandboxError, match="HTTP 302"):
            BuildLogs(url=_presigned(log_server.base, "/redirect")).read().result()

        assert [path.split("?", 1)[0] for path, _ in log_server.requests] == ["/redirect"]

    def test_default_timeout(self) -> None:
        with patch("cwsandbox._types._download_build_log", return_value="ok") as download:
            assert BuildLogs(url="https://storage.example.com/log").read().result() == "ok"

        download.assert_called_once_with("https://storage.example.com/log", 300.0)
