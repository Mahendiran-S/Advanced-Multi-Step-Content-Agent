"""Unit tests for tools/tool_logger.py and tools/research_tools.py."""

from __future__ import annotations

from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

import config
from tools.research_tools import MAX_RESPONSE_BYTES, fetch_page, web_search
from tools.tool_logger import log_tool_call, read_tool_logs


def _public_addrinfo(ip: str = "93.184.216.34") -> list:
    """Return a mock socket.getaddrinfo result for a public IP."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))]


def _make_stream_response(
    body: bytes = b"<html><head><title>Nike Demo</title></head><body><p>Hello Nike.</p></body></html>",
    content_type: str = "text/html; charset=utf-8",
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    chunk_size: int = 8192,
) -> MagicMock:
    """Build a mock requests.Response supporting headers and iter_content streaming."""
    resp = MagicMock()
    resp.status_code = status_code
    merged_headers = {"Content-Type": content_type}
    if headers:
        merged_headers.update(headers)
    resp.headers = merged_headers
    resp.encoding = "utf-8"
    resp.raise_for_status.return_value = None
    chunks = [body[i : i + chunk_size] for i in range(0, len(body), chunk_size)] or [b""]
    resp.iter_content.return_value = iter(chunks)
    return resp


class TestToolLogger(unittest.TestCase):
    """Verify tool logging for success, failure, and secret redaction."""

    def test_logs_success_and_redacts_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "tool_calls.jsonl"

            @log_tool_call("sample_tool", log_file=log_path)
            def sample_tool(query: str, api_key: str, agent_name: str = "tester") -> dict:
                return {"status": "success", "results": [{"title": query}]}

            res = sample_tool(query="Nike", api_key="tvly-supersecretvalue123456")
            self.assertEqual(res["status"], "success")

            records = read_tool_logs(log_path)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["tool_name"], "sample_tool")
            self.assertEqual(rec["agent"], "tester")
            self.assertEqual(rec["status"], "success")
            self.assertIn("duration_ms", rec)
            self.assertIn("timestamp_utc", rec)
            self.assertEqual(rec["inputs"]["api_key"], "[REDACTED]")
            self.assertNotIn("tvly-supersecretvalue123456", str(rec))

    def test_logs_exception_and_reraises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "tool_calls.jsonl"

            @log_tool_call("failing_tool", log_file=log_path)
            def failing_tool(token: str) -> None:
                raise RuntimeError("Boom with AIzaSyDummySecretKey1234567890")

            with self.assertRaises(RuntimeError):
                failing_tool(token="secret-token")

            records = read_tool_logs(log_path)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["status"], "error")
            self.assertEqual(rec["inputs"]["token"], "[REDACTED]")
            self.assertNotIn("AIzaSyDummySecretKey1234567890", rec["error"])


class TestResearchTools(unittest.TestCase):
    """Verify web_search and hardened fetch_page behavior and error handling."""

    def test_web_search_empty_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"):
                res = web_search("   ")
                self.assertEqual(res["status"], "error")
                self.assertEqual(res["results"], [])
                records = read_tool_logs(config.TOOL_LOG_FILE)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["status"], "error")

    def test_web_search_missing_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "TAVILY_API_KEY", ""),
            ):
                res = web_search("Nike latest news")
                self.assertEqual(res["status"], "error")
                self.assertIn("TAVILY_API_KEY", res["error"])

    def test_web_search_success_mocked(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Nike Newsroom",
                    "url": "https://about.nike.com/en/newsroom",
                    "content": "Nike sustainability update.",
                    "score": 0.95,
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "TAVILY_API_KEY", "tvly-test-key"),
                patch("tools.research_tools.TavilyClient", return_value=mock_client),
            ):
                res = web_search("Nike sustainability")
                self.assertEqual(res["status"], "success")
                self.assertEqual(len(res["results"]), 1)
                self.assertEqual(res["results"][0]["domain"], "about.nike.com")
                records = read_tool_logs(config.TOOL_LOG_FILE)
                self.assertEqual(records[0]["status"], "success")

    def test_web_search_network_error_safe(self) -> None:
        mock_client = MagicMock()
        mock_client.search.side_effect = ConnectionError("Network unreachable")
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "TAVILY_API_KEY", "tvly-test-key"),
                patch("tools.research_tools.TavilyClient", return_value=mock_client),
            ):
                res = web_search("Nike")
                self.assertEqual(res["status"], "error")
                self.assertEqual(res["results"], [])
                self.assertIn("ConnectionError", res["error"])

    def test_fetch_page_invalid_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"):
                res = fetch_page("not-a-valid-url")
                self.assertEqual(res["status"], "error")
                self.assertIn("Invalid URL", res["error"])

                res_ftp = fetch_page("ftp://example.com/file.txt")
                self.assertEqual(res_ftp["status"], "error")
                self.assertIn("Invalid URL", res_ftp["error"])

    def test_fetch_page_rejects_localhost_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.requests.get") as mock_get,
            ):
                res = fetch_page("http://localhost:8000/admin")
                self.assertEqual(res["status"], "error")
                self.assertIn("localhost", res["error"].lower())
                mock_get.assert_not_called()

    def test_fetch_page_rejects_private_ipv4(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.requests.get") as mock_get,
            ):
                res = fetch_page("http://192.168.1.10/internal")
                self.assertEqual(res["status"], "error")
                self.assertIn("non-public", res["error"].lower())
                mock_get.assert_not_called()

    def test_fetch_page_rejects_loopback_ipv6(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.requests.get") as mock_get,
            ):
                res = fetch_page("http://[::1]:8080/status")
                self.assertEqual(res["status"], "error")
                self.assertIn("non-public", res["error"].lower())
                mock_get.assert_not_called()

    def test_fetch_page_rejects_link_local_address(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.requests.get") as mock_get,
            ):
                res = fetch_page("http://169.254.169.254/latest/meta-data/")
                self.assertEqual(res["status"], "error")
                self.assertIn("non-public", res["error"].lower())
                mock_get.assert_not_called()

    def test_fetch_page_accepts_public_https_and_extracts_html(self) -> None:
        html_bytes = (
            b"<html><head><title>Nike Demo</title></head>"
            b"<body><script>ignore()</script><p>Hello Nike world.</p></body></html>"
        )
        mock_response = _make_stream_response(body=html_bytes, content_type="text/html; charset=utf-8")

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=mock_response),
            ):
                res = fetch_page("https://example.com/nike")
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["title"], "Nike Demo")
                self.assertEqual(res["domain"], "example.com")
                self.assertIn("Hello Nike world.", res["content"])
                self.assertNotIn("ignore()", res["content"])

    def test_fetch_page_blocks_redirect_to_private_ip(self) -> None:
        redirect_resp = _make_stream_response(
            body=b"",
            status_code=302,
            headers={"Location": "http://127.0.0.1/admin"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=redirect_resp) as mock_get,
            ):
                res = fetch_page("https://example.com/redirect")
                self.assertEqual(res["status"], "error")
                self.assertIn("non-public", res["error"].lower())
                self.assertEqual(mock_get.call_count, 1)

    def test_fetch_page_rejects_pdf_content_type(self) -> None:
        pdf_resp = _make_stream_response(body=b"%PDF-1.7", content_type="application/pdf")

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=pdf_resp),
            ):
                res = fetch_page("https://example.com/report.pdf")
                self.assertEqual(res["status"], "error")
                self.assertIn("Unsupported Content-Type", res["error"])
                self.assertIn("application/pdf", res["error"])

    def test_fetch_page_rejects_image_content_type(self) -> None:
        img_resp = _make_stream_response(body=b"\x89PNG\r\n", content_type="image/png")

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=img_resp),
            ):
                res = fetch_page("https://example.com/logo.png")
                self.assertEqual(res["status"], "error")
                self.assertIn("Unsupported Content-Type", res["error"])
                self.assertIn("image/png", res["error"])

    def test_fetch_page_extracts_text_plain(self) -> None:
        txt_resp = _make_stream_response(
            body=b"Nike Sustainability Summary\nCarbon reduction progress.",
            content_type="text/plain; charset=utf-8",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=txt_resp),
            ):
                res = fetch_page("https://example.com/summary.txt")
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["domain"], "example.com")
                self.assertIn("Nike Sustainability Summary", res["content"])

    def test_fetch_page_rejects_declared_oversized_response(self) -> None:
        oversized_resp = _make_stream_response(
            body=b"small",
            content_type="text/html",
            headers={"Content-Length": str(MAX_RESPONSE_BYTES + 100)},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=oversized_resp),
            ):
                res = fetch_page("https://example.com/huge.html")
                self.assertEqual(res["status"], "error")
                self.assertIn("1 MB limit", res["error"])

    def test_fetch_page_rejects_streaming_oversized_without_content_length(self) -> None:
        oversized_body = b"A" * (MAX_RESPONSE_BYTES + 4096)
        stream_resp = _make_stream_response(
            body=oversized_body,
            content_type="text/html",
            chunk_size=65536,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch("tools.research_tools.requests.get", return_value=stream_resp),
            ):
                res = fetch_page("https://example.com/stream-huge.html")
                self.assertEqual(res["status"], "error")
                self.assertIn("1 MB limit", res["error"])

    def test_fetch_page_network_error_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.socket.getaddrinfo", return_value=_public_addrinfo()),
                patch(
                    "tools.research_tools.requests.get",
                    side_effect=requests.Timeout("Timed out"),
                ),
            ):
                res = fetch_page("https://example.com")
                self.assertEqual(res["status"], "error")
                self.assertIn("Timeout", res["error"])


if __name__ == "__main__":
    unittest.main()
