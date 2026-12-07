"""Unit tests for tools/tool_logger.py and tools/research_tools.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

import config
from tools.research_tools import fetch_page, web_search
from tools.tool_logger import log_tool_call, read_tool_logs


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
    """Verify web_search and fetch_page behavior and error handling."""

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

    def test_fetch_page_network_error_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch(
                    "tools.research_tools.requests.get",
                    side_effect=requests.Timeout("Timed out"),
                ),
            ):
                res = fetch_page("https://example.com")
                self.assertEqual(res["status"], "error")
                self.assertIn("Timeout", res["error"])

    def test_fetch_page_success_mocked(self) -> None:
        mock_response = MagicMock()
        mock_response.text = (
            "<html><head><title>Nike Demo</title></head>"
            "<body><script>ignore()</script><p>Hello Nike world.</p></body></html>"
        )
        mock_response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch("tools.research_tools.requests.get", return_value=mock_response),
            ):
                res = fetch_page("https://example.com/nike")
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["title"], "Nike Demo")
                self.assertEqual(res["domain"], "example.com")
                self.assertIn("Hello Nike world.", res["content"])
                self.assertNotIn("ignore()", res["content"])


if __name__ == "__main__":
    unittest.main()
