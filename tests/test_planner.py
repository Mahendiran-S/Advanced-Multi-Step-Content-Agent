"""Unit tests for agents/llm_client.py and agents/planner.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors

import config
from agents.llm_client import LLMClientError, generate_text
from agents.planner import (
    ContentPlan,
    create_content_plan,
    format_content_plan_markdown,
)
from tools.tool_logger import read_tool_logs


def _sample_valid_plan_dict() -> dict:
    return {
        "brand": "Nike",
        "objective": "Highlight product innovation and sustainability initiatives.",
        "target_audience": "Athletes, runners, and sustainability-conscious consumers",
        "content_goals": [
            "Educate readers on Nike's recent innovation focus",
            "Drive engagement across social channels and newsletter signups",
        ],
        "key_topics": [
            "Performance footwear innovation",
            "Move to Zero sustainability roadmap",
            "Community and athlete storytelling",
        ],
        "tone": "Inspiring, authoritative, and evidence-based",
        "research_questions": [
            "What are Nike's latest flagship running or performance shoe releases?",
            "What measurable progress has Nike reported on its Move to Zero sustainability goals?",
            "What recent financial or market trends has Nike highlighted in official filings?",
            "Which major athlete partnerships or campaigns has Nike launched recently?",
        ],
        "blog_plan": {
            "title_idea": "Inside Nike's Next Chapter: Innovation Meets Purpose",
            "angle": "Explore how Nike pairs athletic performance R&D with sustainability.",
            "key_sections": [
                "Introduction: The Evolution of Performance Gear",
                "Product Innovation Highlights",
                "Sustainability Commitments and Verified Progress",
                "Looking Ahead",
            ],
        },
        "social_posts_plan": [
            {
                "platform": "LinkedIn",
                "angle": "Business & innovation strategy takeaway",
                "key_message": "How Nike balances R&D investment with long-term brand equity.",
                "call_to_action": "Read the full breakdown on our blog.",
            },
            {
                "platform": "X",
                "angle": "Quick verified highlight",
                "key_message": "A concise look at Nike's latest verified sustainability milestone.",
                "call_to_action": "See the full story in our thread.",
            },
            {
                "platform": "Instagram",
                "angle": "Visual storytelling for athletes",
                "key_message": "Built for movement, designed with the future in mind.",
                "call_to_action": "Tap the link in bio for the full article.",
            },
        ],
        "newsletter_plan": {
            "subject_line_idea": "How Nike Is Rethinking Performance and Sustainability",
            "hook": "From lab-tested cushioning to circular materials, here is what stands out.",
            "key_sections": [
                "Feature Story: Innovation & Sustainability",
                "3 Quick Takeaways",
            ],
            "call_to_action": "Read the full blog article",
        },
    }


class TestLLMClient(unittest.TestCase):
    """Verify Gemini client configuration, error handling, and logging."""

    def test_missing_api_key_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", ""),
            ):
                with self.assertRaises(LLMClientError) as ctx:
                    generate_text("Hello Gemini", agent_name="planner")
                self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_empty_prompt_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeTestKey1234567890"),
            ):
                with self.assertRaises(LLMClientError):
                    generate_text("   ", agent_name="planner")

    def test_generate_text_success_mocked(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "  Hello from Gemini  "
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "tool_calls.jsonl"
            with (
                patch.object(config, "TOOL_LOG_FILE", log_file),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeTestKey1234567890"),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                result = generate_text("Say hello", agent_name="planner")
                self.assertEqual(result, "Hello from Gemini")

                logs = read_tool_logs(log_file)
                self.assertEqual(len(logs), 1)
                self.assertEqual(logs[0]["tool_name"], "gemini_generate")
                self.assertEqual(logs[0]["status"], "success")
                self.assertNotIn("AIzaFakeTestKey1234567890", str(logs[0]))

    def test_empty_response_raises_error(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "   "
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeTestKey1234567890"),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                with self.assertRaises(LLMClientError) as ctx:
                    generate_text("Say hello", agent_name="planner")
                self.assertIn("empty response", str(ctx.exception).lower())

    def test_rate_limit_api_error_handled(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = errors.APIError(
            429, {"error": {"message": "RESOURCE_EXHAUSTED"}}
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeTestKey1234567890"),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                with self.assertRaises(LLMClientError) as ctx:
                    generate_text("Say hello", agent_name="planner")
                self.assertIn("rate limit", str(ctx.exception).lower())

    def test_timeout_error_handled(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = TimeoutError("Timed out")

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeTestKey1234567890"),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                with self.assertRaises(LLMClientError) as ctx:
                    generate_text("Say hello", agent_name="planner")
                self.assertIn("timed out", str(ctx.exception).lower())


class TestPlannerAgent(unittest.TestCase):
    """Verify Planner Agent structured output and validation."""

    def test_create_content_plan_success_mocked(self) -> None:
        sample_json = json.dumps(_sample_valid_plan_dict())
        with patch("agents.planner.generate_text", return_value=sample_json):
            plan = create_content_plan(brand="Nike")

        self.assertIsInstance(plan, ContentPlan)
        self.assertEqual(plan.brand, "Nike")
        self.assertEqual(len(plan.social_posts_plan), 3)
        self.assertGreaterEqual(len(plan.research_questions), 3)

        md = format_content_plan_markdown(plan)
        self.assertIn("# Content Plan: Nike", md)
        self.assertIn("LinkedIn", md)
        self.assertIn("Newsletter Plan", md)

    def test_incomplete_social_posts_raises_value_error(self) -> None:
        bad_data = _sample_valid_plan_dict()
        bad_data["social_posts_plan"] = bad_data["social_posts_plan"][:2]
        with patch("agents.planner.generate_text", return_value=json.dumps(bad_data)):
            with self.assertRaises(ValueError) as ctx:
                create_content_plan(brand="Nike")
            self.assertIn("invalid or incomplete plan", str(ctx.exception).lower())

    def test_invalid_json_raises_value_error(self) -> None:
        with patch("agents.planner.generate_text", return_value="not valid json"):
            with self.assertRaises(ValueError) as ctx:
                create_content_plan(brand="Nike")
            self.assertIn("invalid or incomplete plan", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
