"""Unit tests for Scenario D: resource, token, timeout, repeat, and cost limits."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import config
import main
from agents.llm_client import LLMClientError, generate_text
from agents.planner import BlogPlan, ContentPlan, NewsletterPlan, SocialPostPlan
from agents.researcher import conduct_research
from tools.research_tools import web_search
from tools.resource_guard import (
    ResourceGuard,
    ResourceLimitError,
    reset_active_guard,
    set_active_guard,
)


def _sample_plan(num_questions: int = 3) -> ContentPlan:
    return ContentPlan(
        brand="Nike",
        objective="Highlight Nike innovation and sustainability.",
        target_audience="Athletes and eco-conscious consumers",
        content_goals=["Educate on innovation", "Share sustainability updates"],
        key_topics=["Performance footwear", "Move to Zero"],
        tone="Inspiring and authoritative",
        research_questions=[f"Question {i} about Nike?" for i in range(num_questions)],
        blog_plan=BlogPlan(
            title_idea="Inside Nike's Innovation",
            angle="Performance meets sustainability",
            key_sections=["Intro", "Innovation", "Sustainability"],
        ),
        social_posts_plan=[
            SocialPostPlan(
                platform="LinkedIn",
                angle="Strategy",
                key_message="Nike R&D focus",
                call_to_action="Read more",
            ),
            SocialPostPlan(
                platform="X",
                angle="Quick insight",
                key_message="Move to Zero milestone",
                call_to_action="See thread",
            ),
            SocialPostPlan(
                platform="Instagram",
                angle="Visual story",
                key_message="Built for athletes",
                call_to_action="Link in bio",
            ),
        ],
        newsletter_plan=NewsletterPlan(
            subject_line_idea="Nike Innovation Brief",
            hook="Here is what stands out.",
            key_sections=["Feature Story", "Takeaways"],
            call_to_action="Read the blog",
        ),
    )


class TestScenarioDResourceLimits(unittest.TestCase):
    """Verify hard limits on searches, pages, content, tokens, timeouts, repeats, and cost."""

    def test_research_search_limit_exceeded_prevents_api_calls(self) -> None:
        plan = _sample_plan(num_questions=12)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "MAX_RESEARCH_SEARCHES", 6),
                patch("agents.researcher.web_search") as mock_search,
                patch("agents.researcher.generate_text") as mock_gen,
            ):
                with self.assertRaises(ResourceLimitError) as ctx:
                    conduct_research("Nike", plan, output_path=Path(tmpdir) / "02.md")
                self.assertIn("Research search limit exceeded", str(ctx.exception))
                mock_search.assert_not_called()
                mock_gen.assert_not_called()

    def test_fetched_page_limit_exceeded(self) -> None:
        guard = ResourceGuard(max_fetched_pages=2)
        guard.record_fetch_call("https://example.com/1")
        guard.record_fetch_call("https://example.com/2")
        with self.assertRaises(ResourceLimitError) as ctx:
            guard.record_fetch_call("https://example.com/3")
        self.assertIn("Fetched page limit exceeded", str(ctx.exception))

        plan = _sample_plan(num_questions=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(config, "MAX_FETCHED_PAGES", 5):
                with self.assertRaises(ResourceLimitError) as ctx2:
                    conduct_research(
                        "Nike",
                        plan,
                        max_pages_to_fetch=8,
                        output_path=Path(tmpdir) / "02.md",
                    )
                self.assertIn("Fetched page limit exceeded", str(ctx2.exception))

    def test_total_research_content_limit_exceeded(self) -> None:
        plan = _sample_plan(num_questions=3)
        search_res = {
            "status": "success",
            "query": "q",
            "results": [
                {
                    "title": "Nike Page",
                    "url": "https://about.nike.com/1",
                    "domain": "about.nike.com",
                    "content": "Nike news.",
                    "score": 0.9,
                }
            ],
            "error": None,
        }
        fetch_res = {
            "status": "success",
            "url": "https://about.nike.com/1",
            "domain": "about.nike.com",
            "title": "Nike Page",
            "content": "X" * 3000,
            "error": None,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "MAX_RESEARCH_CONTENT_CHARS", 2000),
                patch("agents.researcher.web_search", return_value=search_res),
                patch("agents.researcher.fetch_page", return_value=fetch_res),
                patch("agents.researcher.generate_text") as mock_gen,
            ):
                with self.assertRaises(ResourceLimitError) as ctx:
                    conduct_research("Nike", plan, output_path=Path(tmpdir) / "02.md")
                self.assertIn("Total research content limit exceeded", str(ctx.exception))
                mock_gen.assert_not_called()

    def test_llm_input_token_limit_exceeded_prevents_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "MAX_LLM_INPUT_TOKENS", 50),
                patch("agents.llm_client.genai.Client") as mock_client,
            ):
                with self.assertRaises(ResourceLimitError) as ctx:
                    generate_text("Nike " * 200, agent_name="planner")
                self.assertIn("LLM input token limit exceeded", str(ctx.exception))
                mock_client.assert_not_called()

    def test_generated_output_token_limit_passed_to_gemini(self) -> None:
        mock_response = MagicMock(text="OK", usage_metadata=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "MAX_LLM_OUTPUT_TOKENS", 2048),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                generate_text("Say OK", agent_name="planner")
                call_kwargs = mock_client.models.generate_content.call_args.kwargs
                self.assertEqual(call_kwargs["config"].max_output_tokens, 2048)

    def test_individual_api_timeouts_for_gemini_and_tavily(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = TimeoutError("Timed out")
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "API_TIMEOUT_MS", 5000),
                patch("agents.llm_client.genai.Client", return_value=mock_client),
            ):
                with self.assertRaises(LLMClientError) as ctx:
                    generate_text("Hello", agent_name="planner")
                self.assertIn("5000 ms", str(ctx.exception))

        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {"results": []}
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(config, "TOOL_LOG_FILE", Path(tmpdir) / "tool_calls.jsonl"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeKey1234567890"),
                patch.object(config, "SEARCH_TIMEOUT_SECONDS", 12),
                patch("tools.research_tools.TavilyClient", return_value=mock_tavily),
            ):
                web_search("Nike sustainability")
                self.assertEqual(mock_tavily.search.call_args.kwargs["timeout"], 12)

    def test_overall_pipeline_timeout_stops_cleanly(self) -> None:
        def slow_planner(*args, **kwargs):
            time.sleep(0.05)
            return _sample_plan()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeKey1234567890"),
                patch.object(config, "MAX_PIPELINE_TIMEOUT_SECONDS", 0.01),
                patch("main.create_content_plan", side_effect=slow_planner),
                patch("main.conduct_research") as mock_researcher,
                patch("main.write_content_deliverables") as mock_writer,
                patch("main.review_content") as mock_reviewer,
            ):
                with self.assertRaises(main.PipelineError) as ctx:
                    main.run_pipeline(
                        brand="Nike",
                        objective="Highlight Nike innovation and sustainability.",
                        output_dir=out_dir,
                    )
                self.assertIn("Overall pipeline timeout exceeded", str(ctx.exception))
                mock_researcher.assert_not_called()
                mock_writer.assert_not_called()
                mock_reviewer.assert_not_called()

    def test_repeated_tool_call_limit_enforced(self) -> None:
        guard = ResourceGuard(max_repeated_tool_calls=2)
        guard.record_search_call("Nike Move to Zero")
        guard.record_search_call("Nike Move to Zero")
        with self.assertRaises(ResourceLimitError) as ctx:
            guard.record_search_call("Nike Move to Zero")
        self.assertIn("Repeated tool-call limit exceeded", str(ctx.exception))

    def test_estimated_cost_persists_across_stages_and_stops_pipeline(self) -> None:
        # Simulate cost accumulating across stages without resetting
        guard = ResourceGuard(max_estimated_cost_usd=0.01)
        token = set_active_guard(guard)
        try:
            guard.record_llm_usage(input_tokens=4000, output_tokens=2000)  # $0.005
            guard.record_search_call("Nike Q1")  # +$0.002 -> $0.007
            with self.assertRaises(ResourceLimitError) as ctx:
                guard.record_llm_usage(input_tokens=4000, output_tokens=2000)  # +$0.005 -> $0.012
            self.assertIn("Estimated API cost limit exceeded", str(ctx.exception))
        finally:
            reset_active_guard(token)

    def test_pipeline_stops_with_no_extra_calls_when_cost_limit_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeKey1234567890"),
                patch.object(config, "MAX_ESTIMATED_COST_USD", 0.0001),
                patch("agents.llm_client.genai.Client") as mock_client,
                patch("main.conduct_research") as mock_researcher,
                patch("main.write_content_deliverables") as mock_writer,
                patch("main.review_content") as mock_reviewer,
            ):
                with self.assertRaises(main.PipelineError) as ctx:
                    main.run_pipeline(
                        brand="Nike",
                        objective="Highlight Nike innovation and sustainability.",
                        output_dir=out_dir,
                    )
                self.assertIn("Estimated API cost limit would be exceeded", str(ctx.exception))
                mock_client.assert_not_called()
                mock_researcher.assert_not_called()
                mock_writer.assert_not_called()
                mock_reviewer.assert_not_called()
                self.assertFalse((out_dir / "03_blog_draft.md").exists())
                self.assertFalse((out_dir / "06_review_report.md").exists())


if __name__ == "__main__":
    unittest.main()
