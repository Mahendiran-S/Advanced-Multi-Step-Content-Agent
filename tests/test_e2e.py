"""End-to-end tests for the complete 4-agent pipeline in main.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import config
import main
from tools.tool_logger import read_tool_logs


def _planner_json() -> str:
    return json.dumps(
        {
            "brand": "Nike",
            "objective": "Showcase innovation and sustainability.",
            "target_audience": "Athletes and eco-conscious consumers",
            "content_goals": ["Educate on innovation", "Share sustainability updates"],
            "key_topics": ["Performance footwear", "Move to Zero"],
            "tone": "Inspiring and evidence-based",
            "research_questions": [
                "What are Nike's Move to Zero goals?",
                "What recent footwear innovations has Nike announced?",
                "What sustainability progress has Nike reported?",
            ],
            "blog_plan": {
                "title_idea": "Nike's Next Chapter: Innovation & Purpose",
                "angle": "Pairing performance R&D with sustainability.",
                "key_sections": ["Intro", "Innovation", "Sustainability"],
            },
            "social_posts_plan": [
                {
                    "platform": "LinkedIn",
                    "angle": "Strategy takeaway",
                    "key_message": "Nike aligns R&D with sustainability.",
                    "call_to_action": "Read the blog.",
                },
                {
                    "platform": "X",
                    "angle": "Quick update",
                    "key_message": "Move to Zero highlights.",
                    "call_to_action": "See thread.",
                },
                {
                    "platform": "Instagram",
                    "angle": "Visual story",
                    "key_message": "Built for athletes.",
                    "call_to_action": "Link in bio.",
                },
            ],
            "newsletter_plan": {
                "subject_line_idea": "Inside Nike's Innovation & Sustainability",
                "hook": "Here is what stands out from Nike's latest updates.",
                "key_sections": ["Feature Story", "Key Takeaways"],
                "call_to_action": "Read the full article",
            },
        }
    )


def _researcher_json() -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "claim": "Nike's Move to Zero initiative aims to reduce carbon emissions and waste.",
                    "evidence_excerpt": "Nike Move to Zero focuses on zero carbon and zero waste.",
                    "source_url": "https://about.nike.com/en/newsroom/move-to-zero",
                    "source_title": "Nike Newsroom: Move to Zero",
                    "verification_level": "full_page_verified",
                    "reliability_note": "Official brand domain (primary source)",
                }
            ],
            "unsupported_or_conflicting": [
                "No verified 2025 factory emissions percentage was found in the sources."
            ],
        }
    )


def _writer_json_with_deliberate_unsupported_claim() -> str:
    return json.dumps(
        {
            "blog_draft": {
                "title": "Nike's Next Chapter: Innovation & Purpose",
                "markdown_content": (
                    "# Nike's Next Chapter: Innovation & Purpose\n\n"
                    "According to [Nike Newsroom: Move to Zero](https://about.nike.com/en/newsroom/move-to-zero), "
                    "Nike's Move to Zero initiative aims to reduce carbon emissions and waste.\n\n"
                    "Nike reduced global factory emissions by 92% in 2025.\n"
                ),
            },
            "social_posts": [
                {
                    "platform": "LinkedIn",
                    "hook": "How Nike pairs performance with purpose.",
                    "body": "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
                    "call_to_action": "Read the full blog.",
                    "hashtags": ["#Nike", "#Sustainability"],
                },
                {
                    "platform": "X",
                    "hook": "Move to Zero at Nike.",
                    "body": "Nike continues working toward zero carbon and zero waste across its products.",
                    "call_to_action": "See our latest breakdown.",
                    "hashtags": ["#Nike", "#MoveToZero"],
                },
                {
                    "platform": "Instagram",
                    "hook": "Designed for athletes.",
                    "body": "From running innovation to circular materials, Nike is focused on the future.",
                    "call_to_action": "Tap the link in bio.",
                    "hashtags": ["#Nike", "#FutureOfSport"],
                },
            ],
            "newsletter": {
                "subject_line": "Inside Nike's Innovation & Sustainability",
                "preview_text": "Verified highlights from Nike's Move to Zero.",
                "markdown_content": (
                    "## Feature Story\n"
                    "Nike's Move to Zero initiative aims to reduce carbon emissions and waste "
                    "([Nike Newsroom](https://about.nike.com/en/newsroom/move-to-zero)).\n"
                ),
            },
            "evidence_notes": [],
        }
    )


def _reviewer_json() -> str:
    return json.dumps(
        {
            "claim_reviews": [
                {
                    "claim_text": "Nike's Move to Zero initiative aims to reduce carbon emissions and waste.",
                    "deliverable": "Blog Draft",
                    "status": "supported",
                    "source_url": "https://about.nike.com/en/newsroom/move-to-zero",
                    "reason": "Supported by Nike Newsroom in the Research Brief.",
                },
                {
                    "claim_text": "Nike reduced global factory emissions by 92% in 2025.",
                    "deliverable": "Blog Draft",
                    "status": "unsupported",
                    "source_url": None,
                    "reason": "No source in the Research Brief supports a 92% emissions reduction.",
                },
            ],
            "quality_feedback": {
                "plan_alignment": "Aligned with target audience, goals, and tone.",
                "clarity_and_tone": "Clear and engaging across all formats.",
                "repetition_or_misleading_issues": [
                    "Unsupported 92% emissions claim in Blog Draft."
                ],
                "improvement_suggestions": [
                    "Remove the unsupported 92% factory emissions claim."
                ],
            },
            "summary_of_issues": [
                "1 unsupported factual claim detected in Blog Draft."
            ],
            "recommended_corrections": [
                "Remove 'Nike reduced global factory emissions by 92% in 2025.' from Blog Draft."
            ],
        }
    )


class TestEndToEndPipeline(unittest.TestCase):
    """Verify full Planner -> Researcher -> Writer -> Reviewer integration."""

    def test_full_pipeline_generates_all_six_files_and_valid_jsonl_logs(self) -> None:
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "Nike Newsroom: Move to Zero",
                    "url": "https://about.nike.com/en/newsroom/move-to-zero",
                    "content": "Nike Move to Zero focuses on zero carbon and zero waste.",
                    "score": 0.96,
                }
            ]
        }

        mock_http_response = MagicMock()
        mock_http_response.text = (
            "<html><head><title>Nike Newsroom: Move to Zero</title></head>"
            "<body><p>Nike Move to Zero focuses on zero carbon and zero waste.</p></body></html>"
        )
        mock_http_response.raise_for_status.return_value = None

        llm_responses = [
            MagicMock(text=_planner_json()),
            MagicMock(text=_researcher_json()),
            MagicMock(text=_writer_json_with_deliberate_unsupported_claim()),
            MagicMock(text=_reviewer_json()),
        ]
        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.side_effect = llm_responses

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "output"
            log_file = tmp_path / "logs" / "tool_calls.jsonl"

            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeE2EGeminiKey123456"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeE2ETavilyKey123456"),
                patch.object(config, "TOOL_LOG_FILE", log_file),
                patch("tools.research_tools.TavilyClient", return_value=mock_tavily),
                patch("tools.research_tools.requests.get", return_value=mock_http_response),
                patch("agents.llm_client.genai.Client", return_value=mock_genai_client),
            ):
                result = main.run_pipeline(brand="Nike", output_dir=out_dir)

            self.assertEqual(result["brand"], "Nike")

            expected_files = [
                "01_content_plan.md",
                "02_research_brief.md",
                "03_blog_draft.md",
                "04_social_posts.md",
                "05_newsletter.md",
                "06_review_report.md",
            ]
            for filename in expected_files:
                self.assertTrue((out_dir / filename).exists(), f"Missing {filename}")

            review_text = (out_dir / "06_review_report.md").read_text(encoding="utf-8")
            self.assertIn("92% in 2025", review_text)
            self.assertIn("`unsupported`", review_text)

            # Verify valid JSONL logs & secret redaction
            self.assertTrue(log_file.exists())
            raw_log_text = log_file.read_text(encoding="utf-8")
            self.assertNotIn("AIzaFakeE2EGeminiKey123456", raw_log_text)
            self.assertNotIn("tvly-FakeE2ETavilyKey123456", raw_log_text)

            records = read_tool_logs(log_file)
            tool_names = {rec["tool_name"] for rec in records}
            self.assertIn("web_search", tool_names)
            self.assertIn("fetch_page", tool_names)
            self.assertIn("gemini_generate", tool_names)
            for rec in records:
                self.assertIn("timestamp_utc", rec)
                self.assertIn("status", rec)
                self.assertIn("duration_ms", rec)
                self.assertIn("result_summary", rec)

    def test_failed_stage_stops_pipeline_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "output"
            log_file = tmp_path / "logs" / "tool_calls.jsonl"

            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeE2EGeminiKey123456"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeE2ETavilyKey123456"),
                patch.object(config, "TOOL_LOG_FILE", log_file),
                patch("main.create_content_plan", side_effect=ValueError("Simulated planner failure")),
            ):
                with self.assertRaises(main.PipelineError) as ctx:
                    main.run_pipeline(brand="Nike", output_dir=out_dir)

            self.assertIn("Stage 1 (Planner Agent) failed", str(ctx.exception))
            self.assertFalse((out_dir / "02_research_brief.md").exists())
            self.assertFalse((out_dir / "03_blog_draft.md").exists())
            self.assertFalse((out_dir / "06_review_report.md").exists())

    def test_cli_missing_keys_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            with (
                patch.object(config, "GEMINI_API_KEY", ""),
                patch.object(config, "TAVILY_API_KEY", ""),
                patch.object(config, "OUTPUT_DIR", out_dir),
            ):
                exit_code = main.main(["--brand", "Nike"])

            self.assertEqual(exit_code, 1)
            self.assertEqual(list(out_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
