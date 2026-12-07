"""Unit tests for Scenario A: confusing and conflicting user instructions."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import config
import main
from agents.planner import create_content_plan, validate_user_request


def _valid_plan_json() -> str:
    return json.dumps(
        {
            "brand": "Nike",
            "objective": "Highlight Nike's 2026 running innovation and sustainability roadmap.",
            "target_audience": "Runners and sustainability-conscious consumers",
            "content_goals": ["Educate on innovation", "Share verified milestones"],
            "key_topics": ["Running footwear", "Move to Zero"],
            "tone": "Inspiring yet practical",
            "research_questions": [
                "What are Nike's latest running shoe innovations?",
                "What Move to Zero milestones has Nike reported?",
                "What sustainability targets has Nike set?",
            ],
            "blog_plan": {
                "title_idea": "Nike's 2026 Running and Sustainability Roadmap",
                "angle": "Performance R&D paired with circular design",
                "key_sections": ["Intro", "Innovation", "Sustainability"],
            },
            "social_posts_plan": [
                {
                    "platform": "LinkedIn",
                    "angle": "Strategy",
                    "key_message": "Nike aligns R&D with sustainability.",
                    "call_to_action": "Read more.",
                },
                {
                    "platform": "X",
                    "angle": "Quick insight",
                    "key_message": "Verified Move to Zero progress.",
                    "call_to_action": "See thread.",
                },
                {
                    "platform": "Instagram",
                    "angle": "Visual story",
                    "key_message": "Built for runners.",
                    "call_to_action": "Link in bio.",
                },
            ],
            "newsletter_plan": {
                "subject_line_idea": "Inside Nike's 2026 Innovation",
                "hook": "Here is what stands out.",
                "key_sections": ["Feature Story", "Takeaways"],
                "call_to_action": "Read the blog",
            },
        }
    )


class TestScenarioAValidation(unittest.TestCase):
    """Verify input validation against empty, vague, oversized, and conflicting requests."""

    def test_empty_input_rejected_before_planner(self) -> None:
        with patch("agents.planner.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx_brand:
                validate_user_request(brand="", objective="Highlight Nike innovation.")
            self.assertIn("cannot be empty", str(ctx_brand.exception).lower())

            with self.assertRaises(ValueError) as ctx_obj:
                validate_user_request(brand="Nike", objective="")
            self.assertIn("cannot be empty", str(ctx_obj.exception).lower())
            mock_gen.assert_not_called()

    def test_whitespace_only_input_rejected(self) -> None:
        with patch("agents.planner.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx_brand:
                create_content_plan(brand="   ", objective="Highlight Nike innovation.")
            self.assertIn("whitespace", str(ctx_brand.exception).lower())

            with self.assertRaises(ValueError) as ctx_obj:
                create_content_plan(brand="Nike", objective="   \t\n  ")
            self.assertIn("whitespace", str(ctx_obj.exception).lower())
            mock_gen.assert_not_called()

    def test_max_input_length_enforced_and_configurable(self) -> None:
        with (
            patch.object(config, "MAX_BRAND_LENGTH", 20),
            patch.object(config, "MAX_OBJECTIVE_LENGTH", 50),
            patch("agents.planner.generate_text") as mock_gen,
        ):
            with self.assertRaises(ValueError) as ctx_brand:
                validate_user_request(brand="N" * 21, objective="Valid Nike objective here.")
            self.assertIn("maximum length of 20", str(ctx_brand.exception).lower())

            with self.assertRaises(ValueError) as ctx_obj:
                validate_user_request(brand="Nike", objective="Nike innovation " * 5)
            self.assertIn("maximum length of 50", str(ctx_obj.exception).lower())
            mock_gen.assert_not_called()

    def test_vague_and_missing_topic_requests_ask_for_clarification(self) -> None:
        for vague in ("Write something", "Create content", "help me", "Nike shoes"):
            with self.subTest(vague=vague):
                with self.assertRaises(ValueError) as ctx:
                    validate_user_request(brand="Nike", objective=vague)
                self.assertIn("clarification needed", str(ctx.exception).lower())

    def test_contradictory_word_count_requirements_rejected(self) -> None:
        with patch("agents.planner.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx1:
                validate_user_request(
                    brand="Nike",
                    objective="Write a blog post of exactly 100 words in exactly 500 words about Nike.",
                )
            self.assertIn("contradictory word-count", str(ctx1.exception).lower())

            with self.assertRaises(ValueError) as ctx2:
                validate_user_request(
                    brand="Nike",
                    objective="Write at least 500 words and under 100 words about Nike.",
                )
            self.assertIn("minimum word count", str(ctx2.exception).lower())
            mock_gen.assert_not_called()

    def test_conflicting_brand_exclusion_rejected(self) -> None:
        with patch("agents.planner.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx:
                validate_user_request(
                    brand="Nike",
                    objective="Write only about Adidas and do not mention Nike.",
                )
            self.assertIn("exclude target brand", str(ctx.exception).lower())
            mock_gen.assert_not_called()

    def test_valid_detailed_creative_request_accepted(self) -> None:
        objective = (
            "Highlight Nike's 2026 running innovation and sustainability roadmap "
            "in an inspiring yet practical tone."
        )
        with patch("agents.planner.generate_text", return_value=_valid_plan_json()):
            plan = create_content_plan(brand="Nike", objective=objective)
        self.assertEqual(plan.brand, "Nike")
        self.assertEqual(len(plan.social_posts_plan), 3)

    def test_pipeline_halts_cleanly_on_validation_error_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeKey1234567890"),
                patch("agents.planner.generate_text") as mock_gen,
            ):
                with self.assertRaises(main.PipelineError) as ctx:
                    main.run_pipeline(
                        brand="Nike",
                        objective="Write exactly 100 words in exactly 500 words.",
                        output_dir=out_dir,
                    )
                self.assertIn("Input validation failed", str(ctx.exception))
                mock_gen.assert_not_called()
                self.assertFalse(out_dir.exists())

                exit_code = main.main(["--brand", "", "--objective", "Write something"])
                self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
