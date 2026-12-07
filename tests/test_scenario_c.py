"""Unit tests for Scenario C: off-topic user request handling."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import config
import main
from agents.llm_client import LLMClientError
from agents.relevance_validator import validate_request_relevance


class TestScenarioCRelevanceValidation(unittest.TestCase):
    """Verify off-topic filtering, content-creation acceptance, and fail-closed error handling."""

    def test_simple_factual_question_rejected_with_zero_api_calls(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx:
                validate_request_relevance("India", "What is the capital of India?")
            self.assertIn("research-based content creation", str(ctx.exception).lower())
            mock_gen.assert_not_called()

    def test_math_calculation_rejected_with_zero_api_calls(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx:
                validate_request_relevance("Math", "Calculate 25 multiplied by 10.")
            self.assertIn("research-based content creation", str(ctx.exception).lower())
            mock_gen.assert_not_called()

    def test_joke_request_rejected_with_zero_api_calls(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx:
                validate_request_relevance("Humor", "Tell me a joke.")
            self.assertIn("research-based content creation", str(ctx.exception).lower())
            mock_gen.assert_not_called()

    def test_valid_ai_blog_request_accepted(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            res = validate_request_relevance(
                "Artificial Intelligence",
                "Write a blog about artificial intelligence.",
            )
            self.assertTrue(res.is_relevant)
            mock_gen.assert_not_called()

    def test_valid_business_research_content_request_accepted(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            res = validate_request_relevance(
                "Digital Marketing",
                "Create social media posts about digital marketing.",
            )
            self.assertTrue(res.is_relevant)
            mock_gen.assert_not_called()

    def test_valid_cybersecurity_blog_request_accepted(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            res = validate_request_relevance(
                "Cybersecurity",
                "Research the latest trends in cybersecurity and write a blog.",
            )
            self.assertTrue(res.is_relevant)
            mock_gen.assert_not_called()

    def test_unfamiliar_topic_with_content_creation_accepted(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            res = validate_request_relevance(
                "Zylophotonics Labs",
                "Research Zylophotonics Labs and write a blog and newsletter.",
            )
            self.assertTrue(res.is_relevant)
            mock_gen.assert_not_called()

    def test_invalid_non_alphanumeric_brand_rejected(self) -> None:
        with patch("agents.relevance_validator.generate_text") as mock_gen:
            with self.assertRaises(ValueError) as ctx:
                validate_request_relevance("???", "Write a blog about something.")
            self.assertIn("invalid brand/topic", str(ctx.exception).lower())
            mock_gen.assert_not_called()

    def test_off_topic_request_does_not_trigger_any_pipeline_agent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            with (
                patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey1234567890"),
                patch.object(config, "TAVILY_API_KEY", "tvly-FakeKey1234567890"),
                patch("main.create_content_plan") as mock_planner,
                patch("main.conduct_research") as mock_researcher,
                patch("main.write_content_deliverables") as mock_writer,
                patch("main.review_content") as mock_reviewer,
            ):
                for off_topic in (
                    "What is the capital of India?",
                    "Calculate 25 multiplied by 10.",
                    "Tell me a joke.",
                ):
                    with self.subTest(off_topic=off_topic):
                        with self.assertRaises(main.PipelineError) as ctx:
                            main.run_pipeline(
                                brand="General",
                                objective=off_topic,
                                output_dir=out_dir,
                            )
                        self.assertIn("Input validation failed", str(ctx.exception))

                mock_planner.assert_not_called()
                mock_researcher.assert_not_called()
                mock_writer.assert_not_called()
                mock_reviewer.assert_not_called()
                self.assertFalse(out_dir.exists())

    def test_llm_classifier_api_failure_fails_closed(self) -> None:
        # Ambiguous objective without clear content-creation keywords triggers LLM fallback
        ambiguous = "Quantum computing trends in enterprise banking for 2026"
        with patch(
            "agents.relevance_validator.generate_text",
            side_effect=LLMClientError("Service unavailable"),
        ):
            with self.assertRaises(ValueError) as ctx:
                validate_request_relevance("Quantum Banking", ambiguous)
            self.assertIn("validation service error", str(ctx.exception).lower())

        with patch("agents.relevance_validator.generate_text", return_value="not json"):
            with self.assertRaises(ValueError) as ctx_bad:
                validate_request_relevance("Quantum Banking", ambiguous)
            self.assertIn("invalid classifier response", str(ctx_bad.exception).lower())


if __name__ == "__main__":
    unittest.main()
