"""Unit tests for agents/writer.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.planner import BlogPlan, ContentPlan, NewsletterPlan, SocialPostPlan
from agents.researcher import EvidenceClaim, ResearchBrief, SourceRecord
from agents.writer import WriterDeliverables, write_content_deliverables


def _sample_plan() -> ContentPlan:
    return ContentPlan(
        brand="Nike",
        objective="Highlight product innovation and sustainability.",
        target_audience="Athletes and sustainability-conscious consumers",
        content_goals=["Educate on innovation", "Share verified milestones"],
        key_topics=["Performance footwear", "Move to Zero"],
        tone="Authoritative and inspiring",
        research_questions=[
            "What are Nike's latest Move to Zero sustainability updates?",
            "What recent innovation announcements has Nike made?",
            "What recent market highlights did Nike report?",
        ],
        blog_plan=BlogPlan(
            title_idea="Inside Nike's Innovation Strategy",
            angle="Performance meets sustainability",
            key_sections=["Intro", "Innovation", "Sustainability"],
        ),
        social_posts_plan=[
            SocialPostPlan(
                platform="LinkedIn",
                angle="Strategy",
                key_message="Nike's R&D focus",
                call_to_action="Read more",
            ),
            SocialPostPlan(
                platform="X",
                angle="Quick insight",
                key_message="Sustainability milestone",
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
            key_sections=["Main Story", "Quick Takeaways"],
            call_to_action="Read the blog",
        ),
    )


def _sample_brief() -> ResearchBrief:
    return ResearchBrief(
        brand="Nike",
        research_questions=["What are Nike's latest Move to Zero updates?"],
        sources=[
            SourceRecord(
                url="https://about.nike.com/en/newsroom/move-to-zero",
                title="Nike Newsroom: Move to Zero",
                domain="about.nike.com",
                reliability_tier="high",
                reliability_note="Official brand domain (primary source)",
                fetched=True,
                excerpt="Nike Move to Zero focuses on reducing carbon and waste.",
            )
        ],
        claims=[
            EvidenceClaim(
                claim="Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
                evidence_excerpt="Nike Move to Zero focuses on reducing carbon and waste.",
                source_url="https://about.nike.com/en/newsroom/move-to-zero",
                source_title="Nike Newsroom: Move to Zero",
                verification_level="full_page_verified",
                reliability_note="Official brand domain (primary source)",
            )
        ],
        unsupported_or_conflicting=[],
        limitations=[],
    )


def _sample_writer_json() -> str:
    return json.dumps(
        {
            "blog_draft": {
                "title": "Inside Nike's Innovation and Sustainability Strategy",
                "markdown_content": (
                    "# Inside Nike's Innovation and Sustainability Strategy\n\n"
                    "## Introduction\n"
                    "Nike continues to pair athletic performance with environmental responsibility.\n\n"
                    "## Sustainability Focus\n"
                    "According to [Nike Newsroom: Move to Zero](https://about.nike.com/en/newsroom/move-to-zero), "
                    "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.\n"
                ),
            },
            "social_posts": [
                {
                    "platform": "LinkedIn",
                    "hook": "How Nike aligns performance R&D with sustainability.",
                    "body": (
                        "Nike's Move to Zero initiative centers on reducing carbon emissions and waste "
                        "across its operations, as shared in the Nike Newsroom."
                    ),
                    "call_to_action": "Read our full analysis on the blog.",
                    "hashtags": ["#Nike", "#Sustainability", "#Innovation"],
                },
                {
                    "platform": "X",
                    "hook": "Performance meets purpose at Nike.",
                    "body": (
                        "Through its Move to Zero program, Nike is working to cut carbon emissions "
                        "and waste across its product lifecycle."
                    ),
                    "call_to_action": "Check out the full breakdown in our latest post.",
                    "hashtags": ["#Nike", "#MoveToZero"],
                },
                {
                    "platform": "Instagram",
                    "hook": "Built for athletes. Designed with the future in mind.",
                    "body": (
                        "From design labs to the track, Nike's Move to Zero roadmap highlights "
                        "efforts to reduce waste and carbon impact."
                    ),
                    "call_to_action": "Tap the link in bio to read the full story.",
                    "hashtags": ["#Nike", "#FutureOfSport"],
                },
            ],
            "newsletter": {
                "subject_line": "How Nike Approaches Innovation and Sustainability",
                "preview_text": "A closer look at Nike's Move to Zero initiative.",
                "markdown_content": (
                    "## Feature Story\n"
                    "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste "
                    "([Nike Newsroom](https://about.nike.com/en/newsroom/move-to-zero)).\n\n"
                    "## Quick Takeaways\n"
                    "- Verified focus on carbon and waste reduction.\n"
                    "- Consistent alignment between performance gear and long-term goals.\n"
                ),
            },
            "evidence_notes": ["All factual statements are grounded in Nike Newsroom."],
        }
    )


class TestWriterAgent(unittest.TestCase):
    """Verify Writer Agent deliverable generation, file saving, and validation."""

    def test_write_deliverables_success_and_saves_files(self) -> None:
        plan = _sample_plan()
        brief = _sample_brief()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with patch("agents.writer.generate_text", return_value=_sample_writer_json()):
                result = write_content_deliverables(
                    brand="Nike",
                    content_plan=plan,
                    research_brief=brief,
                    output_dir=out_dir,
                )

            self.assertIsInstance(result, WriterDeliverables)
            self.assertEqual(len(result.social_posts), 3)
            self.assertTrue((out_dir / "03_blog_draft.md").exists())
            self.assertTrue((out_dir / "04_social_posts.md").exists())
            self.assertTrue((out_dir / "05_newsletter.md").exists())

            blog_text = (out_dir / "03_blog_draft.md").read_text(encoding="utf-8")
            social_text = (out_dir / "04_social_posts.md").read_text(encoding="utf-8")
            news_text = (out_dir / "05_newsletter.md").read_text(encoding="utf-8")

            self.assertIn("Move to Zero", blog_text)
            self.assertIn("## Post 1: LinkedIn", social_text)
            self.assertIn("## Post 3: Instagram", social_text)
            self.assertIn("**Subject Line:**", news_text)

    def test_missing_research_evidence_adds_cautious_note(self) -> None:
        plan = _sample_plan()
        empty_brief = ResearchBrief(
            brand="Nike",
            research_questions=plan.research_questions,
            sources=[],
            claims=[],
            unsupported_or_conflicting=["No sources available."],
            limitations=["Search unavailable."],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with patch("agents.writer.generate_text", return_value=_sample_writer_json()):
                result = write_content_deliverables(
                    brand="Nike",
                    content_plan=plan,
                    research_brief=empty_brief,
                    output_dir=out_dir,
                )

            self.assertTrue(
                any("no verified claims" in note.lower() for note in result.evidence_notes)
            )
            self.assertTrue((out_dir / "03_blog_draft.md").exists())

    def test_incomplete_social_posts_raises_value_error(self) -> None:
        plan = _sample_plan()
        brief = _sample_brief()
        bad_payload = json.loads(_sample_writer_json())
        bad_payload["social_posts"] = bad_payload["social_posts"][:2]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("agents.writer.generate_text", return_value=json.dumps(bad_payload)):
                with self.assertRaises(ValueError) as ctx:
                    write_content_deliverables(
                        brand="Nike",
                        content_plan=plan,
                        research_brief=brief,
                        output_dir=Path(tmpdir),
                    )
                self.assertIn("invalid or incomplete output", str(ctx.exception).lower())

    def test_duplicate_social_posts_raises_value_error(self) -> None:
        plan = _sample_plan()
        brief = _sample_brief()
        bad_payload = json.loads(_sample_writer_json())
        bad_payload["social_posts"][1]["body"] = bad_payload["social_posts"][0]["body"]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("agents.writer.generate_text", return_value=json.dumps(bad_payload)):
                with self.assertRaises(ValueError) as ctx:
                    write_content_deliverables(
                        brand="Nike",
                        content_plan=plan,
                        research_brief=brief,
                        output_dir=Path(tmpdir),
                    )
                self.assertIn("distinct content", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
