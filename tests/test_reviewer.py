"""Unit tests for agents/reviewer.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.planner import BlogPlan, ContentPlan, NewsletterPlan, SocialPostPlan
from agents.researcher import EvidenceClaim, ResearchBrief, SourceRecord
from agents.reviewer import ReviewReport, review_content
from agents.writer import BlogDraft, NewsletterDraft, SocialPost


def _sample_plan() -> ContentPlan:
    return ContentPlan(
        brand="Nike",
        objective="Highlight product innovation and sustainability.",
        target_audience="Athletes and sustainability-conscious consumers",
        content_goals=["Educate on innovation", "Share verified milestones"],
        key_topics=["Performance footwear", "Move to Zero"],
        tone="Authoritative and inspiring",
        research_questions=[
            "What are Nike's latest Move to Zero updates?",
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
                excerpt="Nike Move to Zero focuses on reducing carbon emissions and waste.",
            )
        ],
        claims=[
            EvidenceClaim(
                claim="Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
                evidence_excerpt="Nike Move to Zero focuses on reducing carbon emissions and waste.",
                source_url="https://about.nike.com/en/newsroom/move-to-zero",
                source_title="Nike Newsroom: Move to Zero",
                verification_level="full_page_verified",
                reliability_note="Official brand domain (primary source)",
            )
        ],
        unsupported_or_conflicting=[],
        limitations=[],
    )


def _sample_deliverables_with_unsupported_claim() -> tuple[BlogDraft, list[SocialPost], NewsletterDraft]:
    blog = BlogDraft(
        title="Inside Nike's Innovation Strategy",
        markdown_content=(
            "# Inside Nike's Innovation Strategy\n\n"
            "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.\n"
            "Deliberate unverified claim: Nike reduced global factory emissions by 92% in 2025.\n"
        ),
    )
    socials = [
        SocialPost(
            platform="LinkedIn",
            hook="Nike's sustainability direction.",
            body="Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
            call_to_action="Read more.",
            hashtags=["#Nike"],
        ),
        SocialPost(
            platform="X",
            hook="Quick Nike update.",
            body="Move to Zero is Nike's commitment to cutting carbon and waste.",
            call_to_action="See thread.",
            hashtags=["#MoveToZero"],
        ),
        SocialPost(
            platform="Instagram",
            hook="Built for the future.",
            body="Nike continues to align athletic performance with waste reduction.",
            call_to_action="Link in bio.",
            hashtags=["#Nike"],
        ),
    ]
    newsletter = NewsletterDraft(
        subject_line="Nike Innovation Brief",
        preview_text="A look at Move to Zero.",
        markdown_content=(
            "## Feature Story\n"
            "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.\n"
        ),
    )
    return blog, socials, newsletter


class TestReviewerAgent(unittest.TestCase):
    """Verify Reviewer Agent claim auditing, guardrails, and report generation."""

    def test_supported_unsupported_and_contradicted_claims(self) -> None:
        plan = _sample_plan()
        brief = _sample_brief()
        blog, socials, newsletter = _sample_deliverables_with_unsupported_claim()

        mock_review_json = json.dumps(
            {
                "claim_reviews": [
                    {
                        "claim_text": "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
                        "deliverable": "Blog Draft",
                        "status": "supported",
                        "source_url": "https://about.nike.com/en/newsroom/move-to-zero",
                        "reason": "Directly supported by official Nike Newsroom source in the Research Brief.",
                    },
                    {
                        "claim_text": "Nike reduced global factory emissions by 92% in 2025.",
                        "deliverable": "Blog Draft",
                        "status": "unsupported",
                        "source_url": None,
                        "reason": "No source or statistic in the Research Brief supports a 92% emissions reduction.",
                    },
                    {
                        "claim_text": "Nike abandoned its Move to Zero program in 2024.",
                        "deliverable": "Social Post 2 (X)",
                        "status": "contradicted",
                        "source_url": "https://about.nike.com/en/newsroom/move-to-zero",
                        "reason": "Contradicts the Research Brief showing Move to Zero is active.",
                    },
                ],
                "quality_feedback": {
                    "plan_alignment": "Aligned with target audience and tone.",
                    "clarity_and_tone": "Clear, professional, and engaging.",
                    "repetition_or_misleading_issues": [
                        "Unverified 92% emissions statistic in Blog Draft is misleading."
                    ],
                    "improvement_suggestions": [
                        "Remove the unsupported 92% emissions claim or replace with verified data."
                    ],
                },
                "summary_of_issues": [
                    "1 unsupported statistical claim found in Blog Draft.",
                    "1 contradicted claim flagged.",
                ],
                "recommended_corrections": [
                    "Delete 'Nike reduced global factory emissions by 92% in 2025.' from Blog Draft."
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "06_review_report.md"
            with patch("agents.reviewer.generate_text", return_value=mock_review_json):
                report = review_content(
                    content_plan=plan,
                    research_brief=brief,
                    blog_draft=blog,
                    social_posts=socials,
                    newsletter=newsletter,
                    output_path=out_file,
                )

            self.assertIsInstance(report, ReviewReport)
            statuses = {c.claim_text: c.status for c in report.claim_reviews}
            self.assertEqual(
                statuses["Nike's Move to Zero initiative focuses on reducing carbon emissions and waste."],
                "supported",
            )
            self.assertEqual(
                statuses["Nike reduced global factory emissions by 92% in 2025."],
                "unsupported",
            )
            self.assertEqual(
                statuses["Nike abandoned its Move to Zero program in 2024."],
                "contradicted",
            )
            self.assertTrue(out_file.exists())
            md = out_file.read_text(encoding="utf-8")
            self.assertIn("# Review Report: Nike", md)
            self.assertIn("92% in 2025", md)
            self.assertIn("`unsupported`", md)

    def test_missing_evidence_guardrail_downgrades_supported_claim(self) -> None:
        plan = _sample_plan()
        empty_brief = ResearchBrief(
            brand="Nike",
            research_questions=["Q1"],
            sources=[],
            claims=[],
            unsupported_or_conflicting=["No evidence retrieved."],
            limitations=[],
        )
        blog, socials, newsletter = _sample_deliverables_with_unsupported_claim()

        # Simulate LLM mistakenly marking a claim as "supported" without a valid brief URL
        overconfident_json = json.dumps(
            {
                "claim_reviews": [
                    {
                        "claim_text": "Nike's Move to Zero initiative focuses on reducing carbon emissions and waste.",
                        "deliverable": "Blog Draft",
                        "status": "supported",
                        "source_url": "https://unverified-invented-url.example/nike",
                        "reason": "Sounds plausible.",
                    }
                ],
                "quality_feedback": {
                    "plan_alignment": "Aligned.",
                    "clarity_and_tone": "Clear.",
                    "repetition_or_misleading_issues": [],
                    "improvement_suggestions": [],
                },
                "summary_of_issues": [],
                "recommended_corrections": [],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "06_review_report.md"
            with patch("agents.reviewer.generate_text", return_value=overconfident_json):
                report = review_content(
                    content_plan=plan,
                    research_brief=empty_brief,
                    blog_draft=blog,
                    social_posts=socials,
                    newsletter=newsletter,
                    output_path=out_file,
                )

            self.assertEqual(report.claim_reviews[0].status, "needs verification")
            self.assertIn("Downgraded", report.claim_reviews[0].reason)

    def test_incomplete_gemini_response_raises_value_error(self) -> None:
        plan = _sample_plan()
        brief = _sample_brief()
        blog, socials, newsletter = _sample_deliverables_with_unsupported_claim()

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("agents.reviewer.generate_text", return_value="{bad json"):
                with self.assertRaises(ValueError) as ctx:
                    review_content(
                        content_plan=plan,
                        research_brief=brief,
                        blog_draft=blog,
                        social_posts=socials,
                        newsletter=newsletter,
                        output_path=Path(tmpdir) / "06_review_report.md",
                    )
                self.assertIn("invalid or incomplete output", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
