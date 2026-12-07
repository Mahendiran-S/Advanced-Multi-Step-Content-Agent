"""Unit tests for agents/researcher.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.planner import BlogPlan, ContentPlan, NewsletterPlan, SocialPostPlan
from agents.researcher import (
    ResearchBrief,
    classify_source_reliability,
    conduct_research,
)


def _sample_content_plan() -> ContentPlan:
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
                angle="Quick stat",
                key_message="Verified sustainability highlight",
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


class TestResearcherAgent(unittest.TestCase):
    """Verify Researcher Agent source prioritization, evidence handling, and edge cases."""

    def test_source_reliability_classification(self) -> None:
        tier_official, _ = classify_source_reliability("about.nike.com", "Nike")
        tier_reuters, _ = classify_source_reliability("www.reuters.com", "Nike")
        tier_blog, _ = classify_source_reliability("randomsneakerblog.example", "Nike")

        self.assertEqual(tier_official, "high")
        self.assertEqual(tier_reuters, "high")
        self.assertEqual(tier_blog, "medium")

    def test_domain_spoofing_and_url_normalization(self) -> None:
        # Exact trusted domain & legitimate subdomain
        self.assertEqual(classify_source_reliability("https://nike.com/article", "Nike")[0], "high")
        self.assertEqual(classify_source_reliability("https://www.nike.com/article", "Nike")[0], "high")

        # Spoofed trusted-domain suffixes, unrelated hostnames, and lookalikes
        self.assertEqual(classify_source_reliability("https://nike.com.example.org/article", "Nike")[0], "low")
        self.assertEqual(classify_source_reliability("https://nike-official.example.com/article", "Nike")[0], "low")
        self.assertEqual(classify_source_reliability("https://notnike.com/article", "Nike")[0], "low")
        self.assertEqual(classify_source_reliability("https://www.nike.com.attacker.org/article", "Nike")[0], "low")

        # Uppercase and trailing-dot normalization
        self.assertEqual(classify_source_reliability("https://WWW.NIKE.COM/article", "Nike")[0], "high")
        self.assertEqual(classify_source_reliability("https://www.nike.com./article", "Nike")[0], "high")

        # Malformed URLs
        self.assertEqual(classify_source_reliability("not a valid url", "Nike")[0], "low")
        self.assertEqual(classify_source_reliability("ftp://nike.com/file", "Nike")[0], "low")
        self.assertEqual(classify_source_reliability("", "Nike")[0], "low")

        # Unknown domain is not trusted as 'high' & legitimate trusted publication is 'high'
        self.assertNotEqual(classify_source_reliability("https://example.com/article", "Nike")[0], "high")
        self.assertEqual(classify_source_reliability("https://www.reuters.com/business", "Nike")[0], "high")

    def test_conduct_research_success_and_saves_file(self) -> None:
        plan = _sample_content_plan()

        def fake_search(query: str, max_results: int = 3, agent_name: str = "researcher") -> dict:
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Random Blog Post",
                        "url": "https://randomblog.example/nike",
                        "domain": "randomblog.example",
                        "content": "Nike is popular.",
                        "score": 0.6,
                    },
                    {
                        "title": "Nike Newsroom: Move to Zero",
                        "url": "https://about.nike.com/en/newsroom/move-to-zero",
                        "domain": "about.nike.com",
                        "content": "Nike aims to reduce carbon emissions across its supply chain.",
                        "score": 0.95,
                    },
                ],
                "error": None,
            }

        def fake_fetch(url: str, max_chars: int = 4000, timeout: int = 10, agent_name: str = "researcher") -> dict:
            return {
                "status": "success",
                "url": url,
                "domain": "about.nike.com" if "nike.com" in url else "randomblog.example",
                "title": "Nike Newsroom: Move to Zero",
                "content": "Official Nike report detailing Move to Zero sustainability initiatives.",
                "error": None,
            }

        synthesized_json = json.dumps(
            {
                "claims": [
                    {
                        "claim": "Nike's Move to Zero initiative focuses on reducing carbon emissions.",
                        "evidence_excerpt": "Official Nike report detailing Move to Zero sustainability initiatives.",
                        "source_url": "https://about.nike.com/en/newsroom/move-to-zero",
                        "source_title": "Nike Newsroom: Move to Zero",
                        "verification_level": "full_page_verified",
                        "reliability_note": "Official brand domain (primary source)",
                    }
                ],
                "unsupported_or_conflicting": [
                    "No verified 2026 unit sales breakdown was found in the retrieved sources."
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "02_research_brief.md"
            with (
                patch("agents.researcher.web_search", side_effect=fake_search),
                patch("agents.researcher.fetch_page", side_effect=fake_fetch),
                patch("agents.researcher.generate_text", return_value=synthesized_json),
            ):
                brief = conduct_research(
                    brand="Nike",
                    content_plan=plan,
                    output_path=out_file,
                )

            self.assertIsInstance(brief, ResearchBrief)
            self.assertEqual(brief.sources[0].domain, "about.nike.com")
            self.assertEqual(len(brief.claims), 1)
            self.assertEqual(len(brief.unsupported_or_conflicting), 1)
            self.assertTrue(out_file.exists())
            saved_text = out_file.read_text(encoding="utf-8")
            self.assertIn("# Research Brief: Nike", saved_text)
            self.assertIn("https://about.nike.com/en/newsroom/move-to-zero", saved_text)

    def test_empty_search_results_handled_safely(self) -> None:
        plan = _sample_content_plan()
        empty_search = {"status": "success", "query": "q", "results": [], "error": None}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "02_research_brief.md"
            with patch("agents.researcher.web_search", return_value=empty_search):
                brief = conduct_research(
                    brand="Nike",
                    content_plan=plan,
                    output_path=out_file,
                )

            self.assertEqual(brief.sources, [])
            self.assertEqual(brief.claims, [])
            self.assertTrue(len(brief.limitations) >= 1)
            self.assertTrue(len(brief.unsupported_or_conflicting) >= 1)
            self.assertTrue(out_file.exists())

    def test_inaccessible_page_records_limitation(self) -> None:
        plan = _sample_content_plan()
        search_res = {
            "status": "success",
            "query": "q",
            "results": [
                {
                    "title": "Nike Investor Relations",
                    "url": "https://investors.nike.com/overview",
                    "domain": "investors.nike.com",
                    "content": "Nike investor overview snippet.",
                    "score": 0.9,
                }
            ],
            "error": None,
        }
        failed_fetch = {
            "status": "error",
            "url": "https://investors.nike.com/overview",
            "domain": "investors.nike.com",
            "title": "",
            "content": "",
            "error": "Request failed: HTTPError: 403 Forbidden",
        }
        synthesized_json = json.dumps(
            {
                "claims": [
                    {
                        "claim": "Nike maintains an investor relations overview page.",
                        "evidence_excerpt": "Nike investor overview snippet.",
                        "source_url": "https://investors.nike.com/overview",
                        "source_title": "Nike Investor Relations",
                        "verification_level": "snippet_only",
                        "reliability_note": "Official brand domain; snippet only because full page returned 403.",
                    }
                ],
                "unsupported_or_conflicting": [],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "02_research_brief.md"
            with (
                patch("agents.researcher.web_search", return_value=search_res),
                patch("agents.researcher.fetch_page", return_value=failed_fetch),
                patch("agents.researcher.generate_text", return_value=synthesized_json),
            ):
                brief = conduct_research(
                    brand="Nike",
                    content_plan=plan,
                    output_path=out_file,
                )

            self.assertFalse(brief.sources[0].fetched)
            self.assertIn("403 Forbidden", brief.limitations[0])
            self.assertEqual(brief.claims[0].verification_level, "snippet_only")


if __name__ == "__main__":
    unittest.main()
