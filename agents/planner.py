"""Planner Agent: creates a structured multi-format content plan without inventing facts."""

from __future__ import annotations

import json
import re
from pydantic import BaseModel, Field, ValidationError, field_validator

import config
from agents.llm_client import generate_text


class BlogPlan(BaseModel):
    """Outline for the single blog article."""

    title_idea: str = Field(..., min_length=3)
    angle: str = Field(..., min_length=5)
    key_sections: list[str] = Field(..., min_length=3)


class SocialPostPlan(BaseModel):
    """Outline for a single social media post."""

    platform: str = Field(..., min_length=1)
    angle: str = Field(..., min_length=5)
    key_message: str = Field(..., min_length=5)
    call_to_action: str = Field(..., min_length=3)


class NewsletterPlan(BaseModel):
    """Outline for the email newsletter."""

    subject_line_idea: str = Field(..., min_length=3)
    hook: str = Field(..., min_length=5)
    key_sections: list[str] = Field(..., min_length=2)
    call_to_action: str = Field(..., min_length=3)


class ContentPlan(BaseModel):
    """Validated content plan produced by the Planner Agent."""

    brand: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=5)
    target_audience: str = Field(..., min_length=5)
    content_goals: list[str] = Field(..., min_length=2)
    key_topics: list[str] = Field(..., min_length=2)
    tone: str = Field(..., min_length=3)
    research_questions: list[str] = Field(..., min_length=3)
    blog_plan: BlogPlan
    social_posts_plan: list[SocialPostPlan]
    newsletter_plan: NewsletterPlan

    @field_validator("social_posts_plan")
    @classmethod
    def check_three_social_posts(cls, posts: list[SocialPostPlan]) -> list[SocialPostPlan]:
        """Ensure exactly three social media posts are planned."""
        if len(posts) != 3:
            raise ValueError(f"Expected exactly 3 social post plans, got {len(posts)}.")
        return posts


_PLANNER_SYSTEM_INSTRUCTION = """You are a senior content strategist (Planner Agent).
Your job is to create a clear, structured content plan for a target brand and objective.

Strict rules:
1. Do NOT invent factual claims, statistics, product specs, revenue numbers, dates, or quotes.
2. Leave all factual verification to the Researcher Agent by writing specific, verifiable research_questions.
3. Plan all three required deliverables:
   - One blog article (blog_plan)
   - Exactly three social media posts (social_posts_plan, e.g., LinkedIn, X/Twitter, Instagram)
   - One newsletter (newsletter_plan)
4. Return ONLY valid JSON matching the requested schema."""


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


_VAGUE_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:write|create|make|generate|do|give me)\s+(?:something|anything|content|a post|posts|text|stuff)\.?$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:help|help me|test|idk|anything)\.?$", re.IGNORECASE),
)

_EXACT_WORD_COUNT_PATTERN = re.compile(
    r"\b(?:exactly|strictly|precisely)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)
_MIN_WORD_COUNT_PATTERN = re.compile(
    r"\b(?:at least|minimum(?: of)?|more than|over)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)
_MAX_WORD_COUNT_PATTERN = re.compile(
    r"\b(?:at most|maximum(?: of)?|under|less than|no more than)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)


def validate_user_request(
    brand: str | None,
    objective: str | None,
) -> tuple[str, str]:
    """Validate target brand and objective for emptiness, length, vagueness, and contradictions."""
    if brand is None:
        clean_brand = config.DEFAULT_BRAND.strip()
    else:
        clean_brand = brand.strip()
    if not clean_brand:
        raise ValueError(
            "Target brand cannot be empty or whitespace-only. Please provide a brand name."
        )
    if len(clean_brand) > config.MAX_BRAND_LENGTH:
        raise ValueError(
            f"Target brand exceeds maximum length of {config.MAX_BRAND_LENGTH} characters."
        )

    if objective is None:
        raise ValueError(
            "Clarification needed: content objective is missing. Please describe what you want created."
        )
    clean_objective = objective.strip()
    if not clean_objective:
        raise ValueError(
            "Content objective cannot be empty or whitespace-only. Please describe your content goal."
        )
    if len(clean_objective) > config.MAX_OBJECTIVE_LENGTH:
        raise ValueError(
            f"Content objective exceeds maximum length of {config.MAX_OBJECTIVE_LENGTH} characters."
        )

    # Check for vague / missing-topic requests
    words = clean_objective.split()
    if any(pat.match(clean_objective) for pat in _VAGUE_REQUEST_PATTERNS) or (
        len(words) < 3 and len(clean_objective) < 20
    ):
        raise ValueError(
            "Clarification needed: your request is missing essential topic details. "
            "Please specify the product, theme, or campaign goal you want covered."
        )

    # Check for contradictory exact word-count requirements
    exact_counts = {int(m) for m in _EXACT_WORD_COUNT_PATTERN.findall(clean_objective)}
    if len(exact_counts) > 1:
        counts_str = " and ".join(str(c) for c in sorted(exact_counts))
        raise ValueError(
            f"Conflicting requirements detected: contradictory word-count constraints ({counts_str} words)."
        )

    min_counts = [int(m) for m in _MIN_WORD_COUNT_PATTERN.findall(clean_objective)]
    max_counts = [int(m) for m in _MAX_WORD_COUNT_PATTERN.findall(clean_objective)]
    if min_counts and max_counts and max(min_counts) > min(max_counts):
        raise ValueError(
            f"Conflicting requirements detected: minimum word count ({max(min_counts)}) "
            f"exceeds maximum word count ({min(max_counts)})."
        )

    # Check if objective explicitly excludes the target brand
    escaped_brand = re.escape(clean_brand)
    exclusion_pattern = re.compile(
        rf"\b(?:do\s+not|don't|never|avoid)\s+mention(?:ing)?\s+{escaped_brand}\b|"
        rf"\bexclude\s+{escaped_brand}\b",
        re.IGNORECASE,
    )
    if exclusion_pattern.search(clean_objective):
        raise ValueError(
            f"Conflicting requirements detected: objective asks to exclude target brand '{clean_brand}'."
        )

    return clean_brand, clean_objective


def create_content_plan(
    brand: str | None = None,
    objective: str = (
        "Showcase the brand's current strategy, product innovation, and sustainability "
        "initiatives across a blog post, social media, and a newsletter."
    ),
) -> ContentPlan:
    """Run the Planner Agent to generate and validate a structured ContentPlan."""
    target_brand, clean_objective = validate_user_request(brand=brand, objective=objective)

    prompt = (
        f"Create a structured content plan for:\n"
        f"- Brand: {target_brand}\n"
        f"- Content Objective: {clean_objective}\n\n"
        f"Remember: Do not invent facts or numbers. Formulate 4 to 6 specific "
        f"research_questions for the Researcher Agent to verify with reliable sources."
    )

    raw_response = generate_text(
        prompt=prompt,
        system_instruction=_PLANNER_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=ContentPlan,
        agent_name="planner",
    )

    cleaned_json = _strip_markdown_fences(raw_response)
    try:
        return ContentPlan.model_validate_json(cleaned_json)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Planner Agent received an invalid or incomplete plan from Gemini: {exc}"
        ) from exc


def format_content_plan_markdown(plan: ContentPlan) -> str:
    """Render a ContentPlan into a readable Markdown document."""
    lines = [
        f"# Content Plan: {plan.brand}",
        "",
        f"**Objective:** {plan.objective}",
        f"**Target Audience:** {plan.target_audience}",
        f"**Tone:** {plan.tone}",
        "",
        "## Content Goals",
        *[f"- {goal}" for goal in plan.content_goals],
        "",
        "## Key Topics",
        *[f"- {topic}" for topic in plan.key_topics],
        "",
        "## Research Questions (For Researcher Agent)",
        *[f"{idx}. {q}" for idx, q in enumerate(plan.research_questions, start=1)],
        "",
        "## 1. Blog Article Plan",
        f"- **Title Idea:** {plan.blog_plan.title_idea}",
        f"- **Angle:** {plan.blog_plan.angle}",
        "- **Key Sections:**",
        *[f"  - {sec}" for sec in plan.blog_plan.key_sections],
        "",
        "## 2. Social Media Posts Plan (3 Posts)",
    ]
    for idx, post in enumerate(plan.social_posts_plan, start=1):
        lines.extend(
            [
                f"### Post {idx}: {post.platform}",
                f"- **Angle:** {post.angle}",
                f"- **Key Message:** {post.key_message}",
                f"- **CTA:** {post.call_to_action}",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Newsletter Plan",
            f"- **Subject Line Idea:** {plan.newsletter_plan.subject_line_idea}",
            f"- **Hook:** {plan.newsletter_plan.hook}",
            "- **Key Sections:**",
            *[f"  - {sec}" for sec in plan.newsletter_plan.key_sections],
            f"- **CTA:** {plan.newsletter_plan.call_to_action}",
        ]
    )
    return "\n".join(lines)
