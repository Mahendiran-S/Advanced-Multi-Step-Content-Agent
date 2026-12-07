"""Request-relevance validator for filtering off-topic requests before running the pipeline."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError

from agents.llm_client import LLMClientError, generate_text

_CONTENT_CREATION_INTENT_PATTERN = re.compile(
    r"\b(?:blog|article|newsletter|social\s+media|posts?|thread|caption|linkedin|instagram|"
    r"twitter|campaign|content|write|draft|create|compose|publish|research|showcase|"
    r"highlight|promote|summarize|analyze|report|overview|guide|copywriting|marketing)\b",
    re.IGNORECASE,
)

_OFF_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "mathematical calculation",
        re.compile(
            r"^\s*(?:calculate|compute|solve|evaluate|what\s+is\s+\d+)\b|"
            r"\b\d+\s*(?:multiplied\s+by|divided\s+by|plus|minus|times|\+|\-|\*|/)\s*\d+\b",
            re.IGNORECASE,
        ),
    ),
    (
        "joke or casual entertainment request",
        re.compile(
            r"\b(?:tell\s+me\s+a\s+joke|tell\s+a\s+joke|crack\s+a\s+joke|make\s+me\s+laugh|"
            r"tell\s+(?:me\s+)?a\s+riddle|sing\s+a\s+song)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "simple factual question",
        re.compile(
            r"^\s*(?:what\s+is\s+the\s+capital\s+of|who\s+is\s+the\s+(?:president|prime\s+minister|ceo)\s+of|"
            r"when\s+was\s+.+\s+born|how\s+(?:tall|old|far|many)\s+(?:is|are)|"
            r"where\s+is\s+.+\s+located)\b",
            re.IGNORECASE,
        ),
    ),
)

_RELEVANCE_SYSTEM_INSTRUCTION = """You are a strict Request Relevance Classifier for a research-based content creation agent.
This application ONLY handles research-based content creation (blogs, articles, social media posts, newsletters, brand/topic research campaigns) across any industry, technology, business, or general knowledge topic.
Reject off-topic requests such as simple math calculations, trivia/factual Q&A without content creation, jokes, or casual chat.
Return ONLY valid JSON matching the schema."""


class RelevanceResult(BaseModel):
    """Structured relevance classification outcome."""

    is_relevant: bool
    reason: str = Field(..., min_length=3)


def _strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def validate_request_relevance(
    brand: str,
    objective: str,
    use_llm_fallback: bool = True,
) -> RelevanceResult:
    """Validate whether a request is for research-based content creation.

    Uses fast deterministic checks first to avoid unnecessary API calls for clearly
    on-topic or clearly off-topic requests, with an optional fail-closed LLM check
    for ambiguous requests. Raises ValueError if off-topic or invalid.
    """
    clean_brand = (brand or "").strip()
    clean_objective = (objective or "").strip()

    if not clean_brand or not any(ch.isalnum() for ch in clean_brand):
        raise ValueError(
            "Invalid brand/topic: please provide a meaningful brand or topic name "
            "for research-based content creation."
        )

    if not clean_objective or not any(ch.isalnum() for ch in clean_objective):
        raise ValueError(
            "Invalid request: this application is designed for research-based content creation. "
            "Please provide a clear content creation objective."
        )

    has_content_intent = bool(_CONTENT_CREATION_INTENT_PATTERN.search(clean_objective))

    for category, pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(clean_objective) and not has_content_intent:
            raise ValueError(
                f"Off-topic request ({category}): this application is designed for "
                "research-based content creation (blog posts, social media posts, and newsletters), "
                "not general Q&A, calculations, or jokes."
            )

    # Simple question ending with '?' and no content-creation intent
    if clean_objective.endswith("?") and not has_content_intent:
        raise ValueError(
            "Off-topic request (general question): this application is designed for "
            "research-based content creation (blog posts, social media posts, and newsletters). "
            "Please describe the content you would like created."
        )

    # Clear content-creation intent -> accept without extra LLM call
    if has_content_intent:
        return RelevanceResult(
            is_relevant=True,
            reason="Request specifies research-based content creation.",
        )

    if not use_llm_fallback:
        raise ValueError(
            "Off-topic or unclear request: this application is designed for "
            "research-based content creation. Please specify what content you want created."
        )

    # Ambiguous request: classify via LLM and fail closed on API errors
    prompt = (
        f"Brand/Topic: {clean_brand}\n"
        f"User Objective: {clean_objective}\n\n"
        "Is this a request for research-based content creation?"
    )
    try:
        raw_response = generate_text(
            prompt=prompt,
            system_instruction=_RELEVANCE_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=RelevanceResult,
            agent_name="relevance_validator",
        )
    except LLMClientError as exc:
        raise ValueError(
            f"Unable to verify request relevance due to validation service error: {exc}"
        ) from exc

    cleaned_json = _strip_markdown_fences(raw_response)
    try:
        result = RelevanceResult.model_validate_json(cleaned_json)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Unable to verify request relevance due to invalid classifier response: {exc}"
        ) from exc

    if not result.is_relevant:
        raise ValueError(
            f"Off-topic request: this application is designed for research-based content creation. "
            f"({result.reason})"
        )

    return result
