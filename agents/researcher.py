"""Researcher Agent: gathers, verifies, and structures brand evidence from web sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

import config
from agents.llm_client import generate_text
from agents.planner import ContentPlan
from tools.research_tools import fetch_page, web_search

_TRUSTED_PUBLICATIONS = (
    "reuters.com",
    "bloomberg.com",
    "cnbc.com",
    "wsj.com",
    "ft.com",
    "apnews.com",
    "bbc.com",
    "nytimes.com",
    "forbes.com",
    "sec.gov",
    "businesswire.com",
    "prnewswire.com",
)


class SourceRecord(BaseModel):
    """Metadata and excerpt for a single source consulted during research."""

    url: str
    title: str
    domain: str
    reliability_tier: str = Field(..., description="high, medium, or low")
    reliability_note: str
    fetched: bool
    excerpt: str = ""
    fetch_error: str | None = None


class EvidenceClaim(BaseModel):
    """A factual claim paired with its supporting evidence and source."""

    claim: str = Field(..., min_length=5)
    evidence_excerpt: str = Field(..., min_length=5)
    source_url: str = Field(..., min_length=5)
    source_title: str = Field(..., min_length=1)
    verification_level: str = Field(
        ..., description="full_page_verified, snippet_only, or unverified"
    )
    reliability_note: str = Field(..., min_length=3)


class _SynthesizedResearch(BaseModel):
    """Structured LLM synthesis of gathered sources."""

    claims: list[EvidenceClaim] = Field(default_factory=list)
    unsupported_or_conflicting: list[str] = Field(default_factory=list)


class ResearchBrief(BaseModel):
    """Complete structured research brief returned by the Researcher Agent."""

    brand: str
    research_questions: list[str]
    sources: list[SourceRecord]
    claims: list[EvidenceClaim]
    unsupported_or_conflicting: list[str]
    limitations: list[str]


_RESEARCHER_SYSTEM_INSTRUCTION = """You are a meticulous Research Analyst (Researcher Agent).
Your job is to synthesize ONLY the provided source excerpts into verified factual claims.

Strict rules:
1. NEVER invent facts, statistics, dates, or quotations not explicitly present in the provided sources.
2. Every claim MUST reference an exact source_url and source_title from the provided sources.
3. Do NOT treat search-result snippets alone as fully verified evidence:
   - If the source has fetched=true, set verification_level="full_page_verified".
   - If the source has fetched=false (snippet only), set verification_level="snippet_only" and note that full-page verification was unavailable.
4. If any research question lacks reliable evidence or sources conflict, record that clearly in unsupported_or_conflicting.
5. Return ONLY valid JSON matching the requested schema."""


def classify_source_reliability(domain: str, brand: str) -> tuple[str, str]:
    """Classify a domain's reliability and return (tier, explanation)."""
    clean_domain = domain.lower().strip()
    brand_slug = "".join(ch for ch in brand.lower() if ch.isalnum())

    if brand_slug and brand_slug in clean_domain:
        return "high", "Official brand domain (primary source)"
    if any(clean_domain == pub or clean_domain.endswith(f".{pub}") for pub in _TRUSTED_PUBLICATIONS):
        return "high", "Reputable financial, news, regulatory, or wire publication"
    if clean_domain.endswith((".gov", ".edu")):
        return "high", "Government or academic institution"
    if clean_domain.endswith(".org"):
        return "medium", "Non-profit or organization domain; verify primary citations"
    return "medium", "General web publication; check primary source attribution"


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


def _gather_sources(
    brand: str,
    questions: list[str],
    max_results_per_query: int,
    max_pages_to_fetch: int,
) -> tuple[list[SourceRecord], list[str]]:
    """Run web_search for each question and fetch top prioritized pages."""
    limitations: list[str] = []
    candidates: dict[str, dict[str, Any]] = {}

    for question in questions:
        search_res = web_search(
            query=question,
            max_results=max_results_per_query,
            agent_name="researcher",
        )
        if search_res.get("status") == "error":
            err = search_res.get("error") or "Unknown search error"
            limitations.append(f"Search failed for '{question}': {err}")
            continue

        results = search_res.get("results", [])
        if not results:
            limitations.append(f"No search results found for '{question}'.")
            continue

        for item in results:
            url = str(item.get("url", "")).strip()
            if not url or url in candidates:
                continue
            domain = str(item.get("domain", "")).strip()
            tier, note = classify_source_reliability(domain, brand)
            candidates[url] = {
                "url": url,
                "title": str(item.get("title", "Untitled")).strip() or "Untitled",
                "domain": domain,
                "snippet": str(item.get("content", "")).strip(),
                "reliability_tier": tier,
                "reliability_note": note,
            }

    # Prioritize high-reliability sources first
    tier_rank = {"high": 0, "medium": 1, "low": 2}
    ordered_candidates = sorted(
        candidates.values(),
        key=lambda item: tier_rank.get(item["reliability_tier"], 2),
    )

    sources: list[SourceRecord] = []
    for idx, cand in enumerate(ordered_candidates):
        url = cand["url"]
        if idx < max_pages_to_fetch:
            page_res = fetch_page(url=url, agent_name="researcher")
            if page_res.get("status") == "success" and page_res.get("content"):
                sources.append(
                    SourceRecord(
                        url=url,
                        title=page_res.get("title") or cand["title"],
                        domain=cand["domain"],
                        reliability_tier=cand["reliability_tier"],
                        reliability_note=cand["reliability_note"],
                        fetched=True,
                        excerpt=page_res["content"],
                        fetch_error=None,
                    )
                )
            else:
                fetch_err = page_res.get("error") or "Page could not be fetched"
                limitations.append(
                    f"Could not fetch '{url}' ({fetch_err}); using search snippet only."
                )
                sources.append(
                    SourceRecord(
                        url=url,
                        title=cand["title"],
                        domain=cand["domain"],
                        reliability_tier=cand["reliability_tier"],
                        reliability_note=(
                            f"{cand['reliability_note']} (snippet only; full page fetch failed)"
                        ),
                        fetched=False,
                        excerpt=cand["snippet"],
                        fetch_error=fetch_err,
                    )
                )
        else:
            sources.append(
                SourceRecord(
                    url=url,
                    title=cand["title"],
                    domain=cand["domain"],
                    reliability_tier=cand["reliability_tier"],
                    reliability_note=f"{cand['reliability_note']} (snippet only; not fetched)",
                    fetched=False,
                    excerpt=cand["snippet"],
                    fetch_error=None,
                )
            )

    return sources, limitations


def conduct_research(
    brand: str,
    content_plan: ContentPlan,
    research_questions: list[str] | None = None,
    max_results_per_query: int = 3,
    max_pages_to_fetch: int = 5,
    output_path: Path | None = None,
) -> ResearchBrief:
    """Run the Researcher Agent, save output/02_research_brief.md, and return ResearchBrief."""
    target_brand = (brand or content_plan.brand or config.DEFAULT_BRAND).strip()
    if not target_brand:
        raise ValueError("Target brand cannot be empty.")

    questions = research_questions if research_questions is not None else content_plan.research_questions
    clean_questions = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
    if not clean_questions:
        raise ValueError("At least one research question is required.")

    sources, limitations = _gather_sources(
        brand=target_brand,
        questions=clean_questions,
        max_results_per_query=max_results_per_query,
        max_pages_to_fetch=max_pages_to_fetch,
    )

    if not sources:
        brief = ResearchBrief(
            brand=target_brand,
            research_questions=clean_questions,
            sources=[],
            claims=[],
            unsupported_or_conflicting=[
                "No external sources were retrieved; all research questions remain unsupported."
            ],
            limitations=limitations or ["No sources could be retrieved from web search."],
        )
        save_target = output_path or (config.OUTPUT_DIR / "02_research_brief.md")
        save_target.parent.mkdir(parents=True, exist_ok=True)
        save_target.write_text(format_research_brief_markdown(brief), encoding="utf-8")
        return brief

    sources_payload = [
        {
            "url": s.url,
            "title": s.title,
            "domain": s.domain,
            "reliability_tier": s.reliability_tier,
            "reliability_note": s.reliability_note,
            "fetched": s.fetched,
            "excerpt": s.excerpt[:2000],
        }
        for s in sources
    ]

    prompt = (
        f"Brand: {target_brand}\n"
        f"Content Objective: {content_plan.objective}\n\n"
        f"Research Questions:\n"
        + "\n".join(f"- {q}" for q in clean_questions)
        + "\n\nCollected Sources (JSON):\n"
        + json.dumps(sources_payload, ensure_ascii=False, indent=2)
        + "\n\nExtract verified factual claims needed for the blog, 3 social media posts, "
        "and newsletter. Note any unsupported questions or conflicting details."
    )

    raw_response = generate_text(
        prompt=prompt,
        system_instruction=_RESEARCHER_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=_SynthesizedResearch,
        agent_name="researcher",
    )

    cleaned_json = _strip_markdown_fences(raw_response)
    try:
        synthesized = _SynthesizedResearch.model_validate_json(cleaned_json)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Researcher Agent received invalid structured output from Gemini: {exc}"
        ) from exc

    brief = ResearchBrief(
        brand=target_brand,
        research_questions=clean_questions,
        sources=sources,
        claims=synthesized.claims,
        unsupported_or_conflicting=synthesized.unsupported_or_conflicting,
        limitations=limitations,
    )

    save_target = output_path or (config.OUTPUT_DIR / "02_research_brief.md")
    save_target.parent.mkdir(parents=True, exist_ok=True)
    save_target.write_text(format_research_brief_markdown(brief), encoding="utf-8")
    return brief


def format_research_brief_markdown(brief: ResearchBrief) -> str:
    """Render a ResearchBrief into a readable Markdown report."""
    lines = [
        f"# Research Brief: {brief.brand}",
        "",
        "## Research Questions",
        *[f"{idx}. {q}" for idx, q in enumerate(brief.research_questions, start=1)],
        "",
        "## Verified & Extracted Claims",
    ]

    if not brief.claims:
        lines.append("- No verified claims could be extracted from the available sources.")
    else:
        for idx, item in enumerate(brief.claims, start=1):
            lines.extend(
                [
                    f"### Claim {idx}",
                    f"- **Claim:** {item.claim}",
                    f"- **Evidence Excerpt:** {item.evidence_excerpt}",
                    f"- **Source:** [{item.source_title}]({item.source_url})",
                    f"- **Verification Level:** `{item.verification_level}`",
                    f"- **Reliability Note:** {item.reliability_note}",
                    "",
                ]
            )

    lines.extend(["", "## Sources Consulted"])
    if not brief.sources:
        lines.append("- None")
    else:
        for src in brief.sources:
            status_label = "Full page fetched" if src.fetched else "Snippet only"
            lines.append(
                f"- [{src.title}]({src.url}) (`{src.domain}`) — "
                f"Reliability: **{src.reliability_tier}** | {status_label} | {src.reliability_note}"
            )

    lines.extend(["", "## Unsupported or Conflicting Information"])
    if not brief.unsupported_or_conflicting:
        lines.append("- None identified.")
    else:
        lines.extend(f"- {note}" for note in brief.unsupported_or_conflicting)

    lines.extend(["", "## Research Limitations"])
    if not brief.limitations:
        lines.append("- None.")
    else:
        lines.extend(f"- {lim}" for lim in brief.limitations)

    return "\n".join(lines)
