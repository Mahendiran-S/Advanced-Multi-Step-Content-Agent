"""CLI entry point and orchestrator for the Multi-Step Content Agent pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import config
from agents.llm_client import LLMClientError
from agents.planner import (
    create_content_plan,
    format_content_plan_markdown,
    validate_user_request,
)
from agents.relevance_validator import validate_request_relevance
from agents.researcher import conduct_research
from agents.reviewer import review_content
from agents.writer import write_content_deliverables
from tools.resource_guard import (
    ResourceGuard,
    ResourceLimitError,
    reset_active_guard,
    set_active_guard,
)

DEFAULT_OBJECTIVE = (
    "Showcase the brand's current strategy, product innovation, and sustainability "
    "initiatives across a blog post, three social media posts, and a newsletter."
)


class PipelineError(RuntimeError):
    """Raised when a critical stage in the multi-agent pipeline fails."""


def run_pipeline(
    brand: str | None = None,
    objective: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Planner -> Researcher -> Writer -> Reviewer sequentially."""
    resolved_objective = DEFAULT_OBJECTIVE if objective is None else objective
    try:
        target_brand, target_objective = validate_user_request(
            brand=brand,
            objective=resolved_objective,
        )
        validate_request_relevance(
            brand=target_brand,
            objective=target_objective,
        )
    except ValueError as exc:
        raise PipelineError(f"Input validation failed: {exc}") from exc

    target_output_dir = output_dir or config.OUTPUT_DIR

    try:
        config.validate_config()
    except ValueError as exc:
        raise PipelineError(f"Configuration error: {exc}") from exc

    target_output_dir.mkdir(parents=True, exist_ok=True)
    guard = ResourceGuard()
    guard_token = set_active_guard(guard)

    try:
        # Stage 1: Planner Agent
        print(f"\n[1/4] Running Planner Agent for '{target_brand}'...")
        try:
            guard.check_pipeline_timeout()
            content_plan = create_content_plan(
                brand=target_brand,
                objective=target_objective,
            )
            plan_path = target_output_dir / "01_content_plan.md"
            plan_path.write_text(format_content_plan_markdown(content_plan), encoding="utf-8")
        except (ResourceLimitError, LLMClientError, ValueError, Exception) as exc:
            raise PipelineError(f"Stage 1 (Planner Agent) failed: {exc}") from exc

        # Stage 2: Researcher Agent
        print(f"[2/4] Running Researcher Agent for '{target_brand}'...")
        try:
            guard.check_pipeline_timeout()
            research_brief = conduct_research(
                brand=target_brand,
                content_plan=content_plan,
                output_path=target_output_dir / "02_research_brief.md",
            )
        except (ResourceLimitError, LLMClientError, ValueError, Exception) as exc:
            raise PipelineError(f"Stage 2 (Researcher Agent) failed: {exc}") from exc

        # Stage 3: Writer Agent
        print(f"[3/4] Running Writer Agent for '{target_brand}'...")
        try:
            guard.check_pipeline_timeout()
            deliverables = write_content_deliverables(
                brand=target_brand,
                content_plan=content_plan,
                research_brief=research_brief,
                output_dir=target_output_dir,
            )
        except (ResourceLimitError, LLMClientError, ValueError, Exception) as exc:
            raise PipelineError(f"Stage 3 (Writer Agent) failed: {exc}") from exc

        # Stage 4: Reviewer Agent
        print(f"[4/4] Running Reviewer Agent for '{target_brand}'...")
        try:
            guard.check_pipeline_timeout()
            review_report = review_content(
                content_plan=content_plan,
                research_brief=research_brief,
                blog_draft=deliverables.blog_draft,
                social_posts=deliverables.social_posts,
                newsletter=deliverables.newsletter,
                output_path=target_output_dir / "06_review_report.md",
            )
        except (ResourceLimitError, LLMClientError, ValueError, Exception) as exc:
            raise PipelineError(f"Stage 4 (Reviewer Agent) failed: {exc}") from exc
    finally:
        reset_active_guard(guard_token)

    print("\nPipeline completed successfully!")
    print(f"Outputs saved to: {target_output_dir}")
    print(f"Tool call logs saved to: {config.TOOL_LOG_FILE}")

    return {
        "brand": target_brand,
        "content_plan": content_plan,
        "research_brief": research_brief,
        "deliverables": deliverables,
        "review_report": review_report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the 4-agent Multi-Step Content Agent pipeline."
    )
    parser.add_argument(
        "--brand",
        type=str,
        default=config.DEFAULT_BRAND,
        help=f"Target brand name (default: {config.DEFAULT_BRAND})",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default=DEFAULT_OBJECTIVE,
        help="Content objective for the campaign",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        run_pipeline(brand=args.brand, objective=args.objective)
        return 0
    except PipelineError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
