"""Task-scoped resource, token, timeout, and estimated cost guardrails."""

from __future__ import annotations

from contextvars import ContextVar
import math
import time

import config

# Conservative per-unit cost estimates (USD) for budget guarding only (not exact billing)
_ESTIMATED_INPUT_USD_PER_1K_TOKENS = 0.0005
_ESTIMATED_OUTPUT_USD_PER_1K_TOKENS = 0.0015
_ESTIMATED_SEARCH_USD_PER_CALL = 0.002


class ResourceLimitError(RuntimeError):
    """Raised when a hard execution, token, tool-call, or cost limit is reached."""


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count (~3 characters per token) when exact count is unavailable."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3))


class ResourceGuard:
    """Tracks cumulative usage across all stages of a single pipeline run."""

    def __init__(
        self,
        max_research_searches: int | None = None,
        max_fetched_pages: int | None = None,
        max_research_content_chars: int | None = None,
        max_llm_input_tokens: int | None = None,
        max_llm_output_tokens: int | None = None,
        max_pipeline_timeout_seconds: float | None = None,
        max_repeated_tool_calls: int | None = None,
        max_estimated_cost_usd: float | None = None,
    ) -> None:
        self.max_research_searches = (
            config.MAX_RESEARCH_SEARCHES if max_research_searches is None else max_research_searches
        )
        self.max_fetched_pages = (
            config.MAX_FETCHED_PAGES if max_fetched_pages is None else max_fetched_pages
        )
        self.max_research_content_chars = (
            config.MAX_RESEARCH_CONTENT_CHARS
            if max_research_content_chars is None
            else max_research_content_chars
        )
        self.max_llm_input_tokens = (
            config.MAX_LLM_INPUT_TOKENS if max_llm_input_tokens is None else max_llm_input_tokens
        )
        self.max_llm_output_tokens = (
            config.MAX_LLM_OUTPUT_TOKENS if max_llm_output_tokens is None else max_llm_output_tokens
        )
        self.max_pipeline_timeout_seconds = (
            config.MAX_PIPELINE_TIMEOUT_SECONDS
            if max_pipeline_timeout_seconds is None
            else max_pipeline_timeout_seconds
        )
        self.max_repeated_tool_calls = (
            config.MAX_REPEATED_TOOL_CALLS
            if max_repeated_tool_calls is None
            else max_repeated_tool_calls
        )
        self.max_estimated_cost_usd = (
            config.MAX_ESTIMATED_COST_USD
            if max_estimated_cost_usd is None
            else max_estimated_cost_usd
        )

        self.start_time = time.monotonic()
        self.search_calls = 0
        self.fetch_calls = 0
        self.research_content_chars = 0
        self.estimated_input_tokens = 0
        self.estimated_output_tokens = 0
        self.estimated_cost_usd = 0.0
        self._tool_call_counts: dict[tuple[str, str], int] = {}

    def check_pipeline_timeout(self) -> None:
        """Raise ResourceLimitError if total pipeline elapsed time exceeds the configured limit."""
        elapsed = time.monotonic() - self.start_time
        if elapsed > self.max_pipeline_timeout_seconds:
            raise ResourceLimitError(
                f"Overall pipeline timeout exceeded ({elapsed:.2f}s > {self.max_pipeline_timeout_seconds:.2f}s)."
            )

    def check_cost_limit(self) -> None:
        """Raise ResourceLimitError if cumulative estimated cost exceeds the configured budget."""
        if self.estimated_cost_usd > self.max_estimated_cost_usd:
            raise ResourceLimitError(
                f"Estimated API cost limit exceeded (${self.estimated_cost_usd:.4f} > ${self.max_estimated_cost_usd:.4f})."
            )

    def record_tool_call(self, tool_name: str, key: str) -> None:
        """Enforce repeated tool-call limit for identical (tool_name, key) invocations."""
        self.check_pipeline_timeout()
        normalized = (tool_name, key.strip().lower())
        count = self._tool_call_counts.get(normalized, 0) + 1
        self._tool_call_counts[normalized] = count
        if count > self.max_repeated_tool_calls:
            raise ResourceLimitError(
                f"Repeated tool-call limit exceeded for '{tool_name}' "
                f"({count} > {self.max_repeated_tool_calls} identical calls)."
            )

    def record_search_call(self, query: str) -> None:
        """Check and record a web_search call against search, repeat, and cost limits."""
        self.record_tool_call("web_search", query)
        self.search_calls += 1
        if self.search_calls > self.max_research_searches:
            raise ResourceLimitError(
                f"Research search limit exceeded ({self.search_calls} > {self.max_research_searches})."
            )
        self.estimated_cost_usd += _ESTIMATED_SEARCH_USD_PER_CALL
        self.check_cost_limit()

    def record_fetch_call(self, url: str) -> None:
        """Check and record a fetch_page call against page and repeat limits."""
        self.record_tool_call("fetch_page", url)
        self.fetch_calls += 1
        if self.fetch_calls > self.max_fetched_pages:
            raise ResourceLimitError(
                f"Fetched page limit exceeded ({self.fetch_calls} > {self.max_fetched_pages})."
            )

    def record_research_content(self, char_count: int) -> None:
        """Check and accumulate total collected research content length."""
        if char_count <= 0:
            return
        self.research_content_chars += char_count
        if self.research_content_chars > self.max_research_content_chars:
            raise ResourceLimitError(
                f"Total research content limit exceeded "
                f"({self.research_content_chars} > {self.max_research_content_chars} chars)."
            )

    def check_llm_input(self, input_tokens: int) -> None:
        """Verify input token limit and projected cost before making a Gemini API call."""
        self.check_pipeline_timeout()
        self.check_cost_limit()
        if input_tokens > self.max_llm_input_tokens:
            raise ResourceLimitError(
                f"LLM input token limit exceeded (~{input_tokens} > {self.max_llm_input_tokens} estimated tokens)."
            )
        projected_cost = self.estimated_cost_usd + (
            (input_tokens / 1000.0) * _ESTIMATED_INPUT_USD_PER_1K_TOKENS
        )
        if projected_cost > self.max_estimated_cost_usd:
            raise ResourceLimitError(
                f"Estimated API cost limit would be exceeded "
                f"(${projected_cost:.4f} > ${self.max_estimated_cost_usd:.4f})."
            )

    def record_llm_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Accumulate estimated/reported LLM token usage and cost across stages."""
        self.estimated_input_tokens += input_tokens
        self.estimated_output_tokens += output_tokens
        self.estimated_cost_usd += (
            (input_tokens / 1000.0) * _ESTIMATED_INPUT_USD_PER_1K_TOKENS
            + (output_tokens / 1000.0) * _ESTIMATED_OUTPUT_USD_PER_1K_TOKENS
        )
        self.check_cost_limit()


_ACTIVE_GUARD: ContextVar[ResourceGuard | None] = ContextVar("active_resource_guard", default=None)


def get_active_guard() -> ResourceGuard | None:
    """Return the active task-level ResourceGuard, if one is running."""
    return _ACTIVE_GUARD.get()


def set_active_guard(guard: ResourceGuard | None):
    """Set the active task-level ResourceGuard and return the reset token."""
    return _ACTIVE_GUARD.set(guard)


def reset_active_guard(token) -> None:
    """Restore the previous active ResourceGuard."""
    _ACTIVE_GUARD.reset(token)
