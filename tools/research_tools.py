"""Research tools for web search (Tavily) and webpage fetching (requests + BeautifulSoup)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import requests
from tavily import TavilyClient

import config
from tools.tool_logger import log_tool_call

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
}


def _extract_domain(url: str) -> str:
    """Return the normalized hostname for a URL."""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _is_valid_http_url(url: str) -> bool:
    """Return True if url is a well-formed http or https URL."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


@log_tool_call("web_search")
def web_search(
    query: str,
    max_results: int = 5,
    agent_name: str = "researcher",
) -> dict[str, Any]:
    """Search the web using Tavily and return structured results with source URLs."""
    clean_query = query.strip() if isinstance(query, str) else ""
    if not clean_query:
        return {
            "status": "error",
            "query": query,
            "results": [],
            "error": "Search query cannot be empty.",
        }

    api_key = config.TAVILY_API_KEY
    if not api_key or api_key.lower().startswith(("your_", "replace_", "example_")):
        return {
            "status": "error",
            "query": clean_query,
            "results": [],
            "error": "TAVILY_API_KEY is not configured in .env.",
        }

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=clean_query,
            max_results=max_results,
            search_depth="basic",
        )
    except Exception as exc:
        return {
            "status": "error",
            "query": clean_query,
            "results": [],
            "error": f"Tavily search failed: {type(exc).__name__}: {exc}",
        }

    raw_results = response.get("results", []) if isinstance(response, dict) else []
    structured_results: list[dict[str, Any]] = []
    for item in raw_results:
        url = str(item.get("url", "")).strip()
        structured_results.append(
            {
                "title": str(item.get("title", "")).strip() or "Untitled",
                "url": url,
                "domain": _extract_domain(url),
                "content": str(item.get("content", "")).strip(),
                "score": item.get("score"),
            }
        )

    if not structured_results:
        return {
            "status": "success",
            "query": clean_query,
            "results": [],
            "error": None,
        }

    return {
        "status": "success",
        "query": clean_query,
        "results": structured_results,
        "error": None,
    }


@log_tool_call("fetch_page")
def fetch_page(
    url: str,
    max_chars: int = 4000,
    timeout: int = 10,
    agent_name: str = "researcher",
) -> dict[str, Any]:
    """Fetch a public webpage and extract its title and clean text excerpt."""
    if not _is_valid_http_url(url):
        return {
            "status": "error",
            "url": url,
            "domain": "",
            "title": "",
            "content": "",
            "error": f"Invalid URL: '{url}'. Must start with http:// or https://.",
        }

    clean_url = url.strip()
    domain = _extract_domain(clean_url)

    try:
        response = requests.get(clean_url, headers=_DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        return {
            "status": "error",
            "url": clean_url,
            "domain": domain,
            "title": "",
            "content": "",
            "error": f"Request failed: {type(exc).__name__}: {exc}",
        }

    soup = BeautifulSoup(response.text, "html.parser")
    page_title = soup.title.get_text(strip=True) if soup.title else "Untitled"

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())
    if not text:
        return {
            "status": "error",
            "url": clean_url,
            "domain": domain,
            "title": page_title,
            "content": "",
            "error": "No readable text content found on page.",
        }

    excerpt = text[:max_chars]
    return {
        "status": "success",
        "url": clean_url,
        "domain": domain,
        "title": page_title,
        "content": excerpt,
        "error": None,
    }
