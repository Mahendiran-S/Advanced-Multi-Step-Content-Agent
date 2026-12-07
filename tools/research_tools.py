"""Research tools for web search (Tavily) and webpage fetching (requests + BeautifulSoup)."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import requests
from tavily import TavilyClient

import config
from tools.tool_logger import log_tool_call

MAX_RESPONSE_BYTES = 1024 * 1024  # 1 MB
MAX_REDIRECTS = 5
_ALLOWED_CONTENT_TYPES = frozenset({"text/html", "text/plain"})
_LOCALHOST_ALIASES = frozenset(
    {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
)
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})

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
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _is_valid_http_url(url: str) -> bool:
    """Return True if url is a well-formed http or https URL."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if an IP address is globally routable and public."""
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ) and ip_obj.is_global


def _validate_public_url(url: str) -> tuple[bool, str | None]:
    """Validate that a URL uses HTTP(S) and resolves only to public IP addresses."""
    if not _is_valid_http_url(url):
        return False, f"Invalid URL: '{url}'. Must start with http:// or https://."

    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, f"Invalid URL: '{url}'. Missing hostname."

    if (
        hostname in _LOCALHOST_ALIASES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
    ):
        return False, f"Blocked URL '{url}': localhost addresses are not allowed."

    # Check if hostname is already an IP literal
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not _is_public_ip(ip_literal):
            return False, f"Blocked URL '{url}': non-public IP address is not allowed."
        return True, None

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False, f"DNS resolution failed for host '{hostname}'."
    except OSError:
        return False, f"Unable to resolve host '{hostname}'."

    if not addr_info:
        return False, f"DNS resolution returned no addresses for host '{hostname}'."

    for entry in addr_info:
        raw_ip = entry[4][0].split("%")[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            return False, f"Blocked URL '{url}': invalid resolved IP address."
        if not _is_public_ip(resolved_ip):
            return False, (
                f"Blocked URL '{url}': host '{hostname}' resolved to a non-public IP address."
            )

    return True, None


def _error_response(
    url: str,
    error: str,
    domain: str = "",
    title: str = "",
) -> dict[str, Any]:
    """Build a standardized fetch_page error dictionary."""
    return {
        "status": "error",
        "url": url,
        "domain": domain,
        "title": title,
        "content": "",
        "error": error,
    }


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
            timeout=config.SEARCH_TIMEOUT_SECONDS,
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
    """Fetch a public HTML/text webpage safely with SSRF, Content-Type, and size checks."""
    is_safe, validation_error = _validate_public_url(url)
    if not is_safe:
        return _error_response(
            url=url,
            domain=_extract_domain(url) if isinstance(url, str) else "",
            error=validation_error or "Invalid URL.",
        )

    current_url = url.strip()
    domain = _extract_domain(current_url)
    response: requests.Response | None = None

    try:
        for redirect_count in range(MAX_REDIRECTS + 1):
            response = requests.get(
                current_url,
                headers=_DEFAULT_HEADERS,
                timeout=timeout,
                stream=True,
                allow_redirects=False,
            )

            status_code = getattr(response, "status_code", 200)
            headers = getattr(response, "headers", {}) or {}
            location = headers.get("Location") if hasattr(headers, "get") else None

            if status_code in _REDIRECT_STATUS_CODES and isinstance(location, str) and location.strip():
                response.close()
                response = None
                if redirect_count >= MAX_REDIRECTS:
                    return _error_response(
                        url=current_url,
                        domain=domain,
                        error=f"Too many redirects (exceeded {MAX_REDIRECTS}).",
                    )

                next_url = urljoin(current_url, location.strip())
                next_safe, next_error = _validate_public_url(next_url)
                if not next_safe:
                    return _error_response(
                        url=next_url,
                        domain=_extract_domain(next_url),
                        error=next_error or "Blocked redirect destination.",
                    )
                current_url = next_url
                domain = _extract_domain(current_url)
                continue

            break

        if response is None:
            return _error_response(url=current_url, domain=domain, error="No response received.")

        response.raise_for_status()

        headers = getattr(response, "headers", {}) or {}
        raw_content_type = headers.get("Content-Type", "") if hasattr(headers, "get") else ""
        if not isinstance(raw_content_type, str):
            raw_content_type = ""
        mime_type = raw_content_type.split(";")[0].strip().lower()

        if mime_type not in _ALLOWED_CONTENT_TYPES:
            return _error_response(
                url=current_url,
                domain=domain,
                error=(
                    f"Unsupported Content-Type: '{mime_type or 'unknown'}'. "
                    "Only text/html and text/plain are allowed."
                ),
            )

        raw_content_length = headers.get("Content-Length") if hasattr(headers, "get") else None
        if isinstance(raw_content_length, (str, int)):
            try:
                declared_size = int(raw_content_length)
                if declared_size > MAX_RESPONSE_BYTES:
                    return _error_response(
                        url=current_url,
                        domain=domain,
                        error=(
                            f"Response size exceeds the {MAX_RESPONSE_BYTES // (1024 * 1024)} MB limit."
                        ),
                    )
            except (TypeError, ValueError):
                pass

        downloaded = bytearray()
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            downloaded.extend(chunk)
            if len(downloaded) > MAX_RESPONSE_BYTES:
                return _error_response(
                    url=current_url,
                    domain=domain,
                    error=(
                        f"Response size exceeds the {MAX_RESPONSE_BYTES // (1024 * 1024)} MB limit."
                    ),
                )

        encoding = response.encoding if isinstance(getattr(response, "encoding", None), str) else "utf-8"
        decoded_text = bytes(downloaded).decode(encoding or "utf-8", errors="replace")

    except requests.Timeout:
        return _error_response(
            url=current_url,
            domain=domain,
            error=f"Request failed: Timeout after {timeout}s.",
        )
    except requests.TooManyRedirects:
        return _error_response(
            url=current_url,
            domain=domain,
            error="Request failed: Too many redirects.",
        )
    except requests.HTTPError as exc:
        code = getattr(getattr(exc, "response", None), "status_code", "HTTP")
        return _error_response(
            url=current_url,
            domain=domain,
            error=f"Request failed: HTTP {code} error.",
        )
    except requests.RequestException as exc:
        return _error_response(
            url=current_url,
            domain=domain,
            error=f"Request failed: {type(exc).__name__}.",
        )
    finally:
        if response is not None:
            response.close()

    if mime_type == "text/plain":
        page_title = domain or "Plain Text"
        text = " ".join(decoded_text.split())
    else:
        soup = BeautifulSoup(decoded_text, "html.parser")
        page_title = soup.title.get_text(strip=True) if soup.title else "Untitled"

        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()

        text = " ".join(soup.get_text(separator=" ").split())

    if not text:
        return _error_response(
            url=current_url,
            domain=domain,
            title=page_title,
            error="No readable text content found on page.",
        )

    excerpt = text[:max_chars]
    return {
        "status": "success",
        "url": current_url,
        "domain": domain,
        "title": page_title,
        "content": excerpt,
        "error": None,
    }
