"""Configuration loader for the Multi-Step Content Agent."""

from pathlib import Path
import os
from dotenv import load_dotenv

# Base project directories
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "output"
TOOL_LOG_FILE = LOGS_DIR / "tool_calls.jsonl"

# Load environment variables from local .env file if present
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Model and brand defaults
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_BRAND: str = os.getenv("DEFAULT_BRAND", "Nike")

# Input validation limits
MAX_BRAND_LENGTH: int = int(os.getenv("MAX_BRAND_LENGTH", "100"))
MAX_OBJECTIVE_LENGTH: int = int(os.getenv("MAX_OBJECTIVE_LENGTH", "1000"))

# Resource, token, and execution limits
MAX_RESEARCH_SEARCHES: int = int(os.getenv("MAX_RESEARCH_SEARCHES", "6"))
MAX_FETCHED_PAGES: int = int(os.getenv("MAX_FETCHED_PAGES", "5"))
MAX_RESEARCH_CONTENT_CHARS: int = int(os.getenv("MAX_RESEARCH_CONTENT_CHARS", "20000"))
MAX_LLM_INPUT_TOKENS: int = int(os.getenv("MAX_LLM_INPUT_TOKENS", "30000"))
MAX_LLM_OUTPUT_TOKENS: int = int(os.getenv("MAX_LLM_OUTPUT_TOKENS", "4096"))
API_TIMEOUT_MS: int = int(os.getenv("API_TIMEOUT_MS", "30000"))
SEARCH_TIMEOUT_SECONDS: int = int(os.getenv("SEARCH_TIMEOUT_SECONDS", "15"))
MAX_PIPELINE_TIMEOUT_SECONDS: float = float(os.getenv("MAX_PIPELINE_TIMEOUT_SECONDS", "180"))
MAX_REPEATED_TOOL_CALLS: int = int(os.getenv("MAX_REPEATED_TOOL_CALLS", "2"))
MAX_ESTIMATED_COST_USD: float = float(os.getenv("MAX_ESTIMATED_COST_USD", "0.50"))

# API keys (loaded from environment; never hardcoded)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()

_PLACEHOLDER_PREFIXES = ("your_", "replace_", "example_")


def _is_missing_or_placeholder(value: str) -> bool:
    """Return True if an API key is empty or still set to a placeholder."""
    if not value:
        return True
    lowered = value.lower()
    return any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def get_missing_api_keys() -> list[str]:
    """Return the names of any required API keys that are missing or placeholders."""
    missing: list[str] = []
    if _is_missing_or_placeholder(GEMINI_API_KEY):
        missing.append("GEMINI_API_KEY")
    if _is_missing_or_placeholder(TAVILY_API_KEY):
        missing.append("TAVILY_API_KEY")
    return missing


def validate_config() -> None:
    """Ensure required directories exist and required API keys are configured."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    missing = get_missing_api_keys()
    if missing:
        keys_str = ", ".join(missing)
        raise ValueError(
            f"Missing required API key(s): {keys_str}. "
            "Please copy .env.example to .env and add your keys."
        )


def get_config_status() -> dict[str, str]:
    """Return a safe summary of configuration status without exposing secrets."""
    return {
        "GEMINI_API_KEY": "missing" if _is_missing_or_placeholder(GEMINI_API_KEY) else "configured",
        "TAVILY_API_KEY": "missing" if _is_missing_or_placeholder(TAVILY_API_KEY) else "configured",
        "GEMINI_MODEL": GEMINI_MODEL,
        "DEFAULT_BRAND": DEFAULT_BRAND,
    }
