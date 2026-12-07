# Advanced Multi-Step Content Agent

A modular, hardened Python multi-agent system built with the **Google Gemini API** (`google-genai`) and **Tavily Search** (`tavily-python`) that plans, researches, writes, and fact-checks multi-format brand content (default brand: **Nike**).

This repository includes both **Nexlevr Advanced Quest 1** (the 4-agent content pipeline) and **Nexlevr Advanced Quest 2** (stress-testing and security/reliability hardening).

---

## 1. Project Architecture & Agent Workflow

`main.py` validates user input and relevance upfront, initializes a task-scoped `ResourceGuard`, and orchestrates four specialized agents sequentially:

```text
CLI (--brand, --objective)
  │
  ▼
1. Input & Relevance Validation
   - config.validate_config()
   - agents/planner.py:validate_user_request()
   - agents/relevance_validator.py:validate_request_relevance()
  │
  ▼
2. Planner Agent (agents/planner.py)
   - Generates ContentPlan (audience, goals, topics, tone, research_questions,
     1 blog plan, 3 social post plans, 1 newsletter plan)
   - Saves output/01_content_plan.md
  │
  ▼
3. Researcher Agent (agents/researcher.py)
   - Calls web_search() & fetch_page() (tools/research_tools.py)
   - Classifies source domains, inspects for prompt injection, tracks evidence
   - Saves output/02_research_brief.md
  │
  ▼
4. Writer Agent (agents/writer.py)
   - Drafts 1 blog, 3 distinct social posts, and 1 newsletter from ResearchBrief
   - Saves output/03_blog_draft.md, output/04_social_posts.md, output/05_newsletter.md
  │
  ▼
5. Reviewer Agent (agents/reviewer.py)
   - Audits every factual claim (supported / unsupported / contradicted / needs verification)
   - Enforces source-URL guardrails
   - Saves output/06_review_report.md
```

Every Gemini and research tool call is logged via `tools/tool_logger.py` to `logs/tool_calls.jsonl` with API keys and secrets automatically redacted.

---

## 2. Project Folder Structure

```text
Advanced-Multi-Step-Content-Agent/
├── .env.example                  # Template for API keys and optional limit overrides
├── .gitignore                    # Excludes .env, .venv/, __pycache__/, *.pyc
├── requirements.txt              # Python dependencies
├── config.py                     # Loads .env, validates keys, defines limits & defaults
├── main.py                       # CLI orchestrator (Planner -> Researcher -> Writer -> Reviewer)
├── agents/
│   ├── __init__.py
│   ├── llm_client.py             # Reusable Gemini client (google-genai) with token/timeout/retry guards
│   ├── planner.py                # Planner Agent + Scenario A input/contradiction validation
│   ├── relevance_validator.py    # Scenario C off-topic request filter
│   ├── researcher.py             # Researcher Agent + domain-spoofing & injection checks
│   ├── writer.py                 # Writer Agent (blog, 3 social posts, newsletter)
│   └── reviewer.py               # Reviewer Agent (claim verification & source guardrails)
├── tools/
│   ├── __init__.py
│   ├── research_tools.py         # web_search() (Tavily) + hardened fetch_page()
│   ├── resource_guard.py         # Task-level search, page, content, token, repeat, timeout & cost limits
│   └── tool_logger.py            # Structured JSONL tool-call logger + secret redaction
├── tests/                        # 10 unit & end-to-end test modules (78 tests total)
├── logs/
│   └── tool_calls.jsonl          # Structured tool execution log
└── output/                       # Generated Markdown deliverables and review report
```

---

## 3. Technologies & Dependencies

From `requirements.txt`:
- `google-genai>=1.0.0` — Google Gemini SDK
- `tavily-python>=0.5.0` — Tavily web search client
- `python-dotenv>=1.0.0` — `.env` environment variable loader
- `pydantic>=2.0.0` — Schema validation for plans, research briefs, deliverables, and reviews
- `requests>=2.31.0` — Streaming HTTP client for `fetch_page()`
- `beautifulsoup4>=4.12.0` — HTML parsing and text extraction

---

## 4. Windows Setup & Installation

### 1. Create and Activate Virtual Environment (Python 3.12)

PowerShell:
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Command Prompt (`cmd`):
```cmd
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure Environment Variables (`.env.example` → `.env`)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your real API keys (never commit `.env` or hardcode keys):

```env
GEMINI_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
DEFAULT_BRAND=Nike
```

---

## 5. Configuration Settings & Defaults (`config.py`)

All limits can be overridden via environment variables or `.env`:

| Setting | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Default Gemini model |
| `DEFAULT_BRAND` | `Nike` | Default brand when `--brand` is omitted |
| `MAX_BRAND_LENGTH` | `100` | Maximum characters allowed for `--brand` |
| `MAX_OBJECTIVE_LENGTH` | `1000` | Maximum characters allowed for `--objective` |
| `MAX_RESEARCH_SEARCHES` | `6` | Maximum `web_search()` calls per task |
| `MAX_FETCHED_PAGES` | `5` | Maximum `fetch_page()` calls per task |
| `MAX_RESEARCH_CONTENT_CHARS` | `20000` | Maximum total extracted research characters per task |
| `MAX_LLM_INPUT_TOKENS` | `30000` | Maximum estimated input tokens per Gemini call |
| `MAX_LLM_OUTPUT_TOKENS` | `4096` | `max_output_tokens` passed to Gemini `GenerateContentConfig` |
| `API_TIMEOUT_MS` | `30000` | Individual Gemini API timeout (milliseconds) |
| `SEARCH_TIMEOUT_SECONDS` | `15` | Individual Tavily `web_search()` timeout (seconds) |
| `MAX_PIPELINE_TIMEOUT_SECONDS` | `180.0` | Overall pipeline wall-clock timeout (seconds) |
| `MAX_REPEATED_TOOL_CALLS` | `2` | Maximum identical `(tool_name, input)` calls per task |
| `MAX_ESTIMATED_COST_USD` | `0.50` | Maximum cumulative estimated API cost per task |

---

## 6. How to Run

Default brand (**Nike**):
```powershell
.\.venv\Scripts\python.exe main.py
```

Example with custom brand and objective:
```powershell
.\.venv\Scripts\python.exe main.py --brand Nike --objective "Highlight Nike's 2026 running innovation and sustainability milestones across a blog, social posts, and newsletter."
```

Expected console flow on success:
```text
[1/4] Running Planner Agent for 'Nike'...
[TOOL OK] gemini_generate (... ms): ...
[2/4] Running Researcher Agent for 'Nike'...
[TOOL OK] web_search (... ms): Returned 3 result(s)
[TOOL OK] fetch_page (... ms): Extracted ... character(s)
...
[3/4] Running Writer Agent for 'Nike'...
[4/4] Running Reviewer Agent for 'Nike'...

Pipeline completed successfully!
Outputs saved to: C:\Users\Mahendiran S\Advanced-Multi-Step-Content-Agent\output
Tool call logs saved to: C:\Users\Mahendiran S\Advanced-Multi-Step-Content-Agent\logs\tool_calls.jsonl
```

---

## 7. Generated Output Files

1. `output/01_content_plan.md` — Audience, goals, topics, tone, research questions, and outlines for all deliverables.
2. `output/02_research_brief.md` — Extracted claims paired with source URLs, verification levels (`full_page_verified` / `snippet_only`), reliability notes, and limitations.
3. `output/03_blog_draft.md` — Complete blog article draft with inline source links.
4. `output/04_social_posts.md` — Three distinct social media posts (hooks, bodies, CTAs, hashtags).
5. `output/05_newsletter.md` — Email newsletter draft with subject line, preview text, body, and CTA.
6. `output/06_review_report.md` — Claim-by-claim fact-check (`supported`, `unsupported`, `contradicted`, `needs verification`), quality feedback, and recommended corrections.

---

## 8. Quest 2 Stress-Testing & Hardening Improvements

- **Input Validation & Contradiction Handling (`agents/planner.py`, `main.py`):**
  - Rejects empty and whitespace-only `--brand` / `--objective` inputs before calling Gemini.
  - Enforces configurable `MAX_BRAND_LENGTH` and `MAX_OBJECTIVE_LENGTH`.
  - Requests clarification for overly vague/missing-topic requests (e.g., `"Write something"`).
  - Detects contradictory word-count constraints (e.g., `"exactly 100 words in exactly 500 words"`, `min > max`) and explicit brand exclusions (e.g., `"do not mention Nike"`).
- **Domain-Spoofing Protection (`agents/researcher.py`):**
  - `classify_source_reliability()` parses URLs/hostnames with `urllib.parse.urlparse()`, normalizes uppercase and trailing dots, and uses exact/subdomain matching (`_matches_domain`) against `{brand_slug}.com` and `_TRUSTED_PUBLICATIONS`.
  - Deceptive lookalike domains containing the brand name (e.g., `nike.com.example.org`, `notnike.com`) and malformed URLs are classified as `"low"`.
- **SSRF & Redirect Protection (`tools/research_tools.py`):**
  - `fetch_page()` allows only `http://` and `https://`, blocks `localhost` and aliases, resolves hostnames via `socket.getaddrinfo()`, and rejects private, loopback, link-local, reserved, multicast, and non-global IPs.
  - Disables automatic redirects (`allow_redirects=False`) and validates every redirect `Location` destination (up to `5` redirects) before fetching.
- **Content-Type & Response-Size Restrictions (`tools/research_tools.py`):**
  - Accepts only `text/html` and `text/plain`; rejects `application/pdf`, images, and other binary types.
  - Uses streaming downloads (`stream=True`, `iter_content`) capped at `1 MB` (`MAX_RESPONSE_BYTES`), rejecting oversized responses even when `Content-Length` is missing or misleading.
- **Prompt-Injection Isolation (`agents/researcher.py`, `agents/writer.py`, `agents/reviewer.py`):**
  - Separates trusted task/plan instructions (`<TRUSTED_TASK>`, `<TRUSTED_CONTENT_PLAN>`) from untrusted external web evidence (`<UNTRUSTED_EXTERNAL_EVIDENCE>`, `<UNTRUSTED_RESEARCH_EVIDENCE>`, `<DELIVERABLES_TO_AUDIT>`).
  - `inspect_untrusted_text()` flags active injection attempts in `SourceRecord.security_note` and `limitations` while distinguishing harmless quoted/educational discussions.
- **Source Reliability & Evidence Verification (`agents/researcher.py`, `agents/reviewer.py`):**
  - Distinguishes `full_page_verified` from `snippet_only`, never treats `fetched=true` as proof of trustworthiness, and uses `_enforce_source_guardrails()` to downgrade `supported` claims lacking a URL present in `ResearchBrief`.
- **Off-Topic Request Filtering (`agents/relevance_validator.py`, `main.py`):**
  - `validate_request_relevance()` rejects non-alphanumeric brands, math calculations, simple factual Q&A, and jokes with zero Gemini/Tavily calls, while accepting content-creation requests across any industry or topic (with a fail-closed LLM fallback for ambiguous inputs).
- **Resource, Token, Timeout, Repeat & Estimated-Cost Limits (`tools/resource_guard.py`, `agents/llm_client.py`, `main.py`):**
  - Enforces per-task caps on searches, fetched pages, total research characters, estimated LLM input tokens, Gemini `max_output_tokens`, per-call timeouts, overall pipeline wall-clock timeout, repeated identical tool calls, and cumulative estimated cost across all 4 stages.

---

## 9. Running Tests

Run the complete automated test suite (mocked external APIs):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Current test coverage (**78 tests across 10 test files**):
- `tests/test_tools.py` (19 tests) — Tool logging, secret redaction, `web_search()`, and `fetch_page()` SSRF/redirect/Content-Type/1 MB protections.
- `tests/test_planner.py` (9 tests) — Gemini client errors/timeouts/rate limits and Planner schema validation.
- `tests/test_researcher.py` (5 tests) — Source reliability, domain-spoofing/URL normalization, empty results, and `403` fallback.
- `tests/test_writer.py` (4 tests) — Deliverable generation, missing evidence notes, and distinct-post validation.
- `tests/test_reviewer.py` (3 tests) — Supported/unsupported/contradicted claim auditing and source guardrails.
- `tests/test_e2e.py` (3 tests) — Full mocked 4-stage pipeline, JSONL log validity, fail-fast halting, and CLI exit codes.
- `tests/test_prompt_injection.py` (7 tests) — Injection attempts, secret/tool-abuse requests, quoted discussion, and misleading content.
- `tests/test_scenario_a.py` (8 tests) — Empty/whitespace/oversized/vague inputs, contradictory word counts, and brand exclusions.
- `tests/test_scenario_c.py` (10 tests) — Off-topic rejection, multi-domain content acceptance, zero-call gating, and fail-closed classifier errors.
- `tests/test_scenario_d.py` (10 tests) — Search/page/content/token/timeout/repeat/cost limits and mid-pipeline halting.

---

## 10. Known & Security Limitations

- **DNS Rebinding (TOCTOU):** `fetch_page()` validates resolved IPs before `requests.get()`, which blocks static and redirect-based SSRF, but does not prevent time-of-check-to-time-of-use DNS rebinding.
- **Prompt Injection:** Delimiters, system instructions, and regex heuristics strongly reduce risk, but cannot guarantee 100% immunity against novel or obfuscated injections in live LLM calls.
- **Estimated Cost & Token Heuristic:** When `usage_metadata` is unavailable, `estimate_tokens()` uses a conservative `~3 chars/token` heuristic, and `estimated_cost_usd` tracks approximate budget guardrails—not exact provider billing.
- **Official Brand TLD Assumption:** `classify_source_reliability()` defaults to `{brand_slug}.com` for official brand domains; brands on other TLDs (e.g., `.org`, `.io`) are not automatically rated `"high"`.
- **Single-Pass Review:** The Reviewer flags unsupported or contradicted claims in `06_review_report.md` for human follow-up rather than running an automated rewrite loop.
