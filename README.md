# Advanced Multi-Step Content Agent

A modular, beginner-friendly Python multi-agent system built with the **Google Gemini API** (`google-genai`) and **Tavily Search** (`tavily-python`) that plans, researches, writes, and fact-checks multi-format brand content (default brand: **Nike**).

---

## Architecture & Four-Agent Workflow

`main.py` orchestrates four specialized agents sequentially:

1. **Planner Agent (`agents/planner.py`)**
   - Takes the target brand and content objective.
   - Defines target audience, goals, key topics, tone, and verifiable research questions, plus outlines for **1 blog post**, **3 social media posts**, and **1 newsletter**.
   - Saves `output/01_content_plan.md`.
2. **Researcher Agent (`agents/researcher.py`)**
   - Executes `web_search()` and `fetch_page()` (from `tools/research_tools.py`) for the Planner's research questions.
   - Prioritizes official brand domains, filings, and reputable publications, and separates full-page verified evidence from snippet-only or inaccessible sources.
   - Saves `output/02_research_brief.md`.
3. **Writer Agent (`agents/writer.py`)**
   - Drafts **1 blog article**, **3 distinct social media posts** (e.g., LinkedIn, X, Instagram), and **1 newsletter** grounded only in the Research Brief.
   - Saves `output/03_blog_draft.md`, `output/04_social_posts.md`, and `output/05_newsletter.md`.
4. **Reviewer Agent (`agents/reviewer.py`)**
   - Audits every factual claim across all deliverables against the Research Brief.
   - Classifies each claim as `supported`, `unsupported`, `contradicted`, or `needs verification` (with a deterministic source-URL guardrail).
   - Evaluates plan alignment, clarity, tone, and improvement suggestions.
   - Saves `output/06_review_report.md`.

Every LLM and research tool call is routed through `tools/tool_logger.py` and recorded in `logs/tool_calls.jsonl` with API keys and secrets automatically redacted.

---

## Project Folder Structure

```text
Advanced-Multi-Step-Content-Agent/
├── .env.example              # Template for API keys (copy to .env)
├── .gitignore                # Excludes .env, .venv/, __pycache__/, logs/, output/
├── requirements.txt          # Python dependencies
├── config.py                 # Loads .env and validates configuration safely
├── main.py                   # CLI orchestrator (Planner -> Researcher -> Writer -> Reviewer)
├── agents/
│   ├── __init__.py
│   ├── llm_client.py         # Reusable Google Gemini client (google-genai)
│   ├── planner.py            # Planner Agent
│   ├── researcher.py         # Researcher Agent
│   ├── writer.py             # Writer Agent
│   └── reviewer.py           # Reviewer Agent
├── tools/
│   ├── __init__.py
│   ├── tool_logger.py        # Structured JSONL tool-call logger + secret redaction
│   └── research_tools.py     # web_search() and fetch_page()
├── tests/
│   ├── test_tools.py
│   ├── test_planner.py
│   ├── test_researcher.py
│   ├── test_writer.py
│   ├── test_reviewer.py
│   └── test_e2e.py
├── logs/
│   └── tool_calls.jsonl      # Generated tool execution log
└── output/                   # Generated Markdown deliverables and review report
```

---

## Setup & Installation

### 1. Create and Activate Virtual Environment (Python 3.12)

On Windows PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure Gemini & Tavily API Keys

Copy `.env.example` to `.env` and add your real keys:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_real_gemini_api_key
TAVILY_API_KEY=your_real_tavily_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
DEFAULT_BRAND=Nike
```

Never commit `.env` or hardcode API keys in source files.

---

## How to Run

Run with the default brand (**Nike**):

```powershell
.\.venv\Scripts\python.exe main.py
```

Or specify a custom brand and objective:

```powershell
.\.venv\Scripts\python.exe main.py --brand Nike --objective "Highlight 2026 running innovation and sustainability milestones"
```

---

## Expected Output Files

After a successful run, the following files are generated in `output/`:

- `output/01_content_plan.md` — Structured content plan & research questions
- `output/02_research_brief.md` — Verified claims, source URLs, and limitations
- `output/03_blog_draft.md` — Complete blog article draft
- `output/04_social_posts.md` — Three distinct social media posts
- `output/05_newsletter.md` — Email newsletter draft
- `output/06_review_report.md` — Claim-by-claim fact-check & quality audit

Tool call audit logs are written to `logs/tool_calls.jsonl`.

---

## Running Tests

Run the full automated test suite (uses mocked external APIs):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Limitations

- **API Keys Required for Live Runs:** Both `GEMINI_API_KEY` and `TAVILY_API_KEY` must be configured in `.env` to run live end-to-end generation.
- **Web Page Access:** Some external websites block automated HTTP requests (e.g., `403 Forbidden`); when that happens, the Researcher Agent records the limitation and falls back to search snippets marked `snippet_only`.
- **Single-Pass Review:** The Reviewer flags unsupported or contradicted claims in `06_review_report.md` for human or follow-up correction rather than automatically rewriting drafts in a loop.
