# Tool-Calling AI Agent

A modular, beginner-friendly Tool-Calling AI Agent built from scratch with **Python**, **Google Gemini API (`google-genai`)**, and **Streamlit**.

Gemini dynamically decides which tool to call, Python validates and executes the tool, and the result is returned to Gemini until a final answer is produced.

## Features & Tools

1. **Calculator (`calculator`)** — Safe AST-based math evaluator (no `eval()` or `exec()`) with expression length, exponent, and overflow limits.
2. **Web Search (`web_search`)** — Real-time web search using `ddgs` (DuckDuckGo), with duplicate-query blocking and a 2-search-per-request limit.
3. **Weather Lookup (`get_weather`)** — Live weather lookup using the Open-Meteo REST API with timeout and response validation.
4. **Notes / To-do Store (`notes_manager`)** — Persistent JSON-backed (`data/notes.json`) `add`, `list`, `complete`, and `delete` operations.
5. **File Reader (`file_reader`)** — Reads `.txt`, `.csv`, and `.pdf` files strictly from `data/permitted_files/` using `Path.resolve()` and `Path.relative_to()` sandboxing.

## Guardrails & Security

- **Gemini-Driven Selection:** No hardcoded keyword routing; Gemini selects tools via native function calling.
- **Tool-Call Limit:** Maximum **5** tool-call attempts per request (`MAX_TOOL_CALLS = 5`), with a tool-free finalization summary if reached.
- **Delete Confirmation:** Deleting a note requires explicit **Confirm Delete / Cancel** approval in the Streamlit UI.
- **Logging & Secret Redaction:** Every tool call (including errors, blocked calls, and cancellations) is logged to `logs/agent.log` with API keys and tokens redacted.

## Project Structure

```text
AI-tool-calling-agent/
├── app.py                  # Streamlit chat UI & confirmation flow
├── agent.py                # Gemini client, agent loop & finalization
├── logger.py               # Structured logging & secret sanitization
├── tools/
│   ├── __init__.py         # Tool schemas, registry & input validation
│   ├── calculator.py       # Safe AST math evaluator
│   ├── web_search.py       # DuckDuckGo (ddgs) search wrapper
│   ├── weather.py          # Open-Meteo REST API client
│   ├── notes.py            # JSON-backed notes/to-do manager
│   └── file_reader.py      # Sandboxed TXT/CSV/PDF reader
├── data/
│   ├── notes.json          # Persistent notes storage
│   └── permitted_files/    # Allowed files for file_reader
├── tests/
│   ├── test_agent.py       # Agent loop, limits & confirmation tests
│   └── test_tools.py       # Tool, validation & security tests
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup & Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your Gemini API key:**
   Copy `.env.example` to `.env` and add your key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

4. **Run unit tests:**
   ```bash
   python -m pytest -v
   ```
