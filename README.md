# 🎙️ Voice-Native Browser Automation Agent

A low-latency, voice-controlled AI agent that takes **full, visible control of a web browser**. Speak a command, watch it execute.

---

## Architecture

```
Microphone
    │  (WebSocket audio stream)
    ▼
Voice Layer (Deepgram / Whisper stub)
    │  transcript string
    ▼
┌─────────────────────────────────────────────┐
│            SUPERVISOR AGENT                 │
│                                             │
│  classify_intent()  ──regex + scoring──►    │
│                                             │
│   DOM score > VISION score?                 │
│       │                    │                │
│       ▼                    ▼                │
│  DOM Agent          Vision Agent            │
│  (Fast Path)        (Slow Path)             │
│  JS injection       Screenshot → VLM        │
└─────────────────────────────────────────────┘
    │
    ▼
Playwright (headful Chromium — visible window)
```

### Routing Decision

| Signal in transcript | Route |
|---|---|
| `play`, `pause`, `seek to X`, `scroll`, `volume`, `go back`, `refresh`, `navigate to URL` | **DOM Agent** (no vision) |
| `click`, `type`, `fill`, `book`, `search`, `select`, `drag`, `first result` | **Vision Agent** (screenshot + Claude claude-sonnet-4-20250514) |
| Ambiguous / unknown | **Vision Agent** (safe fallback) |

---

## Project Structure

```
voice-browser-agent/
├── agents/
│   ├── supervisor.py      ← LangGraph routing graph  ← START HERE
│   ├── dom_agent.py       ← JS injection, no vision
│   └── vision_agent.py    ← screenshot → Claude → click/type
├── api/
│   └── server.py          ← FastAPI + WebSocket endpoint
├── voice/
│   └── transcriber.py     ← stub + Deepgram integration
├── utils/
│   └── context.py         ← BrowserContext (Playwright session registry)
├── tests/
│   └── test_supervisor.py ← pytest routing unit tests
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — add your ANTHROPIC_API_KEY at minimum
```

### 3. Run the server

```bash
python -m api.server
# → http://localhost:8000
```

### 4. Create a browser session (REST)

```bash
curl -X POST "http://localhost:8000/sessions?start_url=https://google.com"
# → { "session_id": "abc-123", "start_url": "https://google.com" }
```

A **visible Chromium window** opens on your desktop.

### 5. Send voice commands (WebSocket)

Connect to `ws://localhost:8000/ws/voice` and send JSON frames:

```json
{ "type": "transcript", "text": "scroll down", "session_id": "abc-123" }
{ "type": "transcript", "text": "search for flights to Madrid", "session_id": "abc-123" }
{ "type": "transcript", "text": "seek to 2:30", "session_id": "abc-123" }
```

Response frames:

```json
{ "type": "ack",    "intent": "dom_manipulation", "transcript": "scroll down" }
{ "type": "result", "success": true, "summary": "SCROLL_DOWN → SCROLLED", "routing_latency_ms": 0.4 }
```

### 6. Run tests

```bash
pytest tests/ -v
```

---

## Latency Budget

| Step | Fast path (DOM) | Slow path (Vision) |
|---|---|---|
| Intent classification | < 1 ms | < 1 ms |
| JS injection | 5–20 ms | — |
| Screenshot capture | — | 80–150 ms |
| Claude claude-sonnet-4-20250514 call | — | 400–900 ms |
| Playwright action | 10–50 ms | 10–50 ms |
| **Total (approx.)** | **< 75 ms** | **< 1 100 ms** |

---

## Extending the Agent

### Add a new DOM command

In `agents/dom_agent.py`, add a pattern to `_DOM_PATTERNS` (supervisor) and a branch in `DOMManipulationAgent._build_js()`.

### Swap the transcription provider

```python
# voice/transcriber.py
transcriber = get_transcriber("deepgram", api_key=os.environ["DEEPGRAM_API_KEY"])
```

### Add a new sub-agent

1. Create `agents/my_agent.py` with an `execute(transcript) -> dict` method.
2. Add a new node to the LangGraph in `agents/supervisor.py`.
3. Extend `classify_intent()` to detect the new intent and add an edge.

---

## Key Dependencies

| Package | Role |
|---|---|
| `langgraph` | Multi-agent state machine and routing |
| `playwright` | Headful browser automation |
| `anthropic` | Vision-language model (Claude claude-sonnet-4-20250514) |
| `fastapi` + `uvicorn` | Async HTTP + WebSocket server |
| `deepgram-sdk` *(optional)* | Streaming speech-to-text |
