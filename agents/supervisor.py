"""
Path: agents/supervisor.py
Supervisor Agent — routes transcribed voice commands to the correct sub-agent.
python -m api.server
curl -X POST "http://localhost:8000/sessions?headless=false&start_url=https://stackoverflow.com/"
"""
from __future__ import annotations

import re
import time
import logging
from enum import Enum
from typing import Annotated, Any

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agents.dom_agent import DOMManipulationAgent
from agents.vision_agent import VisionActionAgent
from utils.context import BrowserContext

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Intent taxonomy
# ─────────────────────────────────────────────

class Intent(str, Enum):
    NAVIGATION       = "navigation"         # New fast path for URLs
    DOM_MANIPULATION = "dom_manipulation"   # fast path
    VISION_ACTION    = "vision_action"      # slow path
    UNCLEAR          = "unclear"

# New Navigation Pattern to catch URLs
_NAV_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(go to|open|navigate to|visit)\s+(https?://)?([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b", re.I),
]

_DOM_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(play|pause|mute|unmute|seek|rewind|fast.?forward)\b", re.I),
    re.compile(r"\b(skip|jump)\s+(to\s+)?(\d+)", re.I),
    re.compile(r"\b(\d+)\s*(second|minute|sec|min)", re.I),
    re.compile(r"playback.{0,20}\d", re.I),
    re.compile(r"\b(scroll\s+(up|down|left|right|to (top|bottom)))\b", re.I),
    re.compile(r"\b(go\s+back|go\s+forward|refresh|reload)\b", re.I),
]

_VISION_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(click|tap|press|select|choose|close)\b", re.I),
    re.compile(r"\b(type|enter|fill|write|input)\b", re.I),
    re.compile(r"\b(search|look for|find|book|buy|order|submit|login|sign in)\b", re.I),
    re.compile(r"\b(drag|drop|hover|right.?click)\b", re.I),
    re.compile(r"\b(first|second|third|last|\d+th)\s+(result|article|link|item)\b", re.I),
]

# ─────────────────────────────────────────────
# State shared across all graph nodes
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    transcript:        str
    session_id:        str
    intent:            Intent
    confidence:        float            
    extracted_url:     str | None       # NEW: Store URL for navigation
    action_result:     dict[str, Any]
    messages:          Annotated[list, add_messages]
    routing_latency_ms: float

# ─────────────────────────────────────────────
# Node implementations
# ─────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    text = state["transcript"]
    extracted_url = None

    # 1. Check Navigation First (Highest Priority)
    nav_match = next((p.search(text) for p in _NAV_PATTERNS if p.search(text)), None)
    if nav_match:
        domain = nav_match.group(3)
        extracted_url = f"https://{domain}" if not domain.startswith("http") else domain
        intent = Intent.NAVIGATION
        confidence = 1.0
    else:
        # 2. Check DOM vs Vision
        dom_score    = sum(1 for p in _DOM_PATTERNS    if p.search(text))
        vision_score = sum(1 for p in _VISION_PATTERNS if p.search(text))
        total = dom_score + vision_score or 1

        if dom_score > vision_score:
            intent = Intent.DOM_MANIPULATION
            confidence = dom_score / total
        elif vision_score > 0:
            intent = Intent.VISION_ACTION
            confidence = vision_score / total
        else:
            intent = Intent.VISION_ACTION
            confidence = 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1_000
    logger.info("classify_intent | text=%r → %s (%.0f ms)", text, intent.value, elapsed_ms)

    return {
        **state,
        "intent": intent,
        "confidence": confidence,
        "extracted_url": extracted_url,
        "routing_latency_ms": elapsed_ms,
    }

async def run_nav_agent(state: AgentState) -> AgentState:
    ctx = BrowserContext.get(state["session_id"])
    url = state["extracted_url"]
    
    try:
        await ctx.page.goto(url)
        result = {"success": True, "summary": f"Navigated directly to {url}"}
    except Exception as e:
        result = {"success": False, "summary": f"Failed to navigate: {e}"}

    return {
        **state,
        "action_result": result,
        "messages": state["messages"] + [{"role": "assistant", "content": f"[NAV] {result['summary']}"}],
    }

async def run_dom_agent(state: AgentState) -> AgentState:
    ctx    = BrowserContext.get(state["session_id"])
    agent  = DOMManipulationAgent(ctx)
    result = await agent.execute(state["transcript"]) 
    return {
        **state,
        "action_result": result,
        "messages": state["messages"] + [{"role": "assistant", "content": f"[DOM] {result.get('summary', '')}"}],
    }

async def run_vision_agent(state: AgentState) -> AgentState:
    ctx    = BrowserContext.get(state["session_id"])
    agent  = VisionActionAgent(ctx)
    result = await agent.execute(state["transcript"]) 
    return {
        **state,
        "action_result": result,
        "messages": state["messages"] + [{"role": "assistant", "content": f"[VISION] {result.get('summary', '')}"}],
    }

def handle_unclear(state: AgentState) -> AgentState:
    return {
        **state,
        "action_result": {"success": False, "summary": "I wasn't sure what to do."},
        "messages": state["messages"] + [{"role": "assistant", "content": "Unclear intent."}],
    }

# ─────────────────────────────────────────────
# Graph assembly
# ─────────────────────────────────────────────

def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent", Intent.UNCLEAR)
    if intent == Intent.NAVIGATION:       return "nav_agent"
    if intent == Intent.DOM_MANIPULATION: return "dom_agent"
    if intent == Intent.VISION_ACTION:    return "vision_agent"
    return "unclear"

def build_supervisor_graph() -> CompiledStateGraph:
    g = StateGraph(AgentState)
    g.add_node("classify",     classify_intent)
    g.add_node("nav_agent",    run_nav_agent)
    g.add_node("dom_agent",    run_dom_agent)
    g.add_node("vision_agent", run_vision_agent)
    g.add_node("unclear",      handle_unclear)

    g.set_entry_point("classify")
    g.add_conditional_edges("classify", route_by_intent, {
        "nav_agent":    "nav_agent",
        "dom_agent":    "dom_agent",
        "vision_agent": "vision_agent",
        "unclear":      "unclear",
    })

    g.add_edge("nav_agent",    END)
    g.add_edge("dom_agent",    END)
    g.add_edge("vision_agent", END)
    g.add_edge("unclear",      END)
    return g.compile()

supervisor_graph = build_supervisor_graph()

async def handle_voice_command(transcript: str, session_id: str, history: list[dict] | None = None) -> dict[str, Any]:
    initial_state: AgentState = {
        "transcript": transcript, "session_id": session_id, "intent": Intent.UNCLEAR,
        "confidence": 0.0, "extracted_url": None, "action_result": {}, 
        "messages": history or [], "routing_latency_ms": 0.0,
    }
    return await supervisor_graph.ainvoke(initial_state)