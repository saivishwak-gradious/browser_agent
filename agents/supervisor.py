"""
Path: agents/supervisor.py
Supervisor Agent — routes transcribed voice commands to the correct sub-agent.
python -m api.server
curl -X POST "http://localhost:8000/sessions?headless=false&start_url=https://github.com/"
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
from agents.demo_agent import DemoAgent
from utils.context import BrowserContext

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Intent taxonomy
# ─────────────────────────────────────────────

class Intent(str, Enum):
    NAVIGATION       = "navigation"         # New fast path for URLs
    DOM_MANIPULATION = "dom_manipulation"   # fast path
    VISION_ACTION    = "vision_action"      # slow path
    DEMO_ACTION      = "demo_action"        # predefined demo sequence
    UNCLEAR          = "unclear"

# New Navigation Pattern to catch URLs
_NAV_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(go to|open|navigate to|visit)\s+(.+)$", re.I),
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

# User might say "run the demo", "show me the demo", "How to create access tokens in github?"
_DEMO_PATTERNS: list[re.Pattern] = [
    # "run the demo", "start demo", "show me the demo"
    re.compile(r"\b(run|start|show)\b.*\bdemo\b", re.I),

    # "how to create/make/generate access token(s) in github"
    re.compile(r"\b(how|can)\b.*(create|make|generate|set\s+up).*(access\s*token|personal\s+access)", re.I),

    # "github access token" or "github personal access token"
    re.compile(r"\bgithub\b.*(access\s*token|personal\s+access)", re.I),

    # reverse: "access token in/on/for github"
    re.compile(r"\baccess\s*token\b.*(in|on|for)\s+github", re.I),
]

# Minimum demo score needed to claim DEMO_ACTION over competing intents
_DEMO_MIN_SCORE = 1.0
# Weight multiplier: demo patterns are more specific, so reward them more
_DEMO_WEIGHT    = 2.0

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

    # ── Priority 1: Navigation (deterministic URL match) ──────────────────
    nav_match = next((p.search(text) for p in _NAV_PATTERNS if p.search(text)), None)
    if nav_match:
        extracted_url = nav_match.group(2).strip().rstrip(".!?")
        intent = Intent.NAVIGATION
        confidence = 1.0
    else:
        # 2. Check for DOM vs Vision vs Demo
        dom_score    = sum(1 for p in _DOM_PATTERNS    if p.search(text))
        vision_score = sum(1 for p in _VISION_PATTERNS if p.search(text))
        demo_score   = sum(1 for p in _DEMO_PATTERNS   if p.search(text))
        
        # Apply weight so specific demo patterns aren't drowned by noisy counts
        weighted_demo = demo_score * _DEMO_WEIGHT
        total = dom_score + vision_score + weighted_demo or 1

        # ── Priority 2: Demo (explicit intent, high specificity) ───────────
        if demo_score >= _DEMO_MIN_SCORE and weighted_demo >= max(dom_score, vision_score):
            intent     = Intent.DEMO_ACTION
            confidence = weighted_demo / total

        # ── Priority 3: DOM (fast, structural actions) ─────────────────────
        elif dom_score > vision_score:
            intent     = Intent.DOM_MANIPULATION
            confidence = dom_score / total

        # ── Priority 4: Vision (element-level interaction) ─────────────────
        elif vision_score > 0:
            intent     = Intent.VISION_ACTION
            confidence = vision_score / total

        # ── Fallback ───────────────────────────────────────────────────────
        else:
            intent     = Intent.UNCLEAR
            confidence = 0.0
        
        # # 2. Check DOM vs Vision
        # dom_score    = sum(1 for p in _DOM_PATTERNS    if p.search(text))
        # vision_score = sum(1 for p in _VISION_PATTERNS if p.search(text))
        # total = dom_score + vision_score or 1

        # if dom_score > vision_score:
        #     intent = Intent.DOM_MANIPULATION
        #     confidence = dom_score / total
        # elif vision_score > 0:                # implies vision_score >= demo_score
        #     intent = Intent.VISION_ACTION
        #     confidence = vision_score / total
        # else:
        #     intent = Intent.VISION_ACTION
        #     confidence = 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1_000
    logger.info(
        "classify_intent | text=%r → %s (%.0f ms)", 
        text, intent.value, elapsed_ms)

    return {
        **state,
        "intent":               intent,
        "confidence":           confidence,
        "extracted_url":        extracted_url,
        "routing_latency_ms":   elapsed_ms,
    }

async def run_nav_agent(state: AgentState) -> AgentState:
    ctx = BrowserContext.get(state["session_id"])
    target = state["extracted_url"]

    common_sites = {
        "google": "https://www.google.com",
        "youtube": "https://www.youtube.com",
        "github": "https://www.github.com",
        "linkedin": "https://www.linkedin.com",
        "gmail": "https://mail.google.com",
    }

    url = common_sites.get(target.lower(), None)

    if url is None:
        if "." in target:
            url = target if target.startswith("http") else f"https://{target}"
        else:
            url = f"https://www.{target.replace(' ', '')}.com"
    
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

async def run_demo_agent(state: AgentState) -> AgentState:
    ctx    = BrowserContext.get(state["session_id"])
    agent  = DemoAgent(ctx)
    result = await agent.execute() 
    return {
        **state,
        "action_result": result,
        "messages": state["messages"] + [{"role": "assistant", "content": f"[DEMO] {result.get('summary', '')}"}],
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
    if intent == Intent.DEMO_ACTION:      return "demo_agent"
    return "unclear"

def build_supervisor_graph() -> CompiledStateGraph:
    g = StateGraph(AgentState)
    g.add_node("classify",     classify_intent)
    g.add_node("nav_agent",    run_nav_agent)
    g.add_node("dom_agent",    run_dom_agent)
    g.add_node("vision_agent", run_vision_agent)
    g.add_node("demo_agent",   run_demo_agent)
    g.add_node("unclear",      handle_unclear)

    g.set_entry_point("classify")
    g.add_conditional_edges("classify", route_by_intent, {
        "nav_agent":    "nav_agent",
        "dom_agent":    "dom_agent",
        "vision_agent": "vision_agent",
        "demo_agent":   "demo_agent",
        "unclear":      "unclear",
    })

    g.add_edge("nav_agent",    END)
    g.add_edge("dom_agent",    END)
    g.add_edge("vision_agent", END)
    g.add_edge("demo_agent",   END)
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