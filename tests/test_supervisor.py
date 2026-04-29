"""
Tests for the Supervisor intent classifier.

Run with:  pytest tests/test_supervisor.py -v
"""

import pytest
from agents.supervisor import classify_intent, Intent, AgentState


def _make_state(text: str) -> AgentState:
    return AgentState(
        transcript=text,
        session_id="test",
        intent=Intent.UNCLEAR,
        confidence=0.0,
        action_result={},
        messages=[],
        routing_latency_ms=0.0,
    )


# ─── DOM path ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "seek to 2:30",
    "playback to 2 minutes 30 seconds",
    "jump to 90 seconds",
    "pause the video",
    "play",
    "mute this",
    "unmute please",
    "scroll down",
    "scroll to top",
    "go back",
    "refresh the page",
    "volume up",
    "volume to 50",
    "navigate to https://example.com",
])
def test_dom_intent(text):
    result = classify_intent(_make_state(text))
    assert result["intent"] == Intent.DOM_MANIPULATION, (
        f"Expected DOM for {text!r}, got {result['intent']}"
    )
    assert result["confidence"] > 0


# ─── Vision path ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "click the login button",
    "type hello world in the search box",
    "book a flight to Madrid",
    "click the first search result",
    "fill in the form with my details",
    "right-click on the image",
    "select the dropdown option",
])
def test_vision_intent(text):
    result = classify_intent(_make_state(text))
    assert result["intent"] == Intent.VISION_ACTION, (
        f"Expected VISION for {text!r}, got {result['intent']}"
    )
    assert result["confidence"] > 0


# ─── Edge cases ─────────────────────────────────────────────────────────────

def test_empty_transcript():
    result = classify_intent(_make_state(""))
    # Should not crash; defaults to VISION (safe fallback)
    assert result["intent"] in (Intent.VISION_ACTION, Intent.UNCLEAR)


def test_ambiguous_defaults_to_vision():
    result = classify_intent(_make_state("do something with the page"))
    assert result["intent"] == Intent.VISION_ACTION


def test_routing_latency_is_recorded():
    result = classify_intent(_make_state("scroll down"))
    assert result["routing_latency_ms"] >= 0
