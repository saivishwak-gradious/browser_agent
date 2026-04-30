"""
Path: agents/dom_agent.py
DOM Manipulation Agent — Fast Path.

Generates and injects vanilla JavaScript directly into the page.
Never takes a screenshot; zero vision-model calls.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from utils.context import BrowserContext

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# JS template library
# ─────────────────────────────────────────────

_JS = {
    "video_seek": """
        (function(t){{
            var v = document.querySelector('video');
            if (!v) return 'NO_VIDEO';
            v.currentTime = t;
            return 'SEEKED_TO_' + t;
        }})({seconds});
    """,

    "video_play": """
        (function(){{
            var v = document.querySelector('video');
            if (!v) return 'NO_VIDEO';
            v.play(); return 'PLAYING';
        }})();
    """,

    "video_pause": """
        (function(){{
            var v = document.querySelector('video');
            if (!v) return 'NO_VIDEO';
            v.pause(); return 'PAUSED';
        }})();
    """,

    "video_mute": """
        (function(muted){{
            var v = document.querySelector('video');
            if (!v) return 'NO_VIDEO';
            v.muted = muted; return muted ? 'MUTED' : 'UNMUTED';
        }})({muted});
    """,

    "volume": """
        (function(vol){{
            var v = document.querySelector('video, audio');
            if (!v) return 'NO_MEDIA';
            v.volume = Math.min(1, Math.max(0, vol / 100));
            return 'VOLUME_' + vol;
        }})({level});
    """,

    "scroll": """
        (function(x, y){{
            window.scrollBy({{left: x, top: y, behavior: 'smooth'}});
            return 'SCROLLED';
        }})({x}, {y});
    """,

    "scroll_to_top": "window.scrollTo({top:0,behavior:'smooth'}); 'TOP';",
    "scroll_to_bottom": "window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'}); 'BOTTOM';",

    "navigate_back":    "history.back(); 'BACK';",
    "navigate_forward": "history.forward(); 'FORWARD';",
    "reload":           "location.reload(); 'RELOAD';",

    "navigate_to": """
        (function(url){{
            location.href = url; return 'NAVIGATING';
        }})('{url}');
    """,
}

SCROLL_STEP_PX = 400    # pixels per scroll command


# ─────────────────────────────────────────────
# Parser helpers
# ─────────────────────────────────────────────

def _parse_time_seconds(text: str) -> float | None:
    """
    Converts natural-language time expressions to seconds.
    e.g. "2 minutes 30 seconds", "1:45", "90 seconds", "2:30"
    """
    # HH:MM or MM:SS colon format
    m = re.search(r"(\d+):(\d{2})", text)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))

    total = 0.0
    if h := re.search(r"(\d+)\s*h(our)?s?", text, re.I):
        total += float(h.group(1)) * 3600
    if m := re.search(r"(\d+)\s*m(in(ute)?)?s?", text, re.I):
        total += float(m.group(1)) * 60
    if s := re.search(r"(\d+)\s*s(ec(ond)?)?s?", text, re.I):
        total += float(s.group(1))

    return total if total > 0 else None


def _parse_volume(text: str) -> int | None:
    m = re.search(r"volume\s+(?:to\s+)?(\d+)", text, re.I)
    return int(m.group(1)) if m else None


def _parse_url(text: str) -> str | None:
    m = re.search(r"navigate\s+to\s+(https?://\S+|\S+\.\S+)", text, re.I)
    if m:
        url = m.group(1)
        return url if url.startswith("http") else f"https://{url}"
    return None


# ─────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────

@dataclass
class DOMManipulationAgent:
    context: BrowserContext

    # def execute(self, transcript: str) -> dict[str, Any]:
    #     t = transcript.lower()
    #     js, label = self._build_js(t, transcript)

    #     if js is None:
    #         return {
    #             "success": False,
    #             "summary": f"DOM agent could not parse: {transcript!r}",
    #         }

    #     try:
    #         result = self.context.page.evaluate(js)
    #         logger.info("DOM execute | label=%s result=%s", label, result)
    #         return {
    #             "success": True,
    #             "summary": f"{label} → {result}",
    #             "js":      js,
    #             "raw":     result,
    #         }
    #     except Exception as exc:
    #         logger.exception("DOM execute failed | label=%s", label)
    #         return {"success": False, "summary": str(exc)}


    # CHANGED: Added async to def, and await to evaluate
    async def execute(self, transcript: str) -> dict[str, Any]:
        t = transcript.lower()
        js, label = self._build_js(t, transcript)

        if js is None:
            return {"success": False, "summary": f"DOM agent could not parse: {transcript!r}"}

        try:
            result = await self.context.page.evaluate(js) 
            logger.info("DOM execute | label=%s result=%s", label, result)
            return {"success": True, "summary": f"{label} → {result}", "js": js, "raw": result}
        except Exception as exc:
            logger.exception("DOM execute failed | label=%s", label)
            return {"success": False, "summary": str(exc)}

    # ── JS builder ───────────────────────────

    def _build_js(self, t: str, raw: str) -> tuple[str | None, str]:
        # ── Video seek ──────────────────────
        if re.search(r"\b(seek|jump|go|playback).{0,20}\b(to\s+)?\d", t):
            secs = _parse_time_seconds(raw)
            if secs is not None:
                return _JS["video_seek"].format(seconds=secs), f"SEEK({secs}s)"

        # ── Play / pause ────────────────────
        if re.search(r"\bplay\b", t) and "pause" not in t:
            return _JS["video_play"], "PLAY"
        if re.search(r"\bpause\b", t):
            return _JS["video_pause"], "PAUSE"

        # ── Mute / unmute ───────────────────
        if "unmute" in t:
            return _JS["video_mute"].format(muted="false"), "UNMUTE"
        if "mute" in t:
            return _JS["video_mute"].format(muted="true"), "MUTE"

        # ── Volume ──────────────────────────
        vol = _parse_volume(t)
        if vol is not None:
            return _JS["volume"].format(level=vol), f"VOLUME({vol})"
        if "volume up" in t:
            return _JS["volume"].format(level=80), "VOLUME(80)"
        if "volume down" in t:
            return _JS["volume"].format(level=30), "VOLUME(30)"

        # ── Scroll ──────────────────────────
        if "scroll to top" in t or "top of page" in t:
            return _JS["scroll_to_top"], "SCROLL_TOP"
        if "scroll to bottom" in t or "bottom of page" in t:
            return _JS["scroll_to_bottom"], "SCROLL_BOTTOM"
        if "scroll down" in t:
            return _JS["scroll"].format(x=0, y=SCROLL_STEP_PX), "SCROLL_DOWN"
        if "scroll up" in t:
            return _JS["scroll"].format(x=0, y=-SCROLL_STEP_PX), "SCROLL_UP"
        if "scroll right" in t:
            return _JS["scroll"].format(x=SCROLL_STEP_PX, y=0), "SCROLL_RIGHT"
        if "scroll left" in t:
            return _JS["scroll"].format(x=-SCROLL_STEP_PX, y=0), "SCROLL_LEFT"

        # ── Browser navigation ───────────────
        if re.search(r"\bgo\s+back\b", t):
            return _JS["navigate_back"], "BACK"
        if re.search(r"\bgo\s+forward\b", t):
            return _JS["navigate_forward"], "FORWARD"
        if re.search(r"\b(refresh|reload)\b", t):
            return _JS["reload"], "RELOAD"

        url = _parse_url(raw)
        if url:
            return _JS["navigate_to"].format(url=url), f"NAVIGATE({url})"

        return None, "UNKNOWN"
