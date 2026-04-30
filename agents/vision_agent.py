"""
Path: agents/vision_agent.py
Vision & Action Agent — Slow Path (Groq Edition).

1. Takes a screenshot of the active viewport.
2. Sends screenshot + transcript to Groq's ultra-fast Llama Vision model.
3. Parses the structured response to determine the action (click, type, etc.).
4. Executes the action via Playwright.
"""

from __future__ import annotations
import asyncio
import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import groq

from utils.context import BrowserContext

logger = logging.getLogger(__name__)

_VLM_CLIENT = groq.Groq()   # reads GROQ_API_KEY from env


_SYSTEM_PROMPT = """\
You are a browser-control assistant.
You receive:
  • A screenshot of the current browser viewport.
  • A natural-language command from the user.

Your job is to identify the precise UI action required and respond with a
**single JSON object only** — no markdown, no explanation.

Schema:
{
  "action":   "click" | "type" | "hover" | "right_click" | "press_key" | "navigate",
  "x":        <pixel x, integer>,
  "y":        <pixel y, integer>,
  "text":     "<text to type, if action is 'type'>",
  "key":      "<key name, if action is 'press_key'>",
  "description": "<one-sentence human-readable summary of what you're doing>"
}

CRITICAL RULES:
- NEVER guess CSS classes, IDs, or selectors. You do not have access to the HTML DOM.
- You MUST rely entirely on estimating the "x" and "y" pixel coordinates of the target element based on the screenshot.
- The coordinate (0,0) is the top-left corner of the image.
- Never refuse; always output valid JSON.
- If the user asks to open a specific website or URL (like YouTube, Google, etc.), 
  ALWAYS use the "navigate" action and put the URL in the "text" field.
- NEVER use the "navigate" action unless the user EXPLICITLY asks to go to a new website, domain, or URL.
- If the user asks to search for a product, use the "type" action to enter the text into the current website's search bar.
- Coordinates must be numbers, NEVER strings."""

# ─────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────

@dataclass
class VisionActionAgent:
    context:    BrowserContext
    _client:    groq.Groq = field(default_factory=lambda: _VLM_CLIENT)


    def _call_vlm(self, transcript: str, screenshot_b64: str) -> dict | None:
        models_to_try = [
            "meta-llama/llama-4-scout-17b-16e-instruct",  # primary
            "llama-3.3-70b-versatile",  # fallback (text only)
        ]

        for model in models_to_try:
            try:
                logger.info(f"🚀 Trying model: {model}")

                messages = [
                    {
                        "role": "system",
                        "content": _SYSTEM_PROMPT
                    }
                ]

                # 👇 Only send image if using vision model
                if "llama-4" in model:
                    messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Command: {transcript}"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{screenshot_b64}"
                                }
                            }
                        ]
                    })
                else:
                    # fallback = text only reasoning
                    messages.append({
                        "role": "user",
                        "content": f"Command: {transcript}. Guess best action."
                    })

                chat_completion = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=512,
                    temperature=0.1,
                )

                raw = chat_completion.choices[0].message.content.strip()
                logger.info(f"🧠 [{model}] Raw: {raw}")

                # Clean markdown
                raw = re.sub(r"^\x60\x60\x60(?:json)?\n?", "", raw)
                raw = re.sub(r"\n?\x60\x60\x60$", "", raw)

                parsed = json.loads(raw)

                # ✅ Basic validation (you had none)
                if "action" not in parsed:
                    raise ValueError("Invalid response structure")

                return parsed

            except Exception as exc:
                logger.warning(f"⚠️ Model {model} failed: {exc}")

        logger.error("❌ All models failed")
        return None
    # ── Playwright executor ──────────────────

    # Make execute async and await the screenshot and plan
    async def execute(self, transcript: str) -> dict[str, Any]:
        t0 = time.perf_counter()

        timestamp = int(time.time() * 1000)
        debug_path = f"debug_logs/screenshot_{self.context.session_id}_{timestamp}.jpg"

        screenshot_bytes = await self.context.page.screenshot(
            path=debug_path, 
            type="jpeg", quality=80
        )

        logger.info(f"📸 Screenshot saved to {debug_path}")

        screenshot_b64   = base64.standard_b64encode(screenshot_bytes).decode('utf-8')
        capture_ms       = (time.perf_counter() - t0) * 1_000
        logger.info("screenshot captured in %.0f ms", capture_ms)

        vlm_t0 = time.perf_counter()
        action_plan = await asyncio.to_thread(
            self._call_vlm, transcript, screenshot_b64)
        vlm_ms = (time.perf_counter() - vlm_t0) * 1_000

        if action_plan is None:
            return {"success": False, "summary": "VLM returned an unreadable response."}

        exec_t0 = time.perf_counter()
        result  = await self._execute_plan(action_plan)
        exec_ms = (time.perf_counter() - exec_t0) * 1_000

        return {
            **result,
            "latency": {
                "screenshot_ms": round(capture_ms, 1),
                "vlm_ms":        round(vlm_ms, 1),
                "exec_ms":       round(exec_ms, 1),
            },
        }

    # CHANGED: Make _execute_plan async and await all Playwright actions
    async def _execute_plan(self, plan: dict) -> dict[str, Any]:
        action      = plan.get("action")
        x           = plan.get("x")
        y           = plan.get("y")
        text        = plan.get("text", "")
        key         = plan.get("key", "")
        description = plan.get("description", action)
        page        = self.context.page

        try:
            if isinstance(x, float) and 0.0 <= x <= 1.0 and isinstance(y, float) and 0.0 <= y <= 1.0:
                viewport = page.viewport_size
                if viewport:
                    x = int(x * viewport["width"])
                    y = int(y * viewport["height"])
                    logger.info(f"📐 Converted relative coordinates to pixels: X:{x}, Y:{y}")
                    
            # 🔴 VISUAL DEBUGGER: DRAW A RED DOT EXACTLY WHERE THE AI CLICKS 🔴
            if x is not None and y is not None:
                logger.info(f"🎯 AI is attempting to click at X:{x}, Y:{y}")
                await page.evaluate(f"""
                    () => {{
                        const dot = document.createElement('div');
                        dot.style.position = 'fixed';
                        dot.style.left = '{x}px';
                        dot.style.top = '{y}px';
                        dot.style.width = '20px';
                        dot.style.height = '20px';
                        dot.style.backgroundColor = 'red';
                        dot.style.borderRadius = '50%';
                        dot.style.border = '2px solid white';
                        dot.style.boxShadow = '0 0 10px red';
                        dot.style.zIndex = '999999';
                        dot.style.transform = 'translate(-50%, -50%)';
                        dot.style.pointerEvents = 'none'; // Don't block the click
                        document.body.appendChild(dot);
                        setTimeout(() => dot.remove(), 4000); // Disappear after 4 seconds
                    }}
                """)

            if action == "click":
                if x is not None and y is not None:
                    await page.mouse.click(x, y)
                else:
                    return {"success": False, "summary": "Failed: No X/Y coordinates provided."}
                    
            elif action == "right_click":
                if x is not None and y is not None:
                    await page.mouse.click(x, y, button="right")
                    
            elif action == "hover":
                if x is not None and y is not None:
                    await page.mouse.move(x, y)
                    
            elif action == "type":
                if x is not None and y is not None:
                    # Click the search bar
                    await page.mouse.click(x, y)
                # Type the text the AI provided
                await page.keyboard.type(text, delay=30)
                # ADD THIS LINE: Force Playwright to hit Enter!
                await page.keyboard.press("Enter")
                logger.info("⌨️ Typed text and pressed Enter.")
                
            elif action == "press_key":
                await page.keyboard.press(key)
            
            elif action == "navigate":
                logger.info(f"🌐 Navigating to: {text}")
                await page.goto(text if text.startswith("http") else f"https://{text}")
                
            else:
                return {"success": False, "summary": f"Unknown action: {action}"}

            return {"success": True, "summary": description, "plan": plan}

        except Exception as exc:
            logger.exception("Execute plan failed | action=%s", action)
            return {"success": False, "summary": str(exc), "plan": plan}