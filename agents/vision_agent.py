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

from PIL import Image, ImageDraw, ImageFont
import io

import groq
from playwright.async_api import Page

from utils.context import BrowserContext

logger = logging.getLogger(__name__)

_VLM_CLIENT = groq.Groq()   # reads GROQ_API_KEY from env


_SYSTEM_PROMPT = """You are a browser-control assistant.
You receive:
  1. An annotated screenshot with numbered orange boxes on every interactive element.
  2. A text list of those elements with their labels and descriptions.
  3. A natural-language command from the user.

Your job: identify which element to interact with and respond with a single JSON object only.

Schema:
{
  "action": "click" | "type" | "hover" | "right_click" | "press_key" | "navigate",
  "element_id": <integer id from the annotated screenshot, or null if not applicable>,
  "text": "<text to type, if action is type>",
  "key": "<key name, if action is press_key>",
  "description": "<one-sentence summary of what you are doing>"
}

RULES:
- ALWAYS prefer element_id over guessing coordinates.
- Only omit element_id for press_key or navigate actions.
- If no element matches, choose the closest one and explain in description.
- Never refuse — always output valid JSON.
"""

async def get_interactive_elements(page: Page) -> list[dict]:
    """Extract all visible interactive elements with their bounding boxes."""
    return await page.evaluate("""
        () => {
            const SELECTORS = 'a, button, input, select, textarea, [role="button"], [role="link"], [role="tab"], [role="menuitem"], [role="checkbox"], [tabindex]:not([tabindex="-1"])';
            const elements = Array.from(document.querySelectorAll(SELECTORS));
            const results = [];
            let idx = 1;

            for (const el of elements) {
                const rect = el.getBoundingClientRect();
                // Skip hidden or zero-size elements
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.top < 0 || rect.bottom > window.innerHeight) continue;
                if (getComputedStyle(el).visibility === 'hidden') continue;

                results.push({
                    id: idx++,
                    tag: el.tagName.toLowerCase(),
                    type: el.type || null,
                    text: (el.innerText || el.value || el.placeholder || el.ariaLabel || '').trim().slice(0, 80),
                    x: Math.round(rect.left + rect.width / 2),   // center x
                    y: Math.round(rect.top + rect.height / 2),    // center y
                    width: Math.round(rect.width),
                    height: Math.round(rect.height),
                });
            }
            return results;
        }
    """)

def annotate_screenshot(screenshot_bytes: bytes, elements: list[dict]) -> str:
    """Draw numbered boxes on screenshot. Returns `base64` string."""
    img = Image.open(io.BytesIO(screenshot_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)

    for el in elements:
        x, y, w, h = el["x"], el["y"], el["width"], el["height"]
        x1, y1 = x - w // 2, y - h // 2
        x2, y2 = x + w // 2, y + h // 2

        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=(255, 80, 0), width=2)

        # Draw label badge
        label = str(el["id"])
        draw.rectangle([x1, y1 - 16, x1 + len(label) * 8 + 4, y1], fill=(255, 80, 0))
        draw.text((x1 + 2, y1 - 15), label, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ─────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────

@dataclass
class VisionActionAgent:
    context:    BrowserContext
    _client:    groq.Groq = field(default_factory=lambda: _VLM_CLIENT)


    def _call_vlm(self, transcript: str, screenshot_b64: str, elements_list: str) -> dict | None:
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
                        "content": _SYSTEM_PROMPT +
                        (f"\n\nElement List:\n{elements_list}" if elements_list else "\n\nNo interactive elements detected.")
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

        # 1. Take screenshot of the current viewport
        timestamp = int(time.time() * 1000)
        debug_path = f"debug_logs/screenshot_{self.context.session_id}_{timestamp}.jpg"

        screenshot_bytes = await self.context.page.screenshot(
            path=debug_path, 
            type="jpeg", quality=80
        )

        logger.info(f"📸 Screenshot saved to {debug_path}")

        # 2. Extract interactive elements
        elements = await get_interactive_elements(self.context.page)
        logger.info(f"🔍 Found {len(elements)} interactive elements")

        # 3. Annotate screenshot with SOM labels
        if elements:
            screenshot_b64 = annotate_screenshot(screenshot_bytes, elements)
        else:
            screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")

        # Save this screenshot_b64 as a image file for debugging
        annotated_path = f"debug_logs/annotated_{self.context.session_id}_{timestamp}.jpg"
        with open(annotated_path, "wb") as f:
            f.write(base64.b64decode(screenshot_b64))

        capture_ms = (time.perf_counter() - t0) * 1_000
        logger.info("Screenshot captured in %.0f ms", capture_ms)

        # 4. Build element list text for prompt context
        element_list = "\n".join(
            f"[{el['id']}] <{el['tag']}> \"{el['text']}\" at ({el['x']}, {el['y']})"
            for el in elements
        ) if elements else None

        # 5. Call VLM to get action plan
        # NOTE: We send the annotated screenshot and element list as context, but the VLM should primarily rely on the numbered boxes for accuracy.
        vlm_t0 = time.perf_counter()
        action_plan = await asyncio.to_thread(
            self._call_vlm, transcript, screenshot_b64, element_list
        )
        vlm_ms = (time.perf_counter() - vlm_t0) * 1_000

        if action_plan is None:
            return {"success": False, "summary": "VLM returned an unreadable response."}

        exec_t0 = time.perf_counter()
        result  = await self._execute_plan(action_plan, elements)
        exec_ms = (time.perf_counter() - exec_t0) * 1_000

        return {
            **result,
            "latency": {
                "screenshot_ms": round(capture_ms, 1),
                "vlm_ms":        round(vlm_ms, 1),
                "exec_ms":       round(exec_ms, 1),
            },
        }

    async def _execute_plan(self, plan: dict, elements: list[dict]) -> dict[str, Any]:
        action      = plan.get("action")
        element_id  = plan.get("element_id")
        x           = plan.get("x")
        y           = plan.get("y")
        text        = plan.get("text", "")
        key         = plan.get("key", "")
        description = plan.get("description", action)
        page        = self.context.page

        # ── SOM resolution: element_id → exact bounding-box center ──────────────
        element_id = plan.get("element_id")
        if element_id and elements:
            matched = next((e for e in elements if e["id"] == element_id), None)
            if matched:
                x = matched["x"]
                y = matched["y"]
                logger.info(f"🎯 Resolved element_id={element_id} → X:{x}, Y:{y} | \"{matched.get('text', '')}\"")
            else:
                logger.warning(f"⚠️  element_id={element_id} not found in elements list — falling back to raw coords")
        # ────────────────────────────────────────────────────────────────────────


        try:
            # Relative float coord fallback (0.0–1.0 range)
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
                
                # Clear the text if it's an input field (best effort)
                await page.keyboard.press("Control+A")
                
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