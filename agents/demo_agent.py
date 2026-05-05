"""
Path: agents/demo_agent.py

Guided Browser Demo Agent — "How to create a Personal Access Token in GitHub"

1. Agent receives a trigger to start the demo (either via REST or WebSocket).
2. It runs through a hardcoded sequence of steps, each with a message and a Playwright action.
3. Before each action, it broadcasts a message to all connected UI clients with the step description and intent.
4. For click actions, it injects a red dot at the click location to visually indicate where the agent is interacting.
5. The UI displays the messages and the red dot overlays on the browser window, guiding the user through the process in real-time.

This demo agent is designed to be simple and deterministic, showcasing how an agent can orchestrate browser interactions while providing rich feedback to the user interface.
"""

from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from playwright.async_api import Page

from utils.context import BrowserContext

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Step definitions
# Each step has:
#   selector  – Playwright locator string (XPath or CSS)
#   action    – "click" | "goto"
#   url       – used only when action == "goto"
#   message   – human-readable description sent to the UI BEFORE the action
# ---------------------------------------------------------------------------

START_URL = "https://github.com"

# Wait time between steps
WAIT_TIME = 1.0

STEPS: list[dict] = [
    {
        "action": "goto",
        "url": START_URL,
        "message": "🚀 Starting the demo — navigating to GitHub...",
    },
    {
        "action": "click",
        "selector": "xpath=/html/body/div[1]/div[2]/react-partial[2]/div/header/div/div[3]/div[3]/button",
        "message": "👤 Opening the user menu in the top-right corner...",
    },
    {
        "action": "click",
        "selector": "a[href=\"/settings/profile\"]",
        "message": "⚙️ Navigating to Settings — this is where account preferences live...",
    },
    {
        "action": "click",
        "selector": "a[href=\"/settings/apps\"]",
        "message": "🔧 Opening the Integrations section — Developer Settings is just below here...",
    },
    {
        "action": "click",
        "selector": "//*[@id=\"personal-access-tokens-menu-item\"]",
        "message": "🔑 Clicking Personal Access Tokens in the Developer Settings menu...",
    },
    {
        "action": "click",
        "selector": "a[href=\"/settings/tokens\"]",
        "message": "📋 Entering the Personal Access Tokens (classic) page — here you can see and create tokens...",
    },
    {
        "action": "message_only",
        "message": "✅ We have reached the Personal Access Tokens page! From here, click \"Generate new token\" to create one. Demo complete.",
    },
]

# A data class which will execute the steps in the demo, and can be called from supervisor when intent is Demo
@dataclass
class DemoAgent:
    context: BrowserContext

    async def execute(self) -> dict[str, Any]:
        page = self.context.page
        
        # Rewrite the implementation of run_demo here, since we want to call it from supervisor and not run it as a standalone server
        for i, step in enumerate(STEPS, start=1):
            action = step.get("action", "click")
            message = step.get("message", "")

            logger.info(f"[Step {i}] {message}")

            try:
                if action == "goto":
                    await page.goto(step["url"], wait_until="domcontentloaded", timeout=30_000)
                    await asyncio.sleep(WAIT_TIME)

                elif action == "click":
                    selector = step["selector"]
                    locator = page.locator(selector)
                    
                    # Resolve bounding box for the red dot
                    try:
                        bbox = await locator.bounding_box(timeout=8_000)
                        if bbox:
                            cx = bbox["x"] + bbox["width"] / 2
                            cy = bbox["y"] + bbox["height"] / 2
                            await inject_red_dot(page, cx, cy)
                            logger.info(f"  🔴 Red dot at ({cx:.0f}, {cy:.0f})")
                            await asyncio.sleep(0.6)  # let dot appear before click
                    except Exception as e:
                        logger.warning(f"  Could not resolve bbox for dot: {e}")
                    
                    await locator.click(timeout=10_000)
                    await asyncio.sleep(1.0)  # wait for navigation / animation

                elif action == "message_only":
                    pass  # message was already logged above

            except Exception as e:
                err_msg = f"Step {i} failed: {e}"
                logger.error(err_msg)
                return {"success": False, "summary": err_msg}

        logger.info("Demo run complete.")
        return {"success": True, "summary": "Demo completed successfully."}


# ---------------------------------------------------------------------------
# Red-dot injector
# ---------------------------------------------------------------------------

async def inject_red_dot(page: Page, x: float, y: float) -> None:
    await page.evaluate(f"""
        () => {{
            const dot = document.createElement('div');
            dot.style.cssText = [
                'position:fixed',
                'left:{x}px',
                'top:{y}px',
                'width:22px',
                'height:22px',
                'background:red',
                'border-radius:50%',
                'border:2px solid white',
                'box-shadow:0 0 12px red',
                'z-index:999999',
                'transform:translate(-50%,-50%)',
                'pointer-events:none',
                'transition:opacity 0.5s ease 3.5s',
            ].join(';');
            document.body.appendChild(dot);
            setTimeout(() => dot.remove(), 4000);
        }}
    """)
