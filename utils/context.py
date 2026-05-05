"""
Path: utils/context.py
A singleton class to manage Playwright browser contexts for each agent session.
This class provides methods to create, retrieve, and close browser contexts, ensuring that each agent session has its own isolated browsing environment. 
The browser contexts are stored in a class-level registry, allowing for easy access and management throughout the agent's lifecycle.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import os
from dataclasses import dataclass, field
from typing import ClassVar, Any

from playwright.async_api import Page, Playwright, async_playwright

logger = logging.getLogger(__name__)

# Only disable sandbox on Linux (required for Docker/rootless containers)
# On Windows/macOS, the sandbox works natively — no flag needed
IS_LINUX = sys.platform.startswith("linux")

@dataclass
class BrowserContext:
    session_id:  str
    page:        Page
    history:     list[str] = field(default_factory=list)
    _playwright: Playwright | None = field(default=None, repr=False)
    _browser:    Any = field(default=None, repr=False) 

    _registry: ClassVar[dict[str, "BrowserContext"]] = {}

    @classmethod
    async def create(
        cls,
        session_id:  str,
        headless:    bool = False, # Set to True when deploying to the cloud!
        start_url:   str  = "about:blank",
        slow_mo:     int  = 500, # Slow down actions for better demo recording; adjust as needed
    ) -> "BrowserContext":
        if session_id in cls._registry:
            return cls._registry[session_id]

        # Creates a portable profile folder inside the project directory
        # This is safe for Windows, Linux, Docker, and Cloud deployments
        profile_dir = os.path.join(os.getcwd(), "agent_profile")

        pw = await async_playwright().start()
        
        # Uses built-in Chromium (ensures cloud compatibility)
        # Uses your real Chrome installation to bypass Google's bot detection
        browser_context = await pw.chromium.launch_persistent_context(
            user_data_dir=profile_dir,
            channel="chrome",
            headless=headless,
            chromium_sandbox=not IS_LINUX, # <--- DISABLES THE SANDBOX (REQUIRED FOR DOCKER/CLOUD)
            slow_mo=slow_mo,
            viewport={"width": 1280, "height": 650},
            args=[],
            ignore_default_args=["--enable-automation"] # <--- REMOVES THE BANNER
        )

        page = browser_context.pages[0] if browser_context.pages else await browser_context.new_page()

        # Mask navigator.webdriver on every page/frame before any scripts run
        await browser_context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)

        await page.goto(start_url)

        ctx = cls(
            session_id=session_id,
            page=page,
            _playwright=pw,
            _browser=browser_context,
        )
        cls._registry[session_id] = ctx
        logger.info("BrowserContext created | session=%s", session_id)
        return ctx

    @classmethod
    def get(cls, session_id: str) -> "BrowserContext":
        ctx = cls._registry.get(session_id)
        if ctx is None:
            raise KeyError(f"No browser session found for id={session_id!r}")
        return ctx

    async def close(self) -> None:
        try:
            if self._browser: await self._browser.close()
            if self._playwright: await self._playwright.stop()
        finally:
            self._registry.pop(self.session_id, None)
            logger.info("BrowserContext closed | session=%s", self.session_id)