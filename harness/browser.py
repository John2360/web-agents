from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from playwright.async_api import Browser, BrowserContext, Page, async_playwright

from agents.base import Action, ActionType, Observation


@dataclass
class BrowserConfig:
    headless: bool = True
    timeout: int = 30_000
    viewport_width: int = 1280
    viewport_height: int = 720


class ManagedBrowser:
    """Wraps Playwright to provide observation extraction and action execution."""

    def __init__(self, config: BrowserConfig | None = None) -> None:
        self.config = config or BrowserConfig()
        self._playwright = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self.page: Page | None = None

    async def launch(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.config.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--no-first-run",
                "--disable-background-timer-throttling",
                "--disable-popup-blocking",
                "--disable-extensions-http-throttling",
            ],
        )
        self._context = await self._browser.new_context(
            viewport={
                "width": self.config.viewport_width,
                "height": self.config.viewport_height,
            },
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        self._context.set_default_timeout(self.config.timeout)
        self.page = await self._context.new_page()

        # Remove navigator.webdriver fingerprint
        await self.page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        """)

    async def close(self) -> None:
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def get_observation(
        self, step: int = 0, task_goal: str = "", screenshot_dir: Path | None = None
    ) -> Observation:
        assert self.page is not None, "Browser not launched"

        screenshot_path = None
        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            screenshot_path = str(screenshot_dir / f"step_{step:03d}.png")
            await self.page.screenshot(path=screenshot_path)

        accessibility_tree = await self._get_accessibility_tree()

        obs = Observation(
            url=self.page.url,
            title=await self.page.title(),
            accessibility_tree=accessibility_tree,
            screenshot_path=screenshot_path,
            step=step,
            task_goal=task_goal,
        )
        # Attach the page reference for agents that need direct page access
        # (e.g., annotated vision agent for taking screenshots)
        obs._page = self.page  # type: ignore[attr-defined]
        return obs

    async def execute_action(self, action: Action) -> str | None:
        """Execute an action. Returns an error string if it failed, None on success."""
        assert self.page is not None, "Browser not launched"

        match action.type:
            case ActionType.CLICK:
                if action.selector:
                    try:
                        await self.page.click(action.selector, timeout=5000)
                    except Exception as e:
                        return f"CLICK FAILED on '{action.selector}': {e}"
            case ActionType.TYPE:
                if action.selector and action.text is not None:
                    if action.metadata.get("use_select"):
                        try:
                            await self.page.select_option(action.selector, label=action.text)
                        except Exception as e1:
                            try:
                                await self.page.fill(action.selector, action.text)
                            except Exception as e2:
                                return f"SELECT FAILED on '{action.selector}' with '{action.text}': {e1} / fill fallback: {e2}"
                    else:
                        try:
                            await self.page.fill(action.selector, action.text)
                        except Exception as e:
                            try:
                                await self.page.click(action.selector)
                                await self.page.keyboard.type(action.text)
                            except Exception as e2:
                                return f"TYPE FAILED on '{action.selector}' with '{action.text}': {e} / keyboard fallback: {e2}"
            case ActionType.GO_TO:
                if action.url:
                    try:
                        await self.page.goto(action.url, wait_until="domcontentloaded", timeout=15_000)
                    except Exception as e:
                        return f"GO_TO FAILED for '{action.url}': {e}"
            case ActionType.SEARCH:
                if action.text:
                    import urllib.parse
                    query = urllib.parse.quote_plus(action.text)
                    search_url = f"https://duckduckgo.com/?q={query}"
                    try:
                        await self.page.goto(search_url, wait_until="domcontentloaded", timeout=15_000)
                        await asyncio.sleep(2)  # Let results render
                        # Auto-click the first organic result
                        first_result = await self.page.evaluate("""() => {
                            // Find first organic result link (skip ads)
                            const articles = document.querySelectorAll('article[id^="r1-"]');
                            for (const art of articles) {
                                const link = art.querySelector('a[data-testid="result-title-a"]');
                                if (link && link.href) return link.href;
                            }
                            // Fallback: any result link
                            const links = document.querySelectorAll('[data-testid="result-title-a"]');
                            if (links.length > 0) return links[0].href;
                            return null;
                        }""")
                        if first_result:
                            try:
                                await self.page.goto(first_result, wait_until="domcontentloaded", timeout=15_000)
                            except Exception:
                                pass  # Stay on DDG if navigation fails
                    except Exception as e:
                        return f"SEARCH FAILED for '{action.text}': {e}"
            case ActionType.SCROLL:
                # Scroll a full viewport height, not a tiny 300px
                viewport_height = self.config.viewport_height or 720
                delta = -viewport_height if action.direction == "up" else viewport_height
                try:
                    await self.page.mouse.wheel(0, delta)
                except Exception as e:
                    return f"SCROLL FAILED: {e}"
            case ActionType.WAIT:
                await asyncio.sleep(1)
            case ActionType.DONE:
                pass

    async def _get_accessibility_tree(self) -> str:
        assert self.page is not None
        try:
            snapshot = await self.page.accessibility.snapshot()  # type: ignore[union-attr]
        except AttributeError:
            # Newer Playwright versions use aria_snapshot
            try:
                return await self.page.locator("body").aria_snapshot()
            except Exception:
                return await self._get_a11y_via_cdp()
        if not snapshot:
            return "(empty page)"
        return _format_a11y_node(snapshot)

    async def _get_a11y_via_cdp(self) -> str:
        """Fallback: extract a simple text representation of the page."""
        assert self.page is not None
        return await self.page.evaluate("""() => {
            function walk(el, depth) {
                let lines = [];
                const role = el.getAttribute('role') || el.tagName.toLowerCase();
                const name = el.getAttribute('aria-label') || el.innerText?.substring(0, 80) || '';
                if (name.trim()) {
                    lines.push('  '.repeat(depth) + '[' + role + '] "' + name.trim().replace(/\\n/g, ' ') + '"');
                }
                for (const child of el.children) {
                    lines.push(...walk(child, depth + 1));
                }
                return lines;
            }
            return walk(document.body, 0).join('\\n');
        }""")


def _format_a11y_node(node: dict, indent: int = 0) -> str:
    prefix = "  " * indent
    role = node.get("role", "")
    name = node.get("name", "")
    value = node.get("value", "")

    parts = [f"{prefix}[{role}]"]
    if name:
        parts.append(f'"{name}"')
    if value:
        parts.append(f"value={value}")

    line = " ".join(parts)
    lines = [line]

    for child in node.get("children", []):
        lines.append(_format_a11y_node(child, indent + 1))

    return "\n".join(lines)
