"""Example benchmark task: search for a term on Wikipedia."""

from benchmarks.registry import BaseTask, TaskResult, register_task
from harness.browser import ManagedBrowser


@register_task
class WikipediaSearchTask(BaseTask):
    name = "wikipedia_search"
    description = "Search for 'Python (programming language)' on Wikipedia and navigate to the article."
    start_url = "https://en.wikipedia.org"
    max_steps = 10
    difficulty = "easy"

    async def setup(self, browser: ManagedBrowser) -> None:
        assert browser.page is not None
        await browser.page.goto(self.start_url)

    async def evaluate(self, browser: ManagedBrowser) -> TaskResult:
        assert browser.page is not None
        url = browser.page.url.lower()
        title = (await browser.page.title()).lower()

        if "python_(programming_language)" in url or "python (programming language)" in title:
            return TaskResult(score=1.0, reason="Navigated to correct article")

        if "python" in title:
            return TaskResult(score=0.5, reason="Found a Python-related page but not the exact article")

        return TaskResult(score=0.0, reason=f"Did not reach target. Current page: {url}")
