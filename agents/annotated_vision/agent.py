"""Annotated Vision Agent v2 — multi-action batching + inline planning.

The agent:
1. Screenshots the page and overlays numbered labels on interactive elements
2. On the first step, generates a brief plan for the task
3. Sends the annotated image + element list to a vision LLM
4. The LLM returns multiple actions to execute in sequence
5. Can inspect elements for more context (date formats, dropdown options)
6. Error feedback from failed actions informs the next step

Requires env vars:
  - GOOGLE_API_KEY (for Gemini)
  - OPENAI_API_KEY (for GPT-4o)
  - ANTHROPIC_API_KEY (for Claude)
"""

from __future__ import annotations

import base64
import os
from typing import Any

from agents.base import Action, ActionType, BaseAgent, Observation, TokenUsage
from agents.annotated_vision.annotator import (
    Element,
    annotate_screenshot,
    format_element_list,
    inspect_element,
)

SYSTEM_PROMPT = """\
You are a web navigation agent. You see an annotated screenshot of a webpage where \
interactive elements are highlighted with red boxes and numbered labels.

You also receive a text list of those elements with their types and current values.

Your job: complete the user's goal efficiently by outputting MULTIPLE actions per step.

## Response Format

First, on step 0, output a brief PLAN (2-4 lines), then your actions.
On subsequent steps, output only actions.

Output one action per line. You can output up to 5 actions that will execute in sequence:

  click <number>
  type <number> <text to type>
  select <number> <option text>
  search <query>
  go_to <url>
  scroll down
  scroll up
  inspect <number>
  done

Use "search" to search the web via DuckDuckGo when you need to find a website or information.
Use "go_to" to navigate directly to a URL you already know.

## Search Results
When on a search results page (DuckDuckGo, Google, etc.):
- The actual result links are usually the elements with long descriptive text or URLs
- Do NOT click navigation tabs (All, Images, Videos, News, Maps) — those filter results, not open them
- Click the result TITLE or URL link to navigate to that website
- If you see a URL like "https://example.com/page" in the element list, that's a result link — click it

## Batching Rules
- Batch related actions together: fill a form's fields + click submit in ONE step
- Example — login form: type 3 user@example.com → type 4 password123 → click 5
- Example — fill shipping: type 6 Jane Smith → type 7 123 Main St → type 8 Austin → select 9 Texas → type 10 73301
- DO NOT batch actions that change the page (click a navigation link) with actions after it
- After a page-changing click, output ONLY that click — the page will reload with new elements

## Inspect Tool
Use "inspect <number>" when you need context before acting:
- Date inputs: inspect to see required format (YYYY-MM-DD vs MM/DD/YYYY)
- Dropdowns: inspect to see available options
- Unknown elements: inspect to see HTML structure

Inspect results appear immediately and you can then continue with actions.

## Information Gathering (IMPORTANT)
When the task asks you to FIND, LIST, or SHOW information:
- FIRST read the page content visible in the screenshot — the answer may already be there!
- If the page shows the requested information (prices, locations, options, etc.),
  report it IMMEDIATELY with "done FINDINGS: <your detailed findings>"
- Do NOT click around looking for more if the current page already answers the question
- If the page only has partial information, collect what's visible, then search for more
- ALWAYS prefer reading over clicking when gathering information

## Rules
- Be efficient — batch as many safe actions as possible per step
- For form fields, fill ALL visible fields in one step, then click submit
- For dropdowns (<select>), use "select" with the exact option text
- For date inputs, ALWAYS inspect first to check the format
- Output ONLY action lines, no explanations or commentary
- When reporting findings, use: done FINDINGS: <detailed results>
- If a page has the answer visible, report it immediately — don't click around unnecessarily
"""


def _parse_line(text: str, elements: list[Element]) -> tuple[Action | None, int | None]:
    """Parse a single action line. Returns (action, inspect_index)."""
    text = text.strip().strip("`").strip()
    if not text or text.startswith("#") or text.startswith("PLAN"):
        return None, None  # Skip plan lines and comments

    if text.lower().startswith("done"):
        # Capture any findings after "done"
        findings = text[4:].strip()
        if findings.upper().startswith("FINDINGS:"):
            findings = findings[9:].strip()
        metadata = {"findings": findings} if findings else {}
        return Action(type=ActionType.DONE, metadata=metadata), None
    if text.lower().startswith("scroll up"):
        return Action(type=ActionType.SCROLL, direction="up"), None
    if text.lower().startswith("scroll down") or text.lower() == "scroll":
        return Action(type=ActionType.SCROLL, direction="down"), None
    if text.lower().startswith("wait"):
        return Action(type=ActionType.WAIT), None

    parts = text.split(None, 2)
    if len(parts) < 2:
        return None, None  # Skip unparseable lines (likely plan text)

    action_word = parts[0].lower()

    # search and go_to don't need an element index
    if action_word == "search":
        query = text[len("search "):].strip()
        return Action(type=ActionType.SEARCH, text=query), None
    if action_word == "go_to":
        url = parts[1] if len(parts) > 1 else ""
        return Action(type=ActionType.GO_TO, url=url), None

    try:
        idx = int(parts[1])
    except ValueError:
        return None, None  # Skip lines that aren't actions

    if action_word == "inspect":
        return None, idx

    el = next((e for e in elements if e.index == idx), None)
    if not el:
        return None, None  # Skip invalid element refs

    if action_word == "click":
        return Action(type=ActionType.CLICK, selector=el.selector, metadata={"element": idx}), None
    elif action_word == "type":
        value = parts[2] if len(parts) > 2 else ""
        return Action(type=ActionType.TYPE, selector=el.selector, text=value, metadata={"element": idx}), None
    elif action_word == "select":
        value = parts[2] if len(parts) > 2 else ""
        return Action(type=ActionType.TYPE, selector=el.selector, text=value, metadata={"element": idx, "select": True, "use_select": True}), None

    return None, None


def _parse_response(text: str, elements: list[Element]) -> tuple[list[Action], list[int]]:
    """Parse multi-line LLM response into actions and inspect requests."""
    actions: list[Action] = []
    inspects: list[int] = []

    lines = text.strip().split("\n")

    # Find if "done" appears anywhere — capture everything from that line onward as findings
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("done"):
            # Capture this line + all remaining lines as findings
            findings_lines = lines[i:]
            full_findings = "\n".join(findings_lines).strip()
            if full_findings.lower().startswith("done"):
                full_findings = full_findings[4:].strip()
            if full_findings.upper().startswith("FINDINGS:"):
                full_findings = full_findings[9:].strip()

            # Parse any action lines BEFORE the done
            for pre_line in lines[:i]:
                action, inspect_idx = _parse_line(pre_line, elements)
                if inspect_idx is not None:
                    inspects.append(inspect_idx)
                elif action is not None:
                    actions.append(action)

            actions.append(Action(type=ActionType.DONE, metadata={"findings": full_findings} if full_findings else {}))
            return actions, inspects

    for line in lines:
        action, inspect_idx = _parse_line(line, elements)
        if inspect_idx is not None:
            inspects.append(inspect_idx)
        elif action is not None:
            actions.append(action)

    return actions, inspects


class AnnotatedVisionAgent(BaseAgent):
    MAX_INSPECTS_PER_STEP = 3
    supports_batch = True

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        provider: str = "gemini",
    ) -> None:
        super().__init__()
        self.model = model
        self.provider = provider
        self._history: list[str] = []
        self._last_error: str | None = None
        self._plan: str | None = None
        self._last_url: str | None = None
        self._stagnant_count: int = 0

    def report_error(self, error: str) -> None:
        self._last_error = error

    def _get_loop_nudge(self) -> str:
        """Detect repeated actions and stagnant pages, return a nudge message."""
        nudges = []

        # Check for repeated actions in recent history
        if len(self._history) >= 3:
            last_3 = self._history[-3:]
            if len(set(last_3)) == 1:
                count = 0
                for h in reversed(self._history):
                    if h == last_3[0]:
                        count += 1
                    else:
                        break

                nudges.append(
                    f"🚨 STUCK: You have repeated '{last_3[0]}' {count} times. "
                    f"STOP doing this action — it is NOT working.\n"
                    f"You MUST try something DIFFERENT on this step. Options:\n"
                    f"- If there is a popup/modal/overlay, find its close button (×) and click it\n"
                    f"- Click a DIFFERENT element number than {last_3[0].split()[-1] if last_3[0].split() else '?'}\n"
                    f"- Scroll to find elements you haven't tried\n"
                    f"- Use inspect to understand what's blocking you\n"
                    f"DO NOT repeat '{last_3[0]}' again."
                )

        # Check for page stagnation
        if self._stagnant_count >= 3:
            nudges.append(
                f"🚨 PAGE STAGNANT: The page has not changed after {self._stagnant_count} actions. "
                f"Something is blocking your interactions — likely a popup, modal, or overlay. "
                f"Look for close/dismiss buttons, or try clicking a different area of the page."
            )

        return "\n\n".join(nudges)

    async def act(self, observation: Observation) -> Action:
        """Single action fallback."""
        batch = await self.act_batch(observation)
        return batch[0] if batch else Action(type=ActionType.DONE)

    def _get_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc
        except Exception:
            return url

    async def act_batch(self, observation: Observation) -> list[Action]:
        page = getattr(observation, "_page", None)
        if page is None:
            return [Action(type=ActionType.DONE, metadata={"error": "No page access"})]

        # Track page stagnation and domain changes
        current_domain = self._get_domain(observation.url)
        if observation.url == self._last_url:
            self._stagnant_count += 1
        else:
            self._stagnant_count = 0
            # If domain changed, invalidate the plan — we need a new one
            if self._last_url and self._get_domain(self._last_url) != current_domain:
                self._plan = None
            self._last_url = observation.url

        img_bytes, elements = await annotate_screenshot(page)
        element_list_text = format_element_list(elements)
        img_b64 = base64.b64encode(img_bytes).decode("ascii")

        # Extract visible page text for information gathering tasks
        try:
            page_text = await page.evaluate(
                "() => document.body.innerText.substring(0, 3000)"
            )
        except Exception:
            page_text = ""

        # Build prompt
        history_context = ""
        if self._history:
            history_context = "\nPrevious actions:\n" + "\n".join(self._history[-8:]) + "\n"

        plan_context = ""
        if self._plan:
            plan_context = f"\nYour plan:\n{self._plan}\n"

        error_context = ""
        if self._last_error:
            error_context = (
                f"\n⚠️ LAST ACTION FAILED:\n{self._last_error}\n"
                f"Try a different element or approach.\n"
            )
            self._last_error = None

        loop_nudge = self._get_loop_nudge()

        step_instruction = ""
        if self._plan is None:
            step_instruction = (
                "\nYou need a PLAN before acting. First output a brief plan "
                "(2-5 lines starting with 'PLAN:') for how to achieve the goal "
                "on this page, then output your actions.\n"
            )

        loop_section = f"\n{loop_nudge}\n" if loop_nudge else ""

        # Truncate page text to keep prompt manageable
        page_text_section = ""
        if page_text.strip():
            page_text_section = f"\nPage text content:\n{page_text[:2000]}\n"

        user_message = (
            f"Goal: {observation.task_goal}\n"
            f"Current URL: {observation.url}\n"
            f"Step: {observation.step}\n"
            f"{plan_context}"
            f"{history_context}"
            f"{error_context}"
            f"{loop_section}"
            f"{step_instruction}"
            f"{page_text_section}\n"
            f"Interactive elements on page:\n{element_list_text}\n\n"
            f"If the page text above already contains the information the user asked for, "
            f"respond with 'done FINDINGS: <summary of findings>'. "
            f"Otherwise, output your actions (up to 5 per step):"
        )

        # Inspect loop — collect inspect results first, then get actions
        inspect_context = ""
        for _ in range(self.MAX_INSPECTS_PER_STEP):
            full_message = user_message
            if inspect_context:
                full_message += f"\n\n{inspect_context}\n\nNow output your actions:"

            response_text, usage = await self._call_llm(full_message, img_b64)
            self.token_usage += usage

            # Extract plan from first response
            if observation.step == 0 and self._plan is None:
                plan_lines = []
                for line in response_text.strip().split("\n"):
                    if line.strip().lower().startswith("plan"):
                        plan_lines.append(line.strip())
                    elif plan_lines and not any(
                        line.strip().lower().startswith(w) for w in
                        ["click", "type", "select", "scroll", "inspect", "done", "wait"]
                    ):
                        plan_lines.append(line.strip())
                    else:
                        if plan_lines:
                            break
                if plan_lines:
                    self._plan = "\n".join(plan_lines)

            actions, inspects = _parse_response(response_text, elements)

            if inspects:
                for idx in inspects:
                    el = next((e for e in elements if e.index == idx), None)
                    if el:
                        result = await inspect_element(page, el.selector)
                        inspect_context += f"\n[Inspected element {idx}]\n{result}"
                        self._history.append(f"inspect {idx}")
                if not actions:
                    continue  # Only inspects, no actions — re-prompt

            if actions:
                # Record action summaries in history
                for a in actions:
                    if a.type == ActionType.DONE:
                        self._history.append("done")
                    elif a.type == ActionType.CLICK:
                        self._history.append(f"click {a.metadata.get('element', '?')}")
                    elif a.type == ActionType.TYPE:
                        self._history.append(f"type {a.metadata.get('element', '?')} {a.text}")
                    elif a.type == ActionType.SCROLL:
                        self._history.append(f"scroll {a.direction}")
                return actions

        return [Action(type=ActionType.WAIT, metadata={"reason": "max inspects reached"})]

    async def _call_llm(self, text: str, img_b64: str) -> tuple[str, TokenUsage]:
        if self.provider == "gemini":
            return await self._call_gemini(text, img_b64)
        elif self.provider == "anthropic":
            return await self._call_anthropic(text, img_b64)
        else:
            return await self._call_openai(text, img_b64)

    async def _call_gemini(self, text: str, img_b64: str) -> tuple[str, TokenUsage]:
        import google.genai as genai

        client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY", ""))
        response = client.models.generate_content(
            model=self.model,
            contents=[
                {
                    "role": "user",
                    "parts": [
                        {"text": SYSTEM_PROMPT + "\n\n" + text},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ],
                }
            ],
        )
        usage = TokenUsage(
            input_tokens=getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
            output_tokens=getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
        )
        return response.text or "wait", usage

    async def _call_openai(self, text: str, img_b64: str) -> tuple[str, TokenUsage]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI()
        response = await client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                },
            ],
            temperature=0,
            max_tokens=300,
        )
        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        return response.choices[0].message.content or "done", usage

    async def _call_anthropic(self, text: str, img_b64: str) -> tuple[str, TokenUsage]:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic()
        response = await client.messages.create(
            model=self.model,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                        {"type": "text", "text": text},
                    ],
                }
            ],
            temperature=0,
            max_tokens=300,
        )
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return response.content[0].text if response.content else "done", usage

    def reset(self) -> None:
        super().reset()
        self._history = []
        self._last_error = None
        self._plan = None
        self._last_url = None
        self._stagnant_count = 0
