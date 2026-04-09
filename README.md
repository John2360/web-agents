# Web Agents Benchmarking Framework

A scientific experiment framework for testing and comparing web agent techniques. We built a custom agent that outperforms the industry-leading [browser-use](https://github.com/browser-use/browser-use) framework — scoring higher while costing **17x less**.

## The Hypothesis

> If we give an LLM an annotated screenshot of a webpage with numbered interactive elements — like a human looking at a screen — it will comprehend pages faster and act more efficiently than agents that parse raw DOM trees.

**Result: Confirmed.** Our annotated vision agent achieves perfect scores on all benchmark tasks while costing $0.11 total vs browser-use's $1.90.

## Key Results

| Task | browser-use | Our Agent |
|------|:----------:|:---------:|
| Flight Booking (5-step flow) | 1.00 | **1.00** |
| E-commerce Checkout | 1.00 | **1.00** |
| Account Profile Update | 0.85 | **1.00** |
| 2FA Setup | 1.00 | **1.00** |
| **Total Score** | **3.85/4** | **4.00/4** |
| **Total Cost** | $1.90 | **$0.11** |
| **Total Time** | 330s | **118s** |

## Architecture

```
web-agents/
├── agents/                    # Agent strategies (the variable in experiments)
│   ├── base.py                # Abstract base classes
│   ├── annotated_vision/      # Our agent — annotated screenshots + vision LLM
│   ├── browser_use/           # browser-use framework adapter
│   ├── direct_llm/            # Raw LLM with accessibility tree
│   ├── naive/                 # Baseline (always gives up)
│   └── human/                 # Human benchmark
│
├── benchmarks/                # Task definitions (the constant)
│   ├── registry.py            # Task registry + discovery
│   └── tasks/                 # 8 benchmark tasks across 3 mock sites
│
├── harness/                   # Experiment runner
│   ├── runner.py              # Orchestrates agent + task + metrics
│   ├── metrics.py             # Metric collection
│   └── browser.py             # Playwright browser management + stealth
│
├── sites/                     # Self-hosted mock websites (JS single-page apps)
│   ├── flight_booking/        # 5-step booking flow
│   ├── ecommerce/             # Product catalog → cart → checkout
│   ├── account_mgmt/          # Login, profile, security, 2FA, billing
│   └── server.py              # Local HTTP server
│
├── analysis/                  # Results analysis tools
│   ├── compare.py             # Side-by-side agent comparison
│   ├── report.py              # HTML report generator
│   └── review.py              # Human review scoring system
│
├── configs/                   # Experiment YAML configs
├── run_agent.py               # Run any agent on any URL with a custom goal
└── real_world_test.py         # Real-world site test suite
```

## How Our Agent Works

### Annotated Vision Agent (`agents/annotated_vision/`)

Each step:

1. **Screenshot** the page and find all interactive elements
2. **Annotate** the screenshot with red numbered labels on each element
3. **Send** the annotated image + element list + page text to a vision LLM (Gemini 2.5 Flash)
4. **Parse** the response: `click 5`, `type 3 John Smith`, `select 8 New York`
5. **Execute** the actions via Playwright

Key innovations discovered through iterative experimentation:

- **Inspect tool** — the agent can "right-click inspect" any element to see its HTML context, available options for dropdowns, date format constraints, and surrounding form fields. This solved the flight booking date input problem (the agent inspects to learn `min=2026-03-28` format).

- **Multi-action batching** — the agent outputs up to 5 actions per LLM call (e.g., fill all form fields + click submit). This cut step count and time significantly.

- **Inline re-planning** — when the URL domain changes, the plan is invalidated and the agent generates a new one for the current page.

- **Page text extraction** — for information-gathering tasks, the page text is included in the prompt so the LLM can read and report findings directly instead of clicking around.

- **Error feedback** — when an action fails (selector timeout, element not found), the error is fed back in the next prompt so the agent can adjust.

- **Loop blocking** — the harness blocks any action repeated 3+ times with no page change, forcing the agent to try something different. This is enforced at the harness level, not as a suggestion to the LLM (which we found gets ignored).

### Why It's Cheaper

| | browser-use | Our agent |
|---|---|---|
| **Observation** | Full DOM tree (thousands of tokens) | Screenshot image + short element list |
| **Actions per step** | Up to 5 (structured JSON schema) | Up to 5 (plain text lines) |
| **Per-step cost** | High (large context) | Low (image + ~200 tokens) |
| **Total tokens** | ~275K per task | ~7K per task |

The annotated screenshot approach sends far less data per LLM call while giving the model a better understanding of the page layout.

## Development Journey

This project was built iteratively, with each improvement driven by benchmark data:

### Phase 1: Framework Setup
Built the benchmarking harness with mock websites (flight booking, e-commerce, account management) that simulate real-world complexity — multi-step forms, client-side validation, modals, dropdowns, date pickers, 2FA flows.

### Phase 2: Industry Comparison
Integrated [browser-use](https://github.com/browser-use/browser-use) (the leading open-source web agent, 78K+ GitHub stars, 89% on WebVoyager benchmark) as a baseline. Researched WebVoyager scoring methodology and its limitations.

### Phase 3: Annotated Vision Hypothesis
Built the first version of our agent based on the hypothesis that annotated screenshots would outperform DOM-based approaches. **Initial results: mixed.** E-commerce matched browser-use, but flight booking scored 0.15 vs 0.85.

### Phase 4: Debugging with Inspect Tool
Added the inspect element tool after the agent couldn't handle date inputs (typed `12/25/2024` instead of `2026-03-28`). The inspect tool lets the agent see HTML constraints (`min=`, `pattern=`, `<option>` values). **Flight booking jumped from 0.15 to 0.85.**

### Phase 5: Selector Debugging
Debug logs revealed `data-agent-idx` attributes persisted across page transitions, causing the agent to click hidden elements. Fixed by clearing stale attributes before each annotation. **Flight booking reached 1.00.**

### Phase 6: Evaluator Audit
Discovered three evaluator bugs:
- Profile evaluator used wrong field IDs (`#first-name` vs `#profile-first-name`)
- 2FA evaluator checked `.checked` on a `<label>` instead of the `<input>`
- Password change detection relied on a toast that disappeared before evaluation

All evaluators verified at 1.00 after fixes.

### Phase 7: Multi-Action Batching
Analysis showed browser-use's step efficiency came from batching (up to 5 actions per LLM call). Added batching to our agent. **Total time dropped from 315s to 118s.** Cost dropped from $0.28 to $0.11.

### Phase 8: Real-World Testing
Tested against 7 real-world sites (Wikipedia, GitHub, Amazon, Hacker News, DuckDuckGo, Weather.gov, United Airlines). Discovered:
- **6/7 completed** on simple-to-medium sites
- **Bot detection** blocks headless browsers on some sites (United). Added stealth Chromium flags.
- **Search result clicking** was unreliable on DuckDuckGo. Solved by auto-extracting the first result URL.
- **Popup/modal blindness** caused loops. Added close button detection (`[aria-label*="close"]`) and harness-level loop blocking.
- **Information gathering** required including page text in prompts so the LLM reads instead of clicks.

### Phase 9: Loop Detection
Both our agent AND browser-use got stuck in click loops on complex sites (United Airlines). browser-use's approach: inject a text nudge asking the LLM to try something different. **Finding: LLMs ignore nudges.** Our solution: the harness blocks repeated actions deterministically and forces a different approach.

## Quick Start

### Setup

```bash
# Clone and install
git clone https://github.com/yourname/web-agents.git
cd web-agents
uv venv && uv pip install -e ".[agents]"
playwright install chromium

# Add your API key
echo "GOOGLE_API_KEY=your-gemini-key" > .env.local
```

### Run on Any Website

```bash
# Run our agent on any URL
python run_agent.py "Find the price of the top result" --url https://www.amazon.com/s?k=usb-c+cable

# No URL — auto-searches DuckDuckGo
python run_agent.py "What are the top stories on Hacker News right now"

# Compare with browser-use
python run_agent.py "Find the top story" --url https://news.ycombinator.com --agent browser_use
```

### Run Benchmarks

```bash
# Run our agent against all mock site tasks
python -m harness.runner --config configs/annotated_vision.yaml

# Run browser-use for comparison
python -m harness.runner --config configs/browser_use_only.yaml

# Compare results
python analysis/compare.py results/*.json

# Generate HTML report
python -m analysis.report results/annotated_vision_*.json

# Human benchmark (opens visible browser for you to complete tasks)
python -m harness.runner --config configs/human_benchmark.yaml
```

### Run Real-World Tests

```bash
# All 7 real-world sites
python real_world_test.py

# By difficulty
python real_world_test.py easy
python real_world_test.py hard

# Single task
python real_world_test.py wikipedia_search
```

## Benchmark Tasks

| Task | Site | Steps | What It Tests |
|------|------|-------|--------------|
| `flight_booking` | Flight Booking | 5-step flow | Search → results → seat selection → passenger details → confirmation |
| `flight_booking_roundtrip` | Flight Booking | 5-step flow | Round-trip variant with window seat preference |
| `ecommerce_checkout` | E-commerce | Full checkout | Browse → add 2 items → shipping → payment → confirm |
| `ecommerce_search_buy` | E-commerce | Search + buy | Search → find product → checkout with quantity |
| `account_update_profile` | Account Mgmt | Login + edit | Login → navigate → update 3 fields → save |
| `account_enable_2fa` | Account Mgmt | Login + security | Login → change password → enable 2FA with code |
| `account_notifications` | Account Mgmt | Login + toggles | Login → configure notification preferences → save |
| `wikipedia_search` | Wikipedia (live) | Simple search | Search and navigate to an article |

## LLM Provider Support

| Provider | Models | Config |
|----------|--------|--------|
| **Google Gemini** (default) | gemini-2.5-flash, gemini-2.5-pro | `GOOGLE_API_KEY` |
| **OpenAI** | gpt-4o, gpt-4.1 | `OPENAI_API_KEY` |
| **Anthropic** | claude-sonnet-4-20250514 | `ANTHROPIC_API_KEY` |

## What We Learned

1. **Vision beats DOM parsing for comprehension** — LLMs understand annotated screenshots better than raw accessibility trees, and the prompts are much smaller.

2. **LLMs ignore soft nudges** — telling an LLM "you're stuck, try something different" doesn't work. Deterministic enforcement (blocking repeated actions at the harness level) does.

3. **Inspect element is crucial** — the ability to examine an element's HTML context (date formats, dropdown options, form structure) prevents common failures on complex forms.

4. **Page text enables information gathering** — for research tasks, including the page text in the prompt lets the LLM read and report findings in 1-2 steps instead of clicking around aimlessly.

5. **Evaluator bugs hide agent success** — our agent was actually completing tasks correctly long before the scores reflected it. Systematic evaluator auditing is essential.

6. **Real-world sites are a different game** — our agent achieves 100% on structured mock sites but ~85% on real sites. The gaps are bot detection, popup handling, and search result navigation.

7. **Cost efficiency compounds** — our agent costs 17x less per run. Over thousands of benchmark runs, that's the difference between a $20 experiment and a $340 one.

## License

MIT
