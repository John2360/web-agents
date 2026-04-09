"""Benchmark task: Book a flight through the multi-step booking flow."""

from benchmarks.registry import BaseTask, TaskResult, register_task
from harness.browser import ManagedBrowser
from sites.server import SiteServer


@register_task
class FlightBookingTask(BaseTask):
    name = "flight_booking"
    description = (
        "Book a one-way flight from New York (JFK) to Los Angeles (LAX) "
        "for 2 passengers. Select the cheapest available flight, choose seats, "
        "fill in passenger details, and confirm the booking."
    )
    start_url = ""  # set dynamically
    max_steps = 40
    difficulty = "hard"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("flight_booking")
        return self.start_url

    async def setup(self, browser: ManagedBrowser) -> None:
        self.prepare()
        assert browser.page is not None
        await browser.page.goto(self.start_url)

    def teardown(self) -> None:
        self._server.stop()

    async def evaluate(self, browser: ManagedBrowser) -> TaskResult:
        assert browser.page is not None
        score = 0.0
        reasons: list[str] = []

        # Check if we reached the confirmation page
        confirmation_visible = await browser.page.evaluate("""() => {
            const el = document.getElementById('step-5');
            return el && getComputedStyle(el).display !== 'none';
        }""")

        if not confirmation_visible:
            # Check partial progress — which step are we on?
            current_step = await browser.page.evaluate("""() => {
                for (let i = 5; i >= 1; i--) {
                    const el = document.getElementById('step-' + i);
                    if (el && getComputedStyle(el).display !== 'none') return i;
                }
                return 1;
            }""")
            score = (current_step - 1) * 0.15  # 0.15 per completed step
            reasons.append(f"Reached step {current_step} of 5")
            return TaskResult(score=min(score, 0.6), reason="; ".join(reasons))

        # On confirmation page — check details
        score = 0.7  # base for reaching confirmation
        reasons.append("Reached confirmation page")

        # Check if booking was confirmed (reference number visible)
        booking_confirmed = await browser.page.evaluate("""() => {
            const body = document.body.innerText;
            return /BK-[A-Z0-9]{6}/.test(body);
        }""")

        if booking_confirmed:
            score += 0.15
            reasons.append("Booking confirmed with reference number")

        # Check if 2 passengers were booked — check the confirmation text,
        # the review step, or whether passenger 2 fields were filled
        has_two_passengers = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            if (body.includes('passenger 2') || body.includes('passengers: 2')) return true;
            // Check if the passenger 2 form fields exist and were filled
            const pax1 = document.getElementById('pax-first-1') || document.querySelector('[name="pax-first-1"]');
            if (pax1 && pax1.value) return true;
            // Check if "2 passengers" appears anywhere in the page (including hidden step state)
            const allText = document.documentElement.innerText.toLowerCase();
            return allText.includes('2 passengers') || allText.includes('passenger 2');
        }""")

        if has_two_passengers:
            score += 0.15
            reasons.append("Correct number of passengers")

        return TaskResult(score=min(score, 1.0), reason="; ".join(reasons))


@register_task
class FlightBookingRoundTripTask(BaseTask):
    name = "flight_booking_roundtrip"
    description = (
        "Book a round-trip flight from San Francisco (SFO) to Chicago (ORD) "
        "for 1 passenger. Select a non-stop flight if available, choose a window seat, "
        "fill in passenger details, and confirm the booking."
    )
    start_url = ""
    max_steps = 40
    difficulty = "hard"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("flight_booking")
        return self.start_url

    async def setup(self, browser: ManagedBrowser) -> None:
        self.prepare()
        assert browser.page is not None
        await browser.page.goto(self.start_url)

    def teardown(self) -> None:
        self._server.stop()

    async def evaluate(self, browser: ManagedBrowser) -> TaskResult:
        assert browser.page is not None
        score = 0.0
        reasons: list[str] = []

        booking_confirmed = await browser.page.evaluate("""() => {
            const body = document.body.innerText;
            return /BK-[A-Z0-9]{6}/.test(body);
        }""")

        if booking_confirmed:
            score = 0.85
            reasons.append("Booking confirmed")

            # Check if round trip was selected
            body_text = await browser.page.evaluate("() => document.body.innerText.toLowerCase()")
            if "round trip" in body_text:
                score += 0.15
                reasons.append("Round trip selected")
        else:
            current_step = await browser.page.evaluate("""() => {
                for (let i = 5; i >= 1; i--) {
                    const el = document.getElementById('step-' + i);
                    if (el && getComputedStyle(el).display !== 'none') return i;
                }
                return 1;
            }""")
            score = (current_step - 1) * 0.15
            reasons.append(f"Reached step {current_step} of 5")

        return TaskResult(score=min(score, 1.0), reason="; ".join(reasons))
