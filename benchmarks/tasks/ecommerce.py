"""Benchmark task: Complete an e-commerce purchase through the checkout flow."""

from benchmarks.registry import BaseTask, TaskResult, register_task
from harness.browser import ManagedBrowser
from sites.server import SiteServer


@register_task
class EcommerceCheckoutTask(BaseTask):
    name = "ecommerce_checkout"
    description = (
        "Browse the store, add a 'Wireless Headphones' and a 'Coffee Maker' to the cart, "
        "proceed to checkout, fill in shipping details (use name 'Jane Smith', "
        "address '123 Main St', city 'Austin', state 'Texas', zip '73301'), "
        "select Express shipping, enter payment details (card 4111111111111111, "
        "exp 12/27, CVV 123), and complete the order."
    )
    start_url = ""
    max_steps = 50
    difficulty = "hard"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("ecommerce")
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

        # Check if order confirmation is visible
        order_confirmed = await browser.page.evaluate("""() => {
            const body = document.body.innerText;
            return /ORD-[A-Z0-9]{5}/.test(body);
        }""")

        if order_confirmed:
            score = 0.7
            reasons.append("Order confirmed")

            body_text = await browser.page.evaluate("() => document.body.innerText.toLowerCase()")

            # Check correct items were ordered
            if "headphones" in body_text:
                score += 0.1
                reasons.append("Headphones in order")
            if "coffee" in body_text:
                score += 0.1
                reasons.append("Coffee maker in order")
            if "express" in body_text:
                score += 0.1
                reasons.append("Express shipping selected")

        else:
            # Partial credit — check progress
            cart_count = await browser.page.evaluate("""() => {
                const badge = document.querySelector('[data-cart-count]');
                return badge ? parseInt(badge.textContent) || 0 : 0;
            }""")

            if cart_count >= 2:
                score += 0.2
                reasons.append(f"{cart_count} items in cart")
            elif cart_count == 1:
                score += 0.1
                reasons.append("1 item in cart")

            # Check if we're in checkout flow
            in_checkout = await browser.page.evaluate("""() => {
                const body = document.body.innerText.toLowerCase();
                return body.includes('shipping') || body.includes('payment') || body.includes('checkout');
            }""")

            if in_checkout:
                score += 0.2
                reasons.append("Reached checkout flow")

        if not reasons:
            reasons.append("Did not make progress on the task")

        return TaskResult(score=round(min(score, 1.0), 2), reason="; ".join(reasons))


@register_task
class EcommerceSearchAndBuyTask(BaseTask):
    name = "ecommerce_search_buy"
    description = (
        "Use the search bar to find 'laptop', add the laptop product to the cart with "
        "quantity 2, then complete checkout with Standard shipping. Use name 'Bob Wilson', "
        "address '456 Oak Ave', city 'Portland', state 'Oregon', zip '97201'. "
        "Card: 4242424242424242, exp 06/28, CVV 456."
    )
    start_url = ""
    max_steps = 45
    difficulty = "medium"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("ecommerce")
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

        order_confirmed = await browser.page.evaluate("""() => {
            const body = document.body.innerText;
            return /ORD-[A-Z0-9]{5}/.test(body);
        }""")

        if order_confirmed:
            score = 0.75
            reasons.append("Order confirmed")

            body_text = await browser.page.evaluate("() => document.body.innerText.toLowerCase()")
            if "laptop" in body_text:
                score += 0.15
                reasons.append("Laptop in order")
            if "standard" in body_text:
                score += 0.1
                reasons.append("Standard shipping selected")
        else:
            cart_count = await browser.page.evaluate("""() => {
                const badge = document.querySelector('[data-cart-count]');
                return badge ? parseInt(badge.textContent) || 0 : 0;
            }""")
            if cart_count > 0:
                score += 0.2
                reasons.append(f"{cart_count} items in cart")
            else:
                reasons.append("No items added to cart")

        return TaskResult(score=round(min(score, 1.0), 2), reason="; ".join(reasons))
