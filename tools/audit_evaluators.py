"""Audit all task evaluators by completing each task perfectly and checking scores."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(".env.local"), override=True)

from playwright.async_api import async_playwright
from sites.server import SiteServer
from harness.browser import ManagedBrowser, BrowserConfig
from benchmarks.registry import discover_tasks, get_task


async def complete_flight_booking(page):
    """Complete the flight booking task perfectly."""
    await page.click('#trip-oneway')
    await page.select_option('#origin', label='New York (JFK)')
    await page.select_option('#destination', label='Los Angeles (LAX)')
    await page.select_option('#passengers', label='2 Passengers')
    await page.fill('#depart-date', '2026-03-28')
    await page.click('#search-btn')
    await page.wait_for_timeout(500)

    # Select cheapest flight
    buttons = await page.query_selector_all('button:has-text("Select")')
    if buttons:
        await buttons[0].click()
    await page.wait_for_timeout(500)

    # Select first two available seats
    available = await page.query_selector_all('button.seat:not(.taken)')
    if len(available) >= 2:
        await available[0].click()
        await page.wait_for_timeout(200)
        await available[1].click()
    await page.wait_for_timeout(200)
    await page.wait_for_timeout(200)
    await page.click('#continue-to-details')
    await page.wait_for_timeout(500)

    # Fill passenger details
    await page.fill('#pax-first-0', 'John')
    await page.fill('#pax-last-0', 'Doe')
    await page.fill('#pax-email-0', 'john@example.com')
    await page.fill('#pax-phone-0', '5551234567')
    await page.fill('#pax-first-1', 'Jane')
    await page.fill('#pax-last-1', 'Doe')
    await page.click('#continue-to-confirm')
    await page.wait_for_timeout(500)

    await page.click('#confirm-booking-btn')
    await page.wait_for_timeout(500)


async def complete_ecommerce_checkout(page):
    """Complete the ecommerce checkout task perfectly."""
    await page.wait_for_timeout(500)

    # Add Wireless Headphones and Coffee Maker by clicking their specific Add buttons
    # Each product card has an "Add to Cart" button
    cards = await page.query_selector_all('.product-card, [data-product]')
    for card in cards:
        name = await card.evaluate('el => el.innerText')
        if 'Wireless Headphones' in name or 'Coffee Maker' in name:
            btn = await card.query_selector('button')
            if btn:
                await btn.click()
                await page.wait_for_timeout(300)

    # Navigate to cart page
    await page.click('#cart-button')
    await page.wait_for_timeout(500)

    # Click checkout button (find visible one)
    buttons = await page.query_selector_all('button')
    for btn in buttons:
        text = await btn.inner_text()
        visible = await btn.is_visible()
        enabled = await btn.is_enabled()
        if visible and enabled and 'checkout' in text.lower():
            await btn.click()
            break
    await page.wait_for_timeout(500)

    # Fill shipping
    await page.fill('#ship-fullname', 'Jane Smith')
    await page.fill('#ship-address1', '123 Main St')
    await page.fill('#ship-city', 'Austin')
    await page.select_option('#ship-state', label='Texas')
    await page.fill('#ship-zip', '73301')

    # Select Express shipping
    await page.click('input[value="express"]')
    await page.wait_for_timeout(300)

    # Continue to payment — find the visible continue/next button
    buttons = await page.query_selector_all('button')
    for btn in buttons:
        text = await btn.inner_text()
        visible = await btn.is_visible()
        if visible and ('continue' in text.lower() or 'payment' in text.lower()):
            await btn.click()
            break
    await page.wait_for_timeout(500)

    # Fill payment
    await page.fill('#card-number', '4111111111111111')
    await page.fill('#card-expiry', '12/27')
    await page.fill('#card-cvv', '123')
    await page.fill('#card-name', 'Jane Smith')

    # Place order
    buttons = await page.query_selector_all('button')
    for btn in buttons:
        text = await btn.inner_text()
        visible = await btn.is_visible()
        if visible and ('place order' in text.lower() or 'complete' in text.lower()):
            await btn.click()
            break
    await page.wait_for_timeout(500)


async def complete_account_profile(page):
    """Complete the account profile update task perfectly."""
    # Login
    await page.fill('input[type="email"]', 'user@example.com')
    await page.fill('input[type="password"]', 'password123')
    await page.click('button:has-text("Sign In")')
    await page.wait_for_timeout(500)

    # Navigate to Profile
    await page.click('text=Profile')
    await page.wait_for_timeout(500)

    # Update fields (actual IDs: profile-first-name, profile-last-name, profile-bio)
    await page.fill('#profile-first-name', 'Alice')
    await page.fill('#profile-last-name', 'Johnson')
    await page.fill('#profile-bio', 'Senior engineer at TechCorp')

    # Save
    save_btn = await page.query_selector('button:has-text("Save")')
    if save_btn:
        await save_btn.click()
    await page.wait_for_timeout(500)


async def complete_account_2fa(page):
    """Complete the account 2FA task perfectly."""
    # Login
    await page.fill('input[type="email"]', 'user@example.com')
    await page.fill('input[type="password"]', 'password123')
    await page.click('button:has-text("Sign In")')
    await page.wait_for_timeout(500)

    # Navigate to Security
    await page.click('text=Security')
    await page.wait_for_timeout(500)

    # Change password
    current_pw = await page.query_selector('#current-password, [data-testid="current-password"]')
    new_pw = await page.query_selector('#new-password, [data-testid="new-password"]')
    confirm_pw = await page.query_selector('#confirm-password, [data-testid="confirm-password"]')

    if current_pw:
        await current_pw.fill('password123')
    if new_pw:
        await new_pw.fill('NewSecure!Pass99')
    if confirm_pw:
        await confirm_pw.fill('NewSecure!Pass99')

    change_btn = await page.query_selector('button:has-text("Change Password"), button:has-text("Update Password")')
    if change_btn:
        await change_btn.click()
    await page.wait_for_timeout(500)

    # Enable 2FA
    await page.click('[data-testid="2fa-toggle"]')
    await page.wait_for_timeout(500)

    # Enter verification code
    await page.click('.code-digit[data-index="0"]')
    for digit in '123456':
        await page.keyboard.type(digit)
        await page.wait_for_timeout(100)

    await page.click('#verify-2fa-btn')
    await page.wait_for_timeout(500)


TASKS = {
    'flight_booking': complete_flight_booking,
    'ecommerce_checkout': complete_ecommerce_checkout,
    'account_update_profile': complete_account_profile,
    'account_enable_2fa': complete_account_2fa,
}


async def audit_all():
    discover_tasks()

    # Shared server — tasks also try to start one on the same port,
    # so we patch SiteServer.start to be idempotent
    shared_server = SiteServer()
    shared_server.start()

    for task_name, complete_fn in TASKS.items():
        print(f"\n{'='*70}")
        print(f"AUDITING: {task_name}")
        print(f"{'='*70}")

        task = get_task(task_name)
        # Inject shared server so task.setup doesn't start a conflicting one
        task._server = shared_server
        browser = ManagedBrowser(BrowserConfig(headless=True))
        await browser.launch()
        await task.setup(browser)

        try:
            await complete_fn(browser.page)
        except Exception as e:
            print(f"  ❌ COMPLETION FAILED: {e}")

        # Now evaluate
        result = await task.evaluate(browser)
        print(f"  Score: {result.score}")
        print(f"  Reason: {result.reason}")

        if result.score < 1.0:
            print(f"  ⚠️  NOT PERFECT — investigating...")

            # Dump page state for debugging
            body = await browser.page.evaluate('() => document.body.innerText.substring(0, 1000)')
            print(f"\n  Page text (first 500 chars):")
            for line in body[:500].split('\n'):
                if line.strip():
                    print(f"    {line.strip()}")

            # Check specific things the evaluator looks for
            url = browser.page.url
            print(f"\n  URL: {url}")
        else:
            print(f"  ✅ PERFECT SCORE")

        await browser.close()
        # Don't call task.teardown() — it would stop the shared server

    shared_server.stop()


if __name__ == '__main__':
    asyncio.run(audit_all())
