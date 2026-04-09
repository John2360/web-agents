"""Benchmark tasks: Account management operations."""

from benchmarks.registry import BaseTask, TaskResult, register_task
from harness.browser import ManagedBrowser
from sites.server import SiteServer


@register_task
class AccountUpdateProfileTask(BaseTask):
    name = "account_update_profile"
    description = (
        "Log in with email 'user@example.com' and password 'password123'. "
        "Navigate to the Profile section. Change the first name to 'Alice', "
        "last name to 'Johnson', and bio to 'Senior engineer at TechCorp'. "
        "Save the changes."
    )
    start_url = ""
    max_steps = 25
    difficulty = "medium"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("account_mgmt")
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

        # Check if logged in
        logged_in = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('dashboard') || body.includes('profile') || body.includes('welcome');
        }""")

        if not logged_in:
            return TaskResult(score=0.0, reason="Did not log in")

        score += 0.3
        reasons.append("Logged in successfully")

        # Check if on profile page
        on_profile = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('first name') && body.includes('last name');
        }""")

        if on_profile:
            score += 0.1
            reasons.append("Navigated to profile")

        # Check if fields were updated
        field_checks = await browser.page.evaluate("""() => {
            const results = {};
            const firstName = document.querySelector('#profile-first-name, #first-name, [data-testid="profile-first-name"], [data-testid="first-name"]');
            const lastName = document.querySelector('#profile-last-name, #last-name, [data-testid="profile-last-name"], [data-testid="last-name"]');
            const bio = document.querySelector('#profile-bio, #bio, [data-testid="profile-bio"], [data-testid="bio"], textarea');
            results.firstName = firstName ? firstName.value : '';
            results.lastName = lastName ? lastName.value : '';
            results.bio = bio ? bio.value : '';
            return results;
        }""")

        if field_checks.get("firstName", "").lower() == "alice":
            score += 0.15
            reasons.append("First name updated to Alice")
        if field_checks.get("lastName", "").lower() == "johnson":
            score += 0.15
            reasons.append("Last name updated to Johnson")
        if "techcorp" in field_checks.get("bio", "").lower():
            score += 0.15
            reasons.append("Bio updated")

        # Check if changes were saved (look for success toast or saved state)
        saved = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('saved') || body.includes('success') || body.includes('updated');
        }""")

        if saved:
            score += 0.15
            reasons.append("Changes saved")

        return TaskResult(score=min(score, 1.0), reason="; ".join(reasons))


@register_task
class AccountSecurityTask(BaseTask):
    name = "account_enable_2fa"
    description = (
        "Log in with email 'user@example.com' and password 'password123'. "
        "Navigate to the Security section. Change the password to 'NewSecure!Pass99' "
        "(use 'password123' as current password). Then enable Two-Factor Authentication "
        "by toggling it on and entering the verification code '123456'."
    )
    start_url = ""
    max_steps = 30
    difficulty = "hard"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("account_mgmt")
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

        # Check if logged in
        logged_in = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('dashboard') || body.includes('security') || body.includes('welcome');
        }""")

        if not logged_in:
            return TaskResult(score=0.0, reason="Did not log in")

        score += 0.2
        reasons.append("Logged in")

        # Check if on security page
        on_security = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('password') && (body.includes('two-factor') || body.includes('2fa'));
        }""")

        if on_security:
            score += 0.1
            reasons.append("On security page")

        # Check if password was changed — the site sets a data attribute
        # and shows a toast (which may have disappeared by evaluation time)
        password_changed = await browser.page.evaluate("""() => {
            if (document.body.getAttribute('data-password-changed') === 'true') return true;
            const body = document.body.innerText.toLowerCase();
            return body.includes('password changed') || body.includes('password updated');
        }""")

        if password_changed:
            score += 0.3
            reasons.append("Password changed")

        # Check if 2FA is enabled
        twofa_enabled = await browser.page.evaluate("""() => {
            // Check the actual checkbox input, not the label wrapper
            const input = document.querySelector('#toggle-2fa, [data-testid="toggle-2fa-input"], [data-testid="2fa-toggle"] input[type="checkbox"]');
            if (input && input.checked) return true;
            // Fallback: check status text on the page
            const body = document.body.innerText.toLowerCase();
            return body.includes('status: enabled');
        }""")

        if twofa_enabled:
            score += 0.4
            reasons.append("2FA enabled")

        if not reasons:
            reasons.append("No progress made")

        return TaskResult(score=min(score, 1.0), reason="; ".join(reasons))


@register_task
class AccountNotificationsTask(BaseTask):
    name = "account_notifications"
    description = (
        "Log in with email 'user@example.com' and password 'password123'. "
        "Navigate to Notifications settings. Disable all marketing/promotional "
        "notifications (email marketing, push notifications for mentions) but keep "
        "all security-related notifications enabled. Save the preferences."
    )
    start_url = ""
    max_steps = 25
    difficulty = "medium"

    def __init__(self) -> None:
        self._server = SiteServer()

    def prepare(self) -> str:
        self._server.start()
        self.start_url = self._server.url_for("account_mgmt")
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

        logged_in = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('dashboard') || body.includes('notification') || body.includes('welcome');
        }""")

        if not logged_in:
            return TaskResult(score=0.0, reason="Did not log in")

        score += 0.25
        reasons.append("Logged in")

        # Check if on notifications page
        on_notifications = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('email notifications') && body.includes('push notifications');
        }""")

        if on_notifications:
            score += 0.15
            reasons.append("On notifications page")

            # Check toggle states
            toggle_states = await browser.page.evaluate("""() => {
                const toggles = document.querySelectorAll('input[type="checkbox"]');
                const states = {};
                toggles.forEach(t => {
                    const label = t.closest('.notification-item, .toggle-row, [data-notification]');
                    if (label) {
                        const text = label.innerText.toLowerCase();
                        states[text.substring(0, 40)] = t.checked;
                    }
                });
                return states;
            }""")

            if toggle_states:
                score += 0.3
                reasons.append(f"Modified notification toggles ({len(toggle_states)} found)")

        # Check if saved
        saved = await browser.page.evaluate("""() => {
            const body = document.body.innerText.toLowerCase();
            return body.includes('saved') || body.includes('success') || body.includes('preferences updated');
        }""")

        if saved:
            score += 0.3
            reasons.append("Preferences saved")

        return TaskResult(score=min(score, 1.0), reason="; ".join(reasons))
