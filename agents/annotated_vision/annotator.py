"""Page annotator — screenshots the page and overlays numbered labels on interactive elements."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Page


@dataclass
class Element:
    index: int
    tag: str
    role: str
    text: str
    selector: str
    x: int
    y: int
    width: int
    height: int
    input_type: str = ""
    value: str = ""
    placeholder: str = ""
    is_visible: bool = True


async def get_interactive_elements(page: Page) -> list[Element]:
    """Extract all interactive elements from the page with their bounding boxes."""
    # Clear stale annotations from previous steps
    await page.evaluate("""() => {
        document.querySelectorAll('[data-agent-idx]').forEach(el => el.removeAttribute('data-agent-idx'));
    }""")

    elements_data = await page.evaluate("""() => {
        const interactiveSelectors = [
            'a[href]', 'button', 'input', 'select', 'textarea',
            '[role="button"]', '[role="link"]', '[role="checkbox"]',
            '[role="radio"]', '[role="tab"]', '[role="menuitem"]',
            '[onclick]',
            'label.toggle-switch', 'label[for]',
            '[aria-label*="close" i]', '[aria-label*="dismiss" i]',
            '[aria-label*="Close"]', '[title*="Close"]',
            '.close', '.modal-close', '.dialog-close',
            '[data-dismiss]', '[data-close]'
        ];
        const seen = new Set();
        const results = [];

        for (const sel of interactiveSelectors) {
            for (const el of document.querySelectorAll(sel)) {
                if (seen.has(el)) continue;
                seen.add(el);

                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.top < 0 || rect.left < 0) continue;
                if (rect.top > window.innerHeight || rect.left > window.innerWidth) continue;

                const style = getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;

                const ariaLabel = el.getAttribute('aria-label') || '';
                const text = (ariaLabel || el.textContent || '').trim().substring(0, 60);
                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || tag;

                // Skip empty elements with no text, aria-label, or useful role
                if (!text && !ariaLabel && tag !== 'input' && tag !== 'select' && tag !== 'textarea') continue;
                const inputType = el.getAttribute('type') || '';
                const value = el.value || '';
                const placeholder = el.getAttribute('placeholder') || '';
                const id = el.id ? '#' + el.id : '';
                const testId = el.getAttribute('data-testid');

                // Generate a unique selector — prefer ID, then data-testid,
                // then fall back to a unique data-agent-idx we set ourselves
                const idx = results.length;
                el.setAttribute('data-agent-idx', String(idx));

                // Build a unique selector — prefer ID, then data-testid (only if unique), then data-agent-idx
                let selector;
                if (id) {
                    selector = id;
                } else if (testId && document.querySelectorAll('[data-testid="' + testId + '"]').length === 1) {
                    selector = '[data-testid="' + testId + '"]';
                } else {
                    selector = '[data-agent-idx="' + idx + '"]';
                }

                results.push({
                    tag, role, text, selector, inputType, value, placeholder,
                    x: Math.round(rect.left),
                    y: Math.round(rect.top),
                    width: Math.round(rect.width),
                    height: Math.round(rect.height)
                });
            }
        }
        return results;
    }""")

    return [
        Element(
            index=i + 1,
            tag=e["tag"],
            role=e["role"],
            text=e["text"],
            selector=e["selector"],
            x=e["x"],
            y=e["y"],
            width=e["width"],
            height=e["height"],
            input_type=e.get("inputType", ""),
            value=e.get("value", ""),
            placeholder=e.get("placeholder", ""),
        )
        for i, e in enumerate(elements_data)
    ]


async def inspect_element(page: Page, selector: str) -> str:
    """Inspect an element — return its HTML context, like browser DevTools.

    Returns the element's:
    - Own outer HTML (trimmed)
    - Parent context (parent tag + its attributes)
    - Sibling elements (prev/next)
    - For <select>: all available <option> values
    - For <input>: type, constraints (min/max/pattern), current value
    - The enclosing <form> or container's key fields
    """
    result = await page.evaluate("""(selector) => {
        const el = document.querySelector(selector);
        if (!el) return { error: 'Element not found: ' + selector };

        const info = {};

        // Own HTML (truncated to keep prompt small)
        const outerHTML = el.outerHTML;
        info.html = outerHTML.length > 500 ? outerHTML.substring(0, 500) + '...' : outerHTML;
        info.tag = el.tagName.toLowerCase();
        info.id = el.id || null;
        info.type = el.getAttribute('type') || null;
        info.name = el.getAttribute('name') || null;
        info.value = el.value || null;

        // Input constraints
        if (el.tagName === 'INPUT') {
            info.min = el.getAttribute('min') || null;
            info.max = el.getAttribute('max') || null;
            info.pattern = el.getAttribute('pattern') || null;
            info.required = el.required || false;
            info.placeholder = el.getAttribute('placeholder') || null;
        }

        // Select options
        if (el.tagName === 'SELECT') {
            info.options = Array.from(el.options).map(o => ({
                value: o.value,
                text: o.textContent.trim(),
                selected: o.selected
            }));
        }

        // Parent context
        const parent = el.parentElement;
        if (parent) {
            info.parent = {
                tag: parent.tagName.toLowerCase(),
                id: parent.id || null,
                class: parent.className || null,
            };

            // Find associated label
            const label = parent.querySelector('label') ||
                          (el.id ? document.querySelector('label[for="' + el.id + '"]') : null);
            if (label) info.label = label.textContent.trim();
        }

        // Siblings (adjacent interactive elements for context)
        const siblings = [];
        let sib = el.previousElementSibling;
        if (sib) siblings.push({ position: 'before', tag: sib.tagName.toLowerCase(), text: (sib.textContent || '').trim().substring(0, 40) });
        sib = el.nextElementSibling;
        if (sib) siblings.push({ position: 'after', tag: sib.tagName.toLowerCase(), text: (sib.textContent || '').trim().substring(0, 40) });
        if (siblings.length) info.siblings = siblings;

        // Enclosing form context
        const form = el.closest('form, [data-form], .form-group, .form-section, .step-section');
        if (form && form !== el) {
            const formInputs = Array.from(form.querySelectorAll('input, select, textarea, button')).map(inp => {
                const lbl = inp.id ? document.querySelector('label[for="' + inp.id + '"]') : null;
                return {
                    tag: inp.tagName.toLowerCase(),
                    type: inp.getAttribute('type') || null,
                    id: inp.id || null,
                    label: lbl ? lbl.textContent.trim() : (inp.getAttribute('placeholder') || null),
                    value: inp.value || null
                };
            }).slice(0, 15);  // Limit to 15 fields
            info.formContext = {
                tag: form.tagName.toLowerCase(),
                id: form.id || null,
                fields: formInputs
            };
        }

        return info;
    }""", selector)

    return _format_inspect_result(result)


def _format_inspect_result(info: dict) -> str:
    """Format inspect result as a readable text block for the LLM."""
    if "error" in info:
        return f"Inspect error: {info['error']}"

    lines = ["=== INSPECT RESULT ==="]

    # Element info
    tag_line = f"<{info['tag']}"
    if info.get("id"):
        tag_line += f' id="{info["id"]}"'
    if info.get("type"):
        tag_line += f' type="{info["type"]}"'
    if info.get("name"):
        tag_line += f' name="{info["name"]}"'
    tag_line += ">"
    lines.append(f"Element: {tag_line}")

    if info.get("label"):
        lines.append(f"Label: {info['label']}")
    if info.get("value"):
        lines.append(f"Current value: {info['value']}")
    if info.get("placeholder"):
        lines.append(f"Placeholder: {info['placeholder']}")

    # Constraints
    constraints = []
    if info.get("min"):
        constraints.append(f"min={info['min']}")
    if info.get("max"):
        constraints.append(f"max={info['max']}")
    if info.get("pattern"):
        constraints.append(f"pattern={info['pattern']}")
    if info.get("required"):
        constraints.append("required")
    if constraints:
        lines.append(f"Constraints: {', '.join(constraints)}")

    # Select options
    if info.get("options"):
        lines.append("Options:")
        for opt in info["options"]:
            marker = " ✓" if opt["selected"] else ""
            lines.append(f"  - \"{opt['text']}\" (value={opt['value']}){marker}")

    # Parent
    if info.get("parent"):
        p = info["parent"]
        lines.append(f"Parent: <{p['tag']}> id={p.get('id')} class={p.get('class')}")

    # Siblings
    if info.get("siblings"):
        for sib in info["siblings"]:
            lines.append(f"Sibling ({sib['position']}): <{sib['tag']}> \"{sib['text']}\"")

    # Form context
    if info.get("formContext"):
        fc = info["formContext"]
        lines.append(f"Form: <{fc['tag']}> id={fc.get('id')}")
        lines.append("Form fields:")
        for f in fc["fields"]:
            label = f.get("label") or f.get("id") or "?"
            val = f"= \"{f['value']}\"" if f.get("value") else ""
            lines.append(f"  - {label} ({f['tag']} type={f.get('type')}) {val}")

    lines.append("=== END INSPECT ===")
    return "\n".join(lines)


async def annotate_screenshot(page: Page) -> tuple[bytes, list[Element]]:
    """Take a screenshot of the page and overlay numbered labels on interactive elements.

    Returns:
        (annotated_image_bytes, elements_list)
    """
    elements = await get_interactive_elements(page)
    screenshot_bytes = await page.screenshot()

    img = Image.open(io.BytesIO(screenshot_bytes))
    draw = ImageDraw.Draw(img, "RGBA")

    # Use a simple font — Pillow's default
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for el in elements:
        # Draw a semi-transparent highlight on the element
        draw.rectangle(
            [el.x, el.y, el.x + el.width, el.y + el.height],
            outline=(255, 0, 0, 180),
            width=2,
        )

        # Draw the number label
        label = str(el.index)
        bbox = font.getbbox(label)
        label_w = bbox[2] - bbox[0] + 6
        label_h = bbox[3] - bbox[1] + 4

        # Position label at top-left of element
        lx = max(0, el.x - 2)
        ly = max(0, el.y - label_h - 2)

        # Background pill
        draw.rectangle(
            [lx, ly, lx + label_w, ly + label_h],
            fill=(255, 0, 0, 220),
        )
        # Number text
        draw.text((lx + 3, ly + 1), label, fill=(255, 255, 255), font=font)

    # Convert to bytes
    output = io.BytesIO()
    img.save(output, format="PNG", optimize=True)
    return output.getvalue(), elements


def format_element_list(elements: list[Element]) -> str:
    """Format elements as a compact numbered list for the LLM prompt."""
    lines = []
    for el in elements:
        parts = [f"[{el.index}]"]

        if el.tag == "input":
            parts.append(f"<input type={el.input_type}>")
            if el.placeholder:
                parts.append(f'placeholder="{el.placeholder}"')
            if el.value:
                parts.append(f'value="{el.value[:30]}"')
        elif el.tag == "select":
            parts.append("<select>")
            if el.value:
                parts.append(f'current="{el.value[:30]}"')
        elif el.tag == "textarea":
            parts.append("<textarea>")
        else:
            parts.append(f"<{el.role}>")

        if el.text and el.tag not in ("input", "textarea"):
            parts.append(f'"{el.text[:50]}"')

        lines.append(" ".join(parts))

    return "\n".join(lines)
