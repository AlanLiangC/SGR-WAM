"""Check a completed SGR-WAM video and time-linked decision rows on a running console."""

import argparse
import os

from playwright.sync_api import sync_playwright


def check(url, fps=25):
    with sync_playwright() as engine:
        browser = engine.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_PATH"),
            args=["--no-sandbox", "--disable-gpu"],
        )
        for width in (1440, 390):
            page = browser.new_page(viewport={"width": width, "height": 900})
            errors = []
            page.on("pageerror", lambda e, sink=errors: sink.append(str(e)))
            page.goto(url)
            page.wait_for_selector(".wam-step[aria-current]", timeout=20000)
            assert page.locator(".wam-step").count() > 3
            btn = page.locator(".wam-step").nth(3)
            step = btn.get_attribute("data-step")
            btn.click()
            page.wait_for_selector(
                f".wam-step[aria-current][data-step='{step}']", timeout=5000
            )
            assert (
                abs(
                    page.locator("#video").evaluate("el=>el.currentTime")
                    - (int(step) + 0.5) / fps
                )
                < 0.04
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            )
            assert not errors, errors
            print(width, page.locator(".wam-step").count(), "updates, step", step)
            page.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument(
        "--fps",
        type=int,
        choices=(25, 50),
        default=25,
        help="Commands per video second, 50 for RoboTwin",
    )
    options = parser.parse_args()
    check(options.url, options.fps)
