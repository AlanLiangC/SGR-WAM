"""Browser contract for the independent policy. Mock API responses stay in this local page."""

import sys

from playwright.sync_api import sync_playwright


def check(page, url):
    # Use a page-local synthetic event stream. Do not create jobs on the running server.
    def catalog(route):
        reply = route.fetch()
        data = reply.json()
        assert set(["sgr_bc", "sgr_general", "sgr_general_first"]) <= set(
            data["builtins"]
        )
        data["benchmarks"]["RoboDojo"]["tasks"]["push_T"][:0] = [
            "sgr_general",
            "sgr_general_first",
            "sgr_bc",
        ]
        route.fulfill(response=reply, json=data)

    page.route("**/api/catalog", catalog)
    page.route("**/api/jobs", lambda route: route.fulfill(json=[]))
    page.goto(url)
    page.wait_for_function("typeof catalog!=='undefined' && catalog?.benchmarks")
    page.evaluate("""() => {
       const info = {episode:1,scores:[0.2,0.4,0.7,0.1],selected:2,horizon:24,execute:6};
       const sample = {policy:'sgr_general', weights:{mode:'joint',step:3,objective:'native',decision:'rank',taskSplit:'held_out'},
           decisions:Array.from({length:24},(_,i)=>({...info, step:i*6}))};
       decisions(sample,1);
    }""")
    assert page.locator("#decisions .wam-step").count() == 24
    assert (
        page.locator("#decisions .wam-scores .selected").first.inner_text()
        == "3 · 70.0%"
    )
    assert "整任务留出" in page.locator("#decisions").inner_text()
    assert not page.evaluate(
        "/NaN|undefined/.test(document.querySelector('#decisions').innerText)"
    )
    for width in (1440, 950, 820, 390, 320):
        page.set_viewport_size({"width": width, "height": 960})
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width
        assert page.evaluate(
            "Array.from(document.querySelectorAll('.wam-step')).every(b => b.scrollWidth <= b.clientWidth+1)"
        ), width
    print(
        "Multi-task console rendered all candidate scores at desktop and mobile widths."
    )


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        check(page, sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860/")
        assert not errors, errors
        browser.close()
