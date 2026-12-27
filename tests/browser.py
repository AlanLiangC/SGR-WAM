"""Playwright smoke test for published and offline comparison pages."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
outline = ROOT / "runs/screens"
outline.mkdir(parents=True, exist_ok=True)


def check_replay(page, url, full):
    page.set_viewport_size({"width": 1400, "height": 1000})
    page.goto(url)
    transfer = page.evaluate("DATA.transfer")
    timing = page.evaluate("DATA.refresh")
    name = "timing" if timing else "transfer" if transfer else "replay"
    ready = "videos.every((v,i)=>v.readyState>=2 && !v.seeking && v.currentSrc.endsWith(clip(chosen,i).stem+'.mp4') && Math.round(v.duration*25)===clip(chosen,i).steps)"
    page.wait_for_function(ready)
    page.screenshot(path=str(outline / f"{name}.png"), full_page=True)
    page.click("#inputs summary")
    page.locator("#crops").scroll_into_view_if_needed()
    page.wait_for_function(
        "Array.from(document.querySelectorAll('#crops img')).every(el=>el.naturalWidth===128)"
    )
    page.locator("#crops button").last.click()
    page.wait_for_function(ready + "&&frame===chosen.world.events.at(-1).step")
    page.click("#inputs summary")
    if transfer and page.locator("#query").is_visible():
        page.click("#query")
        page.wait_for_function(ready + "&&frame===chosen.open.motion.new_query")
    if timing:
        assert page.locator("#second").is_hidden()
        assert page.evaluate("chosen.world.events[0].discarded > 0")
    else:
        page.click("#second")
        page.wait_for_function(ready + "&&frame===chosen.world.events[1].step")
    page.click("#first")
    page.wait_for_function(ready + "&&frame===chosen.world.events[0].step")
    if timing:
        assert "丢弃" in page.locator("#scoreB").inner_text()
    page.click("#plus")
    page.wait_for_function(ready + "&&frame===chosen.world.events[0].step+1")
    page.click("#minus")
    page.click("#play")
    page.wait_for_function("playing&&frame>=chosen.world.events[0].step+5")
    page.click("#play")
    page.wait_for_function("!playing&&videos.every(v=>v.paused)")
    page.click("#home")
    page.wait_for_function(ready + "&&frame===0")
    page.select_option("#speed", "0.5")
    page.wait_for_function("videos.every(v=>v.playbackRate===.5)")
    page.locator("#progress").focus()
    page.keyboard.press("End")
    page.wait_for_function(ready + "&&frame===last")
    count = 0
    for mode in ["natural"] if transfer else ["none", "shallow"]:
        if not transfer:
            page.locator(f"[data-fault={mode}]").click()
        page.select_option("#filter", "all")
        n = page.locator("#case option").count()
        for j in range(n) if full else {0, n - 1}:
            page.select_option("#case", str(j))
            page.wait_for_function(ready)
            assert not page.evaluate("/NaN|undefined/.test(document.body.innerText)")
            count += 1
        for f in page.locator("#filter option").evaluate_all(
            "els=>els.map(o=>o.value)"
        ):
            page.select_option("#filter", f)
            page.wait_for_function(ready)
    page.select_option("#filter", "all")
    page.wait_for_function(ready)
    for width in (320, 390, 710, 740, 920, 1024, 1440):
        page.set_viewport_size({"width": width, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width
        if width == 390:
            page.screenshot(path=str(outline / f"{name}_mobile.png"), full_page=True)
    print("passed", url, count, "video pairs", flush=True)


def check_cues(page, url):
    page.set_viewport_size({"width": 1340, "height": 950})
    page.goto(url)
    buttons = page.locator("#grid button")
    assert buttons.count() == 20
    for key in ("large", "strip"):
        page.click("#" + key)
        for i in range(20):
            buttons.nth(i).click()
            page.wait_for_function(
                "Array.from(document.images).every(e=>e.complete&&e.naturalWidth===128)"
            )
            assert not page.evaluate("/NaN|undefined/.test(document.body.innerText)")
            assert buttons.nth(i).get_attribute("aria-pressed") == "true"
    page.click("#zoom")
    page.locator("#step").focus()
    page.keyboard.press("End")
    assert page.locator("#k").inner_text() == "24 / 24"
    page.screenshot(path=str(outline / "cues.png"), full_page=True)
    for width in (320, 390, 600, 760, 920, 1040, 1440):
        page.set_viewport_size({"width": width, "height": 880})
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width
        if width == 390:
            page.screenshot(path=str(outline / "cues_mobile.png"), full_page=True)
    print("passed", url, "40 paired inputs", flush=True)


def check_console(page, url, published):
    page.goto("about:blank")
    page.goto(url)
    page.wait_for_function(
        "document.querySelector('#decisions [data-step]') && document.querySelector('video').readyState>=2"
    )
    if published:
        page.wait_for_function("document.querySelector('#hint a[href*=sgr-review]')")
    assert not page.evaluate(
        "/NaN|undefined/.test(document.getElementById('decisions').innerText)"
    )
    page.set_viewport_size({"width": 1400, "height": 960})
    page.screenshot(path=str(outline / "console.png"), full_page=True)
    for i in range(page.locator("#decisions button").count()):
        button = page.locator("#decisions button").nth(i)
        t = (int(button.get_attribute("data-step")) + 0.5) / 25
        button.click()
        page.wait_for_function(
            "t=>video.paused&&!video.seeking&&Math.abs(video.currentTime-t)<.02", arg=t
        )
    for width in (320, 390, 740, 920, 1440):
        page.set_viewport_size({"width": width, "height": 960})
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width
        if width == 390:
            page.screenshot(path=str(outline / "console_mobile.png"), full_page=True)
    page.click("#policy")
    for key in (
        "sgr",
        "sgr_open",
        "sgr_miss",
        "sgr_miss_open",
        "sgr_probe",
        "sgr_probe_miss",
        "sgr_fastwam",
        "sgr_fastwam_open",
        "sgr_fastwam_refresh",
    ):
        assert page.locator(f'[data-k="{key}"]').count() == 1, key
    print("passed", url, "console", flush=True)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_default_timeout(14000)
        for url in sys.argv[1:]:
            if url.startswith("--"):
                continue
            if "/#" in url:
                check_console(page, url, "--pending" not in sys.argv)
            elif "cues.html" in url:
                check_cues(page, url if "://" in url else Path(url).resolve().as_uri())
            else:
                check_replay(
                    page,
                    url if "://" in url else Path(url).resolve().as_uri(),
                    "--full" in sys.argv,
                )
        if errors:
            raise AssertionError(errors)
        browser.close()
