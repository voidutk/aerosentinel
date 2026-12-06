"""End-to-end regression test for the landing page's pinned exploded engine (Playwright).

Builds nothing: it serves the built site (``site/dist``, from ``cd site && npm run build``) and
scrolls headless Chromium through the four steps at desktop and phone sizes. It reads the scene
through the page's test hook ``window.__engineState`` and checks that:

- the page raises no JavaScript errors (a mount-time error once left the engine assembled);
- the six components separate along the engine axis between step 01 and step 04, in axial order,
  and on wide screens the drawing stays clear of the step text;
- every sensor label is shown at steps 02-04, at its station, inside the frame, and clear of the
  nav, the step counter, the step text and the giant word;
- under reduced motion the engine is drawn once, exploded, at a readable size;
- wheel scrolling runs through the pin to step 04 and out, with no stall.

Marked slow (needs Chromium). Run it with ``uv run pytest -q -m slow tests/test_site_engine.py``.
It skips when ``site/dist`` or Playwright is missing, and when Chromium can't start outside CI
(on CI a launch failure fails the test). It imports nothing from the project, so the Pages
workflow runs it with plain ``pip install pytest playwright`` and ``--noconftest``.
"""

from __future__ import annotations

import functools
import http.server
import os
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "site" / "dist"
BASE = "aerosentinel"  # vite.config.ts `base`
AXIAL_ORDER = ["fan", "lpc", "hpc", "combustor", "hpt", "lpt"]
N_LABELS = 7
PIN_VIEWPORTS = 3.2  # main.ts: the engine pin lasts 3.2 viewport heights
VIEWPORTS = {"desktop": (1440, 900), "laptop": (1280, 720), "phone": (390, 844)}
# Axial spread lpt.x - fan.x (scene units) that counts as visibly exploded; assembled it is 0.
MIN_SPREAD = {"desktop": 3.0, "laptop": 3.0, "phone": 1.8}
BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]

Box = dict[str, float]


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@pytest.fixture(scope="module")
def site_url() -> Iterator[str]:
    """Serve site/dist under /aerosentinel/ on a free local port."""
    if not (DIST / "index.html").exists():
        pytest.skip("site/dist missing: run (cd site && npm run build)")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / BASE).symlink_to(DIST, target_is_directory=True)
        handler = functools.partial(_Quiet, directory=tmp)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/{BASE}/"
        finally:
            server.shutdown()


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    """Headless Chromium with software WebGL (as on CI runners)."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch(args=BROWSER_ARGS)
        except Exception as exc:  # missing browser or system libraries
            if os.environ.get("CI"):
                raise
            pytest.skip(f"Chromium did not start: {exc}")
        yield b
        b.close()


def overlaps(a: Box, b: Box) -> bool:
    return a["l"] < b["r"] and a["r"] > b["l"] and a["t"] < b["b"] and a["b"] > b["t"]


def open_engine(browser: Any, url: str, w: int, h: int) -> tuple[Any, list[str], float]:
    """A page scrolled to the engine section with the scene mounted; returns its top y."""
    page = browser.new_page(viewport={"width": w, "height": h})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="networkidle")
    top = float(
        page.evaluate("document.querySelector('.engine').getBoundingClientRect().top + scrollY")
    )
    page.evaluate(f"window.scrollTo(0, {top - h})")
    page.wait_for_function("window.__engineState && window.__engineState.mounted", timeout=20_000)
    return page, errors, top


def state_at_step(page: Any, top: float, h: int, k: int) -> dict[str, Any]:
    """Jump to the middle of step k (0-based) and return the settled scene state."""
    y = top + PIN_VIEWPORTS * h * (k + 0.55) / 4
    page.evaluate(f"window.scrollTo(0, {y})")
    page.wait_for_function(f"window.__engineState.step === {k + 1}", timeout=10_000)
    page.wait_for_timeout(700)  # let Lenis and the step transitions settle
    return dict(page.evaluate("window.__engineState"))


@pytest.mark.parametrize("device", list(VIEWPORTS))
def test_engine_explodes_and_labels_show(browser: Any, site_url: str, device: str) -> None:
    w, h = VIEWPORTS[device]
    page, errors, top = open_engine(browser, site_url, w, h)
    states = [state_at_step(page, top, h, k) for k in range(4)]
    visible_dom = []
    for k in range(1, 4):
        state_at_step(page, top, h, k)
        visible_dom.append(
            page.evaluate(
                "[...document.querySelectorAll('.slabel')]"
                ".filter(e => +getComputedStyle(e).opacity > 0.9).length"
            )
        )
    page.close()

    assert errors == [], f"page errors: {errors}"
    assert [s["step"] for s in states] == [1, 2, 3, 4]

    # The components separate along the axis: assembled at step 01, apart at 02-04.
    first, last = states[0]["groups"], states[3]["groups"]
    assert first != last
    spread = [s["groups"]["lpt"][0] - s["groups"]["fan"][0] for s in states]
    assert spread[0] < 0.5, f"step 01 should be (nearly) assembled, spread {spread[0]:.2f}"
    for k in (1, 2, 3):
        assert spread[k] > MIN_SPREAD[device], f"step 0{k + 1} spread {spread[k]:.2f}"
        xs = [states[k]["groups"][name][0] for name in AXIAL_ORDER]
        assert xs == sorted(xs), f"step 0{k + 1}: parts out of axial order {xs}"
    for name in AXIAL_ORDER:
        moved = abs(last[name][0] - first[name][0])
        assert moved > 0.05, f"{name} did not move along the axis ({moved:.3f})"

    # The drawing itself stays clear of the step text (a column on the right on wide screens).
    if device != "phone":
        for k, s in enumerate(states):
            for z in s["steps"]:
                msg = f"step 0{k + 1}: engine {s['engine']} under the step text {z}"
                assert not overlaps(s["engine"], z), msg

    # Labels: all shown at steps 02-04, at their stations, in the frame, off the text.
    for k in (1, 2, 3):
        s = states[k]
        labels = s["labels"]
        assert len(labels) == N_LABELS
        hidden = [lab["codes"] for lab in labels if not lab["shown"]]
        assert hidden == [], f"step 0{k + 1}: hidden labels {hidden}"
        for lab in labels:
            ax, ay = lab["anchor"]
            box, lead = lab["box"], lab["lead"]
            assert lab["opacity"] > 0.99, lab
            assert box["l"] >= 0 and box["r"] <= w and box["t"] >= 0 and box["b"] <= h, lab
            assert abs((lead["l"] + lead["r"]) / 2 - ax) < 1.0, f"leader off its station: {lab}"
            assert lead["t"] - 6 <= ay <= lead["b"] + 6, f"leader doesn't reach its station: {lab}"
            for z in s["zones"]:
                assert not overlaps(box, z), f"step 0{k + 1}: {lab['codes']} overlaps {z}"
    assert visible_dom == [N_LABELS] * 3, f"labels visible in the DOM at steps 02-04: {visible_dom}"


def test_reduced_motion_draws_the_exploded_engine(browser: Any, site_url: str) -> None:
    """Under reduced motion the engine is drawn once, exploded and at a readable size."""
    w, h = VIEWPORTS["desktop"]
    ctx = browser.new_context(viewport={"width": w, "height": h}, reduced_motion="reduce")
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(site_url, wait_until="networkidle")
    page.evaluate("document.querySelector('.engine').scrollIntoView()")
    page.wait_for_function("window.__engineState && window.__engineState.mounted", timeout=20_000)
    page.wait_for_timeout(500)
    s = dict(page.evaluate("window.__engineState"))
    canvas_w = float(
        page.evaluate("document.querySelector('.engine__canvas').getBoundingClientRect().width")
    )
    ctx.close()

    assert errors == [], f"page errors: {errors}"
    assert s["explode"] > 0.9, s["explode"]
    spread = s["groups"]["lpt"][0] - s["groups"]["fan"][0]
    assert spread > MIN_SPREAD["desktop"], f"spread {spread:.2f}"
    drawn = s["engine"]["r"] - s["engine"]["l"]
    assert drawn > 0.3 * canvas_w, f"engine drawn {drawn:.0f} px wide in a {canvas_w:.0f} px canvas"


def test_wheel_scroll_runs_through_the_pin(browser: Any, site_url: str) -> None:
    """Wheel through the pin: progress never goes back, reaches step 04, and the pin releases."""
    w, h = VIEWPORTS["desktop"]
    page, errors, top = open_engine(browser, site_url, w, h)
    page.evaluate(f"window.scrollTo(0, {top - 40})")
    page.wait_for_timeout(800)
    page.mouse.move(w / 2, h / 2)
    progress: list[float] = []
    steps: list[int] = []
    total = (PIN_VIEWPORTS + 1.2) * h
    n = 60
    for _ in range(n):
        page.mouse.wheel(0, total / n)
        page.wait_for_timeout(90)
        s = page.evaluate("({p: window.__engineState.progress, s: window.__engineState.step})")
        progress.append(float(s["p"]))
        steps.append(int(s["s"]))
    page.wait_for_timeout(1500)
    end = float(page.evaluate("window.__engineState.progress"))
    after = float(page.evaluate("document.querySelector('.honest').getBoundingClientRect().top"))
    page.close()

    assert errors == [], f"page errors: {errors}"
    # Progress never goes back (beyond sub-pixel rounding of the smooth scroll, < 3 px).
    drops = [a - b for a, b in zip(progress, progress[1:], strict=False) if b < a]
    assert max(drops, default=0.0) < 1e-3, f"scroll went back by {max(drops):.4f}: {progress}"
    firsts = [steps.index(k) for k in (1, 2, 3, 4) if k in steps]
    assert len(firsts) == 4 and firsts == sorted(firsts) and steps[-1] == 4, steps
    assert end > 0.999, f"pin did not run to the end (progress {end:.3f})"
    assert after < h, "the pin did not release: the next section never came into view"
    # No stall: every quarter of the wheel sequence moves the pin forward, until it completes.
    for q in range(4):
        chunk = progress[q * n // 4 : (q + 1) * n // 4]
        assert chunk[-1] > chunk[0] or chunk[0] > 0.999, f"stalled in quarter {q + 1}: {chunk}"
