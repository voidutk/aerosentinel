"""Screenshot every view of the Fleet Control Room (desktop and phone) and record a replay GIF.

Starts ``streamlit run app/dashboard.py`` on a free port (or uses ``--url``), then with
headless Chromium (Playwright) writes ``reports/figures/dashboard/<view>_<device>.png`` and,
with ``--gif`` and ffmpeg on PATH, ``reports/figures/dashboard/replay.gif``.

Usage::

    uv run python scripts/screenshot_dashboard.py [--gif] [--url http://localhost:8501]
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "dashboard"
DEVICES = {"desktop": (1440, 900), "phone": (390, 844)}
VIEWS = {
    "fleet": "?view=fleet&t=60&alpha=0.10",
    "engine": "?view=engine&engine=DS02-11&cycle=52&alpha=0.10",
    "costs": "?view=policy&alpha=0.10",
    "method": "?view=method",
}
CHARTS = {"fleet": 0, "engine": 3, "costs": 1, "method": 0}


def free_port() -> int:
    """An unused local TCP port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_http(url: str, timeout: float = 60.0) -> None:
    """Block until ``url`` answers."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(url)


def settle(page: Page, n_charts: int) -> None:
    """Wait for the masthead, the view's Plotly charts and the fonts, then for reruns."""
    page.wait_for_selector(".as-mast", timeout=60_000)
    if n_charts:
        page.wait_for_function(
            f"document.querySelectorAll('.js-plotly-plot .main-svg').length >= {n_charts}",
            timeout=60_000,
        )
    page.evaluate("document.fonts.ready")
    page.wait_for_function(
        "!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60_000
    )
    page.wait_for_timeout(800)


def full_height(page: Page, width: int, height: int, n_charts: int) -> None:
    """Grow the viewport to the app's content height.

    Streamlit scrolls inside its own container, so ``full_page=True`` captures only the
    first screen; a viewport as tall as the content captures everything.
    """
    content = page.evaluate(
        "Math.max(...[...document.querySelectorAll('*')]"
        ".filter(e => ['auto', 'scroll'].includes(getComputedStyle(e).overflowY))"
        ".map(e => e.scrollHeight), document.body.scrollHeight)"
    )
    page.set_viewport_size({"width": width, "height": max(height, int(content) + 40)})
    settle(page, n_charts)


def shoot(base: str) -> list[Path]:
    """Every view on every device, full page."""
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for device, (w, h) in DEVICES.items():
            ctx = browser.new_context(
                viewport={"width": w, "height": h},
                device_scale_factor=1 if device == "desktop" else 2,
                is_mobile=device == "phone",
                has_touch=device == "phone",
                reduced_motion="reduce",
            )
            page = ctx.new_page()
            for view, query in VIEWS.items():
                page.goto(base + query)
                settle(page, CHARTS[view])
                path = OUT / f"{view}_{device}.png"
                full_height(page, w, h, CHARTS[view])
                page.screenshot(path=str(path))
                page.set_viewport_size({"width": w, "height": h})
                paths.append(path)
                print(f"{path.relative_to(ROOT)}", flush=True)
            ctx.close()
        browser.close()
    return paths


def replay_gif(base: str, seconds: float = 14.0) -> Path:
    """Record the Engine view's autoplay and convert it to a palette GIF with ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not on PATH")
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        size = {"width": 1100, "height": 820}
        ctx = browser.new_context(viewport=size, record_video_dir=tmp, record_video_size=size)
        page = ctx.new_page()
        page.goto(base + "?view=engine&engine=DS02-11&cycle=6&alpha=0.10")
        settle(page, 3)
        page.get_by_role("button", name="Play").click()
        page.mouse.move(5, 5)  # no hover tooltip in the recording
        page.wait_for_timeout(int(seconds * 1000))
        video = page.video
        ctx.close()
        browser.close()
        assert video is not None
        src = Path(video.path())
        gif = OUT / "replay.gif"
        vf = (
            "fps=5,scale=720:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=48:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", str(src), "-vf", vf,
             str(gif)],
            check=True,
        )  # fmt: skip
    print(f"{gif.relative_to(ROOT)} ({gif.stat().st_size / 1e6:.1f} MB)")
    return gif


def main() -> int:
    """Start the app if needed, then screenshot (and optionally record)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", help="use a running app instead of starting one")
    ap.add_argument("--gif", action="store_true", help="also record reports/.../replay.gif")
    ap.add_argument("--gif-only", action="store_true", help="record the GIF, skip screenshots")
    args = ap.parse_args()
    proc = None
    base = args.url
    if base is None:
        port = free_port()
        cmd = [sys.executable, "-m", "streamlit", "run", "app/dashboard.py",
               f"--server.port={port}", "--server.headless=true"]  # fmt: skip
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}/"
    try:
        wait_http(base.rstrip("/") + "/_stcore/health")
        if not args.gif_only:
            shoot(base)
        if args.gif or args.gif_only:
            replay_gif(base)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
