"""Screenshot every section of the landing page (3 viewports) and record a scroll GIF.

Serves the built site (``site/dist``, from ``npm run build``) with ``vite preview`` on a free
port, or uses ``--url``. With headless Chromium (Playwright) it writes
``reports/figures/site/<section>_<device>.png`` at 1440×900, 1280×720 and 390×844 (with
``?gl``, so the live WebGL scenes render even on this GPU-less software rasteriser),
reduced-motion shots of the hero and engine, and with ``--gif`` (ffmpeg on PATH)
``reports/figures/site/scroll.gif``.

Usage::

    (cd site && npm run build)
    uv run python scripts/screenshot_site.py [--gif] [--url http://localhost:4173/aerosentinel/]
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
OUT = ROOT / "reports" / "figures" / "site"
DEVICES = {"desktop": (1440, 900), "laptop": (1280, 720), "phone": (390, 844)}
SETTLE_S = 1.6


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
            time.sleep(0.4)
    raise TimeoutError(url)


def top_of(page: Page, selector: str) -> float:
    """Document y of an element's top edge."""
    return float(
        page.evaluate(f"document.querySelector('{selector}').getBoundingClientRect().top + scrollY")
    )


def go(page: Page, y: float) -> None:
    """Jump to y (Lenis follows native scroll), then wait for animations to settle."""
    page.evaluate(f"window.scrollTo(0, {y})")
    page.wait_for_timeout(int(SETTLE_S * 1000))


def shots(page: Page) -> list[tuple[str, float]]:
    """(name, scroll y) for every section; the pinned engine gets one shot per step."""
    vh = float(page.evaluate("innerHeight"))
    eng = top_of(page, ".engine")
    pin_len = 3.2 * vh
    out = [
        ("1-hero", 0.0),
        ("2-reveal", top_of(page, ".reveal__text") - 0.3 * vh),
        ("3-network", top_of(page, ".net")),
    ]
    out += [(f"4-engine-step{k + 1}", eng + pin_len * (k + 0.55) / 4) for k in range(4)]
    out += [
        ("5-honest", top_of(page, ".honest") + 0.55 * vh),
        ("5-honest-cards", top_of(page, ".card:nth-child(1)") - 0.12 * vh),
        ("5-honest-cards-2", top_of(page, ".card:nth-child(3)") - 0.3 * vh),
        ("6-numbers", top_of(page, ".nums")),
        ("6-numbers-2", top_of(page, ".num:nth-child(3)") - 0.1 * vh),
        ("7-close", top_of(page, ".close")),
        ("8-footer", float(page.evaluate("document.documentElement.scrollHeight")) - vh),
    ]
    return out


def shoot(base: str, browser_args: list[str]) -> list[Path]:
    """Every section at each viewport, plus reduced-motion hero and engine on desktop."""
    OUT.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=browser_args)
        for device, (w, h) in DEVICES.items():
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
            page = ctx.new_page()
            page.goto(base + "?gl", wait_until="networkidle")
            page.wait_for_timeout(2500)
            # Walk down once so lazy scenes mount and one-shot reveals fire, then shoot.
            for name, y in shots(page):
                go(page, y)
                if name == "1-hero":
                    page.wait_for_timeout(1500)
                p = OUT / f"{name}_{device}.png"
                page.screenshot(path=str(p))
                written.append(p)
            ctx.close()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        page = ctx.new_page()
        page.goto(base + "?gl", wait_until="networkidle")
        page.wait_for_timeout(2000)
        for name, sel in (("rm-hero", None), ("rm-engine", ".engine")):
            go(page, 0.0 if sel is None else top_of(page, sel))
            p = OUT / f"{name}_desktop.png"
            page.screenshot(path=str(p))
            written.append(p)
        ctx.close()
        browser.close()
    for p in written:
        print(f"{p.relative_to(ROOT)} ({p.stat().st_size / 1e3:.0f} KB)")
    return written


def scroll_gif(base: str, browser_args: list[str], seconds: float = 22.0) -> Path:
    """Record a wheel-driven scroll through the whole page and encode a GIF."""
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(args=browser_args)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800},
            record_video_dir=tmp,
            record_video_size={"width": 1280, "height": 800},
        )
        page = ctx.new_page()
        page.goto(base + "?gl", wait_until="networkidle")
        page.wait_for_timeout(2500)
        total = float(page.evaluate("document.documentElement.scrollHeight - innerHeight"))
        steps = int(seconds * 10)
        page.mouse.move(640, 400)
        for _ in range(steps):
            page.mouse.wheel(0, total / steps)
            page.wait_for_timeout(100)
        page.wait_for_timeout(1500)
        video = page.video
        ctx.close()
        browser.close()
        assert video is not None
        src = Path(video.path())
        gif = OUT / "scroll.gif"
        mp4 = OUT / "scroll.mp4"
        vf = (
            "fps=6,scale=440:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=32:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", "2.2", "-i", str(src), "-vf", vf,
             str(gif)],
            check=True,
        )  # fmt: skip
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", "2.2", "-i", str(src), "-vf",
             "scale=960:-2", "-c:v", "libx264", "-crf", "30", "-preset", "slow", "-pix_fmt",
             "yuv420p", "-movflags", "+faststart", "-an", str(mp4)],
            check=True,
        )  # fmt: skip
    for f in (gif, mp4):
        print(f"{f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.1f} MB)")
    return gif


def poster(base: str, browser_args: list[str]) -> Path:
    """Render the live fan (forced with ?gl) and save it as the hero's static poster.

    The page shows this image first, and keeps it where WebGL is software-rendered.
    """
    from PIL import Image

    out = SITE / "public" / "hero-poster.webp"
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(args=browser_args)
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        page.goto(base + "?gl", wait_until="networkidle")
        page.wait_for_selector(".hero__canvas canvas", timeout=30_000)
        page.wait_for_timeout(3500)
        page.add_style_tag(
            content=".hero__title,.hero__meta,.hero__scroll,.hero__shade,.nav"
            "{visibility:hidden!important}.hero__canvas{background:#0a0a0b!important}"
        )
        png = Path(tmp) / "poster.png"
        page.locator(".hero__canvas").screenshot(path=str(png))
        browser.close()
        Image.open(png).convert("RGB").save(out, "WEBP", quality=72, method=6)
    print(f"{out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} KB)")
    return out


def main() -> int:
    """Serve the built site if needed, then screenshot (and optionally record)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", help="use a running server instead of starting vite preview")
    ap.add_argument(
        "--gif", action="store_true", help="also record reports/figures/site/scroll.gif"
    )
    ap.add_argument("--gif-only", action="store_true", help="record the GIF, skip screenshots")
    ap.add_argument(
        "--poster", action="store_true", help="only re-render site/public/hero-poster.webp"
    )
    args = ap.parse_args()
    if not (SITE / "dist" / "index.html").exists() and args.url is None:
        raise SystemExit("site/dist missing: run (cd site && npm run build) first")
    # Software WebGL in headless Chromium.
    browser_args = [
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist",
    ]
    proc = None
    base = args.url
    if base is None:
        port = free_port()
        proc = subprocess.Popen(
            ["npx", "vite", "preview", "--port", str(port), "--strictPort"],
            cwd=SITE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        base = f"http://127.0.0.1:{port}/aerosentinel/"
    try:
        wait_http(base)
        if args.poster:
            poster(base, browser_args)
            return 0
        if not args.gif_only:
            shoot(base, browser_args)
        if args.gif or args.gif_only:
            scroll_gif(base, browser_args)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
