"""Visual system of the Fleet Control Room: tokens, CSS, status chips, chart layout.

Direction: the landing page's system (site/src/style.css). Near-black ground, paper ink,
one mint accent for everything the model says (median and interval), grey for the truth,
and status colours only on status chips, always with an icon and a word. Inter Tight for
text, IBM Plex Mono for labels.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

PAGE = "#0A0A0B"
SURFACE = "#131315"
RULE = "#26262A"
AXIS = "#3D3D42"
INK = "#F2F0EB"
INK_2 = "#8B8B8B"
ACCENT = "#5EF2C6"
ACCENT_BAND = "rgba(94, 242, 198, 0.18)"
STATUS = {  # muted status palette, matching the landing page: never reused for series
    "ok": ("#5EF2C6", "✓", "OK"),
    "plan": ("#C9AE6A", "◔", "Plan"),
    "pull": ("#D27F70", "▲", "Pull now"),
    "removed": ("#8B8B8B", "■", "Removed"),
    "failed": ("#D27F70", "✕", "Failed"),
}
FONT = "'Inter Tight', system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_COND = FONT  # headings: same family, tighter tracking in CSS
FONT_MONO = "'IBM Plex Mono', ui-monospace, Menlo, monospace"

_ROOT = Path(__file__).resolve().parent


def css() -> str:
    """The page stylesheet (``fleet.css``) with the tokens above as CSS variables."""
    tokens = {
        "page": PAGE, "surface": SURFACE, "rule": RULE, "axis": AXIS, "ink": INK,
        "ink-2": INK_2, "accent": ACCENT, "font": FONT, "font-cond": FONT_COND,
        "font-mono": FONT_MONO,
    }  # fmt: skip
    root = ":root { " + " ".join(f"--{k}: {v};" for k, v in tokens.items()) + " }"
    return f"<style>\n{root}\n{(_ROOT / 'fleet.css').read_text()}</style>"


def esc(x: Any) -> str:
    """HTML-escape any value."""
    return html.escape(str(x))


def chip(status: str, text: str | None = None) -> str:
    """Status chip: colour + icon + word (never colour alone)."""
    color, icon, label = STATUS[status]
    return (
        f'<span class="chip" style="--c:{color}"><span class="i" aria-hidden="true">{icon}'
        f"</span>{esc(text or label)}</span>"
    )


def layout(height: int, **extra: Any) -> dict[str, Any]:
    """Shared Plotly layout: quiet hairline grid, ink text, no mode bar clutter."""
    axis = {
        "gridcolor": RULE,
        "linecolor": AXIS,
        "zeroline": False,
        "tickfont": {"color": INK_2, "size": 12},
        "title": {"font": {"color": INK_2, "size": 12}},
        "showline": True,
        "ticks": "",
    }
    base: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        "font": {"family": FONT, "color": INK, "size": 13},
        "margin": {"l": 52, "r": 16, "t": 16, "b": 44},
        "xaxis": dict(axis),
        "yaxis": dict(axis),
        "showlegend": False,
        "hoverlabel": {
            "bgcolor": PAGE,
            "bordercolor": AXIS,
            "font": {"family": FONT, "color": INK},
        },
        "dragmode": False,
    }
    return merge(base, extra)


def merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge: ``extra`` wins, nested dicts (axis titles, fonts) are merged."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


PLOT_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}
