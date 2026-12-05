"""Visual system of the Fleet Control Room: tokens, CSS, status chips, chart layout.

Direction: an instrument panel at night. Blue-graphite ground, one instrument-blue accent
for everything the model says (median and interval), plain ink for the truth, and status
colours only on status chips, always with an icon and a word.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

PAGE = "#0E141B"
SURFACE = "#141C25"
RULE = "#243140"
AXIS = "#3A4858"
INK = "#E6EBF0"
INK_2 = "#93A1B0"
ACCENT = "#4FA3E3"
ACCENT_BAND = "rgba(79, 163, 227, 0.22)"
STATUS = {  # status palette (dataviz reference): never reused for series
    "ok": ("#0aac23", "✓", "OK"),
    "plan": ("#fbb315", "◔", "Plan"),
    "pull": ("#f18a59", "▲", "Pull now"),
    "removed": ("#93A1B0", "■", "Removed"),
    "failed": ("#dc3c3d", "✕", "Failed"),
}
FONT = "Barlow, system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_COND = "'Barlow Semi Condensed', Barlow, system-ui, sans-serif"

_ROOT = Path(__file__).resolve().parent


def css() -> str:
    """The page stylesheet (``fleet.css``) with the tokens above as CSS variables."""
    tokens = {
        "page": PAGE, "surface": SURFACE, "rule": RULE, "axis": AXIS, "ink": INK,
        "ink-2": INK_2, "accent": ACCENT, "font": FONT, "font-cond": FONT_COND,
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
