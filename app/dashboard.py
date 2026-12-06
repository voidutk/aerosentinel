"""AeroSentinel "Fleet Control Room" (Streamlit; SPEC §9).

Replays the 29 pooled N-CMAPSS test engines flight by flight from the precomputed demo
bundle in ``app/demo_data/``: RUL intervals, the conformal removal decision, residual-sensor
attributions, flight profiles and the Phase 5 cost table. No model, raw data or package.

Run: ``uv run streamlit run app/dashboard.py`` (or ``make app``).
Deep links: ``?view=engine&engine=DS02-11&cycle=40&alpha=0.10``.
"""

from __future__ import annotations

import fleet_data as fd
import fleet_ui as ui
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="AeroSentinel · Fleet Control Room",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(ui.css(), unsafe_allow_html=True)

VIEWS = {"fleet": "Fleet", "engine": "Engine", "policy": "Costs", "method": "Method"}
COVERAGE = {0.05: "95\u00a0%", 0.10: "90\u00a0%", 0.20: "80\u00a0%"}


@st.cache_data(show_spinner=False)
def bundle() -> fd.Bundle:
    """The demo bundle (cached for the session)."""
    return fd.load()


B = bundle()
ENGINE_IDS = list(B.engines["engine_id"])
MAX_T = int(B.engines["t_fail"].max()) + 1
FIRST = int(B.meta["first_decision_cycle"])
qp = st.query_params


def chart(fig: go.Figure, key: str) -> None:
    """Render a figure with our own template (not Streamlit's theme) and no mode bar."""
    st.plotly_chart(fig, theme=None, config=ui.PLOT_CONFIG, key=key)


def _init(key: str, value: object) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


_init("view", qp.get("view", "fleet") if qp.get("view") in VIEWS else "fleet")
_init(
    "alpha",
    float(qp.get("alpha", 0.10))
    if qp.get("alpha") in ("0.05", "0.1", "0.10", "0.2", "0.20")
    else 0.10,
)
_init("engine", qp.get("engine") if qp.get("engine") in ENGINE_IDS else "DS02-11")
_init("fleet_t", int(qp.get("t", 40)) if str(qp.get("t", "")).isdigit() else 40)
_init("playing", False)

# --- masthead and global controls -----------------------------------------------------------

st.markdown(
    '<div class="as-mast"><span class="as-word">AeroSentinel</span>'
    "<h1>Fleet Control Room</h1></div>"
    '<p class="as-lede">NASA N-CMAPSS test engines replayed flight by flight: a calibrated '
    "range for each engine's remaining life, and the removal it triggers.</p>",
    unsafe_allow_html=True,
)
c_view, c_alpha = st.columns([3, 2], vertical_alignment="bottom")
with c_view:
    st.segmented_control(
        "View",
        list(VIEWS),
        format_func=VIEWS.get,
        key="view",
        label_visibility="collapsed",
        required=True,
    )
with c_alpha:
    st.segmented_control(
        "Interval coverage",
        list(COVERAGE),
        format_func=COVERAGE.get,
        key="alpha",
        required=True,
        help="Target share of flights whose true RUL falls inside the interval (α = 0.05, "
        "0.10, 0.20). Wider intervals pull engines earlier.",
    )
view = st.session_state.view or "fleet"
alpha = float(st.session_state.alpha or 0.10)
k = fd.akey(alpha)
qp["view"] = view
qp["alpha"] = f"{alpha:.2f}"


# --- fleet ----------------------------------------------------------------------------------


def fleet_view() -> None:
    """Every engine at one fleet cycle: interval, truth in hindsight and status."""
    t = st.slider(
        "Fleet cycle (flights since each engine entered service)",
        FIRST,
        MAX_T,
        key="fleet_t",
        help="All engines are shown at the same flight number. An engine stops at its removal, "
        "or fails in service if it was never pulled in time.",
    )
    qp["t"] = str(t)
    f = fd.fleet_at(B, t, alpha).merge(B.engines[["engine_id", "dataset", "flight_class"]])
    order = {"pull": 0, "plan": 1, "ok": 2, "failed": 3, "removed": 4}
    f = f.assign(o=f["status"].map(order)).sort_values(["o", "lower"])
    counts = f["status"].value_counts()
    st.markdown(
        '<div class="as-counts">'
        + "".join(
            ui.chip(s, f"{ui.STATUS[s][2]} {counts.get(s, 0)}")
            for s in ("ok", "plan", "pull", "removed", "failed")
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    rows = []
    for _, r in f.iterrows():
        live = r["status"] not in ("removed", "failed")
        rul = (
            f'{r["median"]:.0f} <span class="sub">{max(r["lower"], 0):.0f}–{r["upper"]:.0f}</span>'
            if live
            else '<span class="sub">–</span>'
        )
        note = {
            "removed": f"removed at flight {r['removal']}, {r['waste']} flights of life left",
            "failed": f"failed after flight {r['t_fail']}",
            "pull": f"pull decided at flight {r['decision']}, out at {r['removal']}",
        }.get(r["status"], "")
        rows.append(
            f'<tr><td class="eng">{ui.esc(r["engine_id"])}</td>'
            f'<td class="hide-s"><span class="sub">{ui.esc(fd.FAULTS[r["dataset"]])}</span></td>'
            f'<td class="n">{r["cycle"]}</td><td class="n">{rul}</td>'
            f'<td class="n hide-s">{r["rul_true"]:.0f}</td>'
            f'<td>{ui.chip(r["status"])}<div class="sub hide-s">{ui.esc(note)}</div></td></tr>'
        )
    st.markdown(
        '<table class="fleet"><thead><tr><th>Engine</th><th class="hide-s">Simulated fault</th>'
        '<th class="n">Flight</th><th class="n">RUL now (range)</th>'
        '<th class="n hide-s">True RUL</th><th>Status</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="as-note">Sorted by urgency, then by the low end of the range. True RUL is '
        "known only in hindsight and never reaches the model. Plan: the low end is within "
        f"{B.lead + B.plan_horizon} flights (display rule, not tuned). Pick an engine in the "
        "Engine view to replay it.</p>",
        unsafe_allow_html=True,
    )


# --- engine ---------------------------------------------------------------------------------


def rul_chart(cyc, eng, cycle: int, state: dict) -> go.Figure:  # type: ignore[no-untyped-def]
    """Median and interval up to the replay cycle, truth in hindsight, the trigger."""
    seen = cyc[cyc["cycle"] <= cycle]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(seen["cycle"]) + list(seen["cycle"][::-1]),
            y=list(seen[f"hi_{k}"]) + list(seen[f"lo_{k}"][::-1]),
            fill="toself", fillcolor=ui.ACCENT_BAND, line={"width": 0},
            hoverinfo="skip", name=f"{COVERAGE[alpha]} range",
        )
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=cyc["cycle"], y=cyc["rul_true"], mode="lines", name="True RUL (hindsight)",
            line={"color": ui.INK_2, "width": 1.5},
            hovertemplate="Flight %{x}<br>True RUL %{y:.0f}<extra></extra>",
        )
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=seen["cycle"], y=seen["med"], mode="lines", name="Predicted RUL (median)",
            line={"color": ui.ACCENT, "width": 2},
            customdata=seen[[f"lo_{k}", f"hi_{k}"]].clip(lower=0).to_numpy(),
            hovertemplate="Flight %{x}<br>Median %{y:.1f}<br>Range %{customdata[0]:.1f}–"
            "%{customdata[1]:.1f}<extra></extra>",
        )
    )  # fmt: skip
    ymax = float(max(cyc["rul_true"].max(), cyc[f"hi_{k}"].max())) * 1.05
    fig.add_hline(y=B.lead, line={"color": ui.AXIS, "width": 1})
    fig.add_annotation(
        x=cyc["cycle"].min(), y=B.lead, text=f"lead time {B.lead}", showarrow=False,
        xanchor="left", yanchor="bottom", font={"color": ui.INK_2, "size": 11},
    )  # fmt: skip
    dec = state["decision"]
    if dec is not None and dec <= cycle:
        color = ui.STATUS["pull"][0]
        fig.add_vline(x=dec, line={"color": color, "width": 1.5})
        fig.add_annotation(
            x=dec, y=ymax, text=f"pull decided, flight {dec}", showarrow=False,
            xanchor="right", yanchor="top", font={"color": color, "size": 12}, xshift=-4,
        )  # fmt: skip
    fig.add_vline(x=cycle, line={"color": ui.INK_2, "width": 1})
    fig.add_annotation(
        x=float(seen["cycle"].iloc[-1]), y=float(seen["med"].iloc[-1]), text="median",
        showarrow=False, xanchor="left", xshift=6, font={"color": ui.ACCENT, "size": 12},
    )  # fmt: skip
    fig.add_annotation(
        x=float(cyc["cycle"].iloc[0]), y=float(cyc["rul_true"].iloc[0]), text="true RUL",
        showarrow=False, xanchor="left", yanchor="bottom", yshift=4,
        font={"color": ui.INK_2, "size": 12},
    )  # fmt: skip
    fig.update_layout(
        **ui.layout(
            360,
            xaxis={"title": {"text": "Flight"}, "range": [FIRST - 1, int(eng["t_fail"]) + 1]},
            yaxis={"title": {"text": "RUL (flights)"}, "range": [0, ymax]},
            hovermode="x",
        )
    )
    return fig


def attribution_chart(s) -> go.Figure:  # type: ignore[no-untyped-def]
    """Residual-sensor occlusion deltas, largest first."""
    s = s.iloc[::-1]
    labels = [f"{n}  {fd.SENSOR_NAMES[n]}" for n in s.index]
    colors = [ui.ACCENT if v > 0 else ui.AXIS for v in s.to_numpy()]
    fig = go.Figure(
        go.Bar(
            x=s.to_numpy(), y=labels, orientation="h", marker={"color": colors},
            hovertemplate="%{y}<br>%{x:+.2f} flights<extra></extra>",
        )
    )  # fmt: skip
    top = s.index[-3:]
    for name in top:
        v = float(s[name])
        fig.add_annotation(
            x=v, y=f"{name}  {fd.SENSOR_NAMES[name]}", text=f"{v:+.1f}", showarrow=False,
            xanchor="left" if v >= 0 else "right", xshift=4 if v >= 0 else -4,
            font={"color": ui.INK, "size": 12},
        )  # fmt: skip
    fig.update_layout(
        **ui.layout(
            420,
            margin={"l": 8, "r": 36, "t": 8, "b": 40},
            xaxis={"title": {"text": "RUL cost of the deviation (flights)"}},
            yaxis={"automargin": True, "showline": False, "gridcolor": ui.SURFACE},
            bargap=0.35,
        )
    )
    return fig


def profile_chart(p) -> go.Figure:  # type: ignore[no-untyped-def]
    """Altitude and Mach of the flight, as two small multiples on a shared time axis."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        row_heights=[0.6, 0.4])  # fmt: skip
    fig.add_trace(go.Scatter(x=p["t"], y=p["alt"] / 1000, mode="lines",
                             line={"color": ui.ACCENT, "width": 2},
                             hovertemplate="%{x:.0f} %% of flight<br>%{y:.1f} kft<extra></extra>"),
                  row=1, col=1)  # fmt: skip
    fig.add_trace(go.Scatter(x=p["t"], y=p["mach"], mode="lines",
                             line={"color": ui.ACCENT, "width": 2},
                             hovertemplate="%{x:.0f} %% of flight<br>Mach %{y:.2f}<extra></extra>"),
                  row=2, col=1)  # fmt: skip
    lay = ui.layout(420, margin={"l": 52, "r": 16, "t": 8, "b": 40})
    fig.update_layout(**{k: v for k, v in lay.items() if k not in ("xaxis", "yaxis")})
    for ax in ("xaxis", "xaxis2", "yaxis", "yaxis2"):
        fig.update_layout({ax: lay["xaxis"]})
    fig.update_yaxes(title_text="Altitude (kft)", row=1, col=1)
    fig.update_yaxes(title_text="Mach", row=2, col=1)
    fig.update_xaxes(title_text="Flight time (%)", row=2, col=1)
    return fig


def engine_view() -> None:
    """Replay one engine: readout, RUL chart, sensor attributions, flight profile."""
    eid = st.selectbox(
        "Engine", ENGINE_IDS, key="engine", format_func=lambda e: f"{e}  ({fd.FAULTS[e[:4]]})"
    )
    qp["engine"] = eid
    eng = B.engines.set_index("engine_id").loc[eid]
    eng["engine_id"] = eid
    cyc = B.cycles[B.cycles["engine_id"] == eid].sort_values("cycle")
    lo_c, hi_c = int(cyc["cycle"].min()), int(cyc["cycle"].max())
    ck = f"cycle_{eid}"
    if ck not in st.session_state:
        start = qp.get("cycle")
        st.session_state[ck] = (
            min(max(int(start), lo_c), hi_c) if start and start.isdigit() else (lo_c + hi_c) // 2
        )
    run_every = 0.45 if st.session_state.playing else None

    @st.fragment(run_every=run_every)
    def replay() -> None:
        if st.session_state.playing:
            if st.session_state[ck] < hi_c:
                st.session_state[ck] += 1
            else:
                st.session_state.playing = False
                st.rerun()  # full rerun: stops the timer
        p1, p2 = st.columns([5, 1], vertical_alignment="bottom")
        with p2:
            label = "Pause" if st.session_state.playing else "Play"
            if st.button(label, width="stretch", help="Replay the flights one by one"):
                st.session_state.playing = not st.session_state.playing
                if st.session_state.playing and st.session_state[ck] >= hi_c:
                    st.session_state[ck] = lo_c
                st.rerun()
        with p1:
            cycle = st.slider("Flight", lo_c, hi_c, key=ck)
        qp["cycle"] = str(cycle)
        state = fd.engine_state(eng, cyc, cycle, alpha, B.lead, B.plan_horizon)
        row = cyc[cyc["cycle"] == cycle].iloc[0]
        status = state["status"]
        dec = state["decision"]
        if dec is None or cycle < dec:
            dec_txt = f"No pull yet: the low end is above {B.lead} flights"
        else:
            dec_txt = f"Pull decided at flight <b>{dec}</b>, out at <b>{state['removal']}</b>" + (
                f", {state['waste']} flights of life left"
                if state["waste"] is not None
                else ", too late: failed in service"
            )
        st.markdown(
            f'<div class="as-read"><div><div class="as-big">{row["med"]:.0f}<small>flights left'
            f'</small></div></div><div class="as-facts">{ui.chip(status)}&nbsp; '
            f"{COVERAGE[alpha]} range <b>{max(row[f'lo_{k}'], 0):.0f}–{row[f'hi_{k}']:.0f}</b>, "
            "true RUL "
            f"<b>{row['rul_true']:.0f}</b> (hindsight)<br>{dec_txt}. Last flight (hindsight) "
            f"<b>{state['t_fail']}</b>.<br>Fault: {ui.esc(fd.FAULTS[str(eng['dataset'])])}; "
            "flights "
            f"{ui.esc(fd.FLIGHT_CLASS.get(int(eng['flight_class']), '?'))}.</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="as-legend">'
            f'<span><i style="--c:{ui.ACCENT}"></i>Predicted RUL (median)</span>'
            f'<span><i class="band" style="--c:{ui.ACCENT_BAND}"></i>{COVERAGE[alpha]} range</span>'
            f'<span><i style="--c:{ui.INK_2}"></i>True RUL (hindsight)</span>'
            f'<span><i style="--c:{ui.STATUS["pull"][0]}"></i>Pull decided</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        chart(rul_chart(cyc, eng, cycle, state), "rul")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(
                '<div class="as-h">What moves the prediction</div><p class="as-sub">Each '
                "sensor's deviation from the engine's healthy baseline, reset one at a time: "
                "flights of RUL it costs this flight.</p>",
                unsafe_allow_html=True,
            )
            chart(attribution_chart(fd.attribution_row(B, eid, cycle)), "attr")
        with b:
            st.markdown(
                f'<div class="as-h">Flight {cycle}</div><p class="as-sub">Altitude and Mach '
                "over the flight, from the recorded flight descriptors.</p>",
                unsafe_allow_html=True,
            )
            chart(profile_chart(fd.profile(B, eid, cycle)), "prof")

    replay()


# --- policy ---------------------------------------------------------------------------------


def policy_view() -> None:
    """Phase 5 simulated cost per engine for each policy at a chosen failure cost."""
    _init("ratio", "10")
    st.segmented_control(
        "Cost of an in-service failure, in planned removals (C_f / C_p)",
        ["5", "10", "50"], key="ratio", required=True,
    )  # fmt: skip
    ratio = st.session_state.ratio or "10"
    pol = B.policy[ratio]
    conf_key = f"conformal_a{k}"
    rows = [r for r in pol["rows"] if not r["key"].startswith("conformal") or r["key"] == conf_key]
    names = [r["policy"] for r in rows][::-1]
    fig = go.Figure()
    for r in rows[::-1]:
        hl = r["key"] == conf_key
        color = ui.ACCENT if hl else ui.INK_2
        fig.add_trace(
            go.Scatter(
                x=[r["cost"]], y=[r["policy"]], mode="markers",
                marker={"color": color, "size": 11 if hl else 9,
                        "line": {"color": ui.SURFACE, "width": 2}},
                error_x={"type": "data", "symmetric": False, "array": [r["cost_ci"][1] - r["cost"]],
                         "arrayminus": [r["cost"] - r["cost_ci"][0]], "color": color,
                         "thickness": 1.5, "width": 0},
                hovertemplate=f"{r['policy']}<br>%{{x:.3f}} per engine (95 % CI "
                f"{r['cost_ci'][0]:.2f}–{r['cost_ci'][1]:.2f})<extra></extra>",
            )
        )  # fmt: skip
    fig.update_layout(
        **ui.layout(
            300,
            margin={"l": 8, "r": 16, "t": 8, "b": 44},
            xaxis={"title": {"text": "Cost per engine (planned removal = 1)"},
                   "rangemode": "tozero"},
            yaxis={"automargin": True, "categoryorder": "array", "categoryarray": names,
                   "showline": False},
        )
    )  # fmt: skip
    st.markdown(
        f'<div class="as-h">Simulated cost per engine, {pol["n_engines"]} test engines</div>'
        '<p class="as-sub">Dots: mean over 3 seeds (and 20 calibration draws for conformal). '
        "Whiskers: 95 % bootstrap interval over engines. Highlighted: the conformal policy at the "
        "selected coverage.</p>",
        unsafe_allow_html=True,
    )
    chart(fig, "cost")
    body = "".join(
        f'<tr><td class="pol" style="color:{ui.ACCENT if r["key"] == conf_key else ui.INK}">'
        f'{ui.esc(r["policy"])}</td><td class="n">{r["cost"]:.3f}</td>'
        f'<td class="n hide-s">{r["cost_ci"][0]:.2f}–{r["cost_ci"][1]:.2f}</td>'
        f'<td class="n">{r["failure_pct"]:.1f}</td><td class="n">{r["waste"]:.1f}</td></tr>'
        for r in rows
    )
    st.markdown(
        '<div class="as-scroll"><table class="fleet"><thead><tr><th>Policy</th>'
        '<th class="n">Cost / engine</th>'
        '<th class="n hide-s">95 % CI</th><th class="n">Failures %</th>'
        '<th class="n">Wasted flights</th></tr></thead><tbody>' + body + "</tbody></table></div>",
        unsafe_allow_html=True,
    )
    sav = next(r for r in rows if r["key"] == conf_key)["saving_vs_subset_pct"]
    if sav:
        verdict = (
            "an interval that includes zero, so the saving is not established on these engines"
            if sav["lo"] <= 0 <= sav["hi"]
            else "an interval that excludes zero"
        )
        saving = (
            f"Against the fixed interval per subset, the conformal policy at {COVERAGE[alpha]} "
            f"saves {sav['estimate']:.0f}\u00a0% of the cost (95\u00a0% CI {sav['lo']:.0f} to "
            f"{sav['hi']:.0f}\u00a0%): {verdict}. "
        )
    else:
        saving = ""
    st.markdown(
        f'<p class="as-note">{saving}{ui.esc(pol["assumptions"])} Typical life: '
        f"{pol['typical_life']:.0f} flights. Costs are illustrative assumptions, not airline "
        f"data. Source: <code>{ui.esc(pol['source'])}</code>.</p>",
        unsafe_allow_html=True,
    )


# --- method ---------------------------------------------------------------------------------


def method_view() -> None:
    """What the numbers are, where they come from, and their limits."""
    m = B.meta
    bench = m.get("benchmark") or {}
    md = bench.get("max_abs_diff", {})
    st.markdown(
        f"""<div class="as-prose">
<div class="as-h">What this is</div>
<p>Twenty-nine simulated turbofan engines from NASA N-CMAPSS, replayed flight by flight. For
every flight the model gives a range for the engine's remaining useful life (RUL, in flights),
calibrated to contain the true value at the chosen rate. An engine is pulled when the low end
of that range reaches the {B.lead}-flight lead time a removal needs.</p>
<div class="as-h">Data</div>
<p>NASA N-CMAPSS: a simulated turbofan driven by real recorded flights at 1 Hz, run until failure.
The 29 engines here are the official test engines of subsets DS01–DS07. The model never saw them
in training or calibration.</p>
<div class="as-h">Model and interval</div>
<p>Inputs are the 4 flight descriptors, the 14 sensors and each sensor's residual against the
engine's own healthy baseline, fitted on its first 5 flights. That is why predictions start at
flight {FIRST}. A quantile LightGBM (5 fold models) scores 64-sample windows. Each flight's
prediction is the median over its windows. The range is unit-level conformalized quantile
regression (CV+) calibrated on 45 development engines, split evenly between the two tails.</p>
<div class="as-h">Decision</div>
<p>Pull an engine at the first flight whose lower bound is at most {B.lead}. It leaves
service {B.lead} flights later. If that is after its last flight, it failed in service.</p>
<div class="as-h">Attribution</div>
<p>{ui.esc(m["attribution"])}</p>
<div class="as-h">Provenance</div>
<p>Model <code>{ui.esc(m["model_id"])}</code>, experiment <code>{ui.esc(m["experiment"])}</code>,
seed {m["seed"]}, calibration draw {m["calibration_draw"]}. {ui.esc(m["intervals"])}
The served ONNX model reproduces these intervals on all {bench.get("n_cycles", "?")} test flights:
the bounds within {max(md.get("lower", 0), md.get("upper", 0)):.0e} flights, the median within
{md.get("median", float("nan")):.2f}, and the same pull decision on every flight. Bundle built
{ui.esc(m["built_at"])} by <code>scripts/build_demo_bundle.py</code>.</p>
<div class="as-h">Limits</div>
<p>Simulated degradation; illustrative costs; 29 test engines, so every comparison has wide
uncertainty. The coverage guarantee is marginal over engines and flights, not per engine. The
README of the repository reports every number with its seeds, intervals and negative results.</p>
</div>""",
        unsafe_allow_html=True,
    )


{"fleet": fleet_view, "engine": engine_view, "policy": policy_view, "method": method_view}[view]()
