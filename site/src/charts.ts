/**
 * The interlude charts, drawn as SVG at build time from site/data.json (see vite.config.ts).
 * They are re-plots of the results series in the page's palette, not copies of the paper
 * figures, and each one shows a single point. Styling lives in style.css (.ch ...). Layout
 * choices (label sides, axis ranges) are here; every plotted value comes from the data.
 */

interface CoverageRow {
  label: string;
  calibrated: boolean;
  pct: number;
  lo: number;
  hi: number;
}
interface Coverage {
  target_pct: number;
  rows: CoverageRow[];
}
interface Drift {
  sensors: {
    code: string;
    name: string;
    /** Last-5-flights range, formatted by the data script like the DETECT step figure. */
    range: string;
    engines: { unit: number; pre: number; last5: number }[];
  }[];
}
interface PolicyPoint {
  key: string;
  label: string;
  failures: number;
  waste: number;
  highlight: boolean;
}
interface Policy {
  n_engines: number;
  points: PolicyPoint[];
}

const W = 380;
const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const f = (x: number) => x.toFixed(1);
const r1 = (x: number) => Math.round(x * 10) / 10;

function svg(h: number, label: string, body: string): string {
  return `<svg class="ch" viewBox="0 0 ${W} ${h}" role="img" aria-label="${esc(label)}">${body}</svg>`;
}

/** Coverage per method: dot + bootstrap interval, against the target line. */
export function coverageChart(c: Coverage): string {
  const lo = 20;
  const hi = 100;
  const x = (v: number) => r1(((v - lo) / (hi - lo)) * W);
  const top = 30;
  const rowH = 58;
  const h = top + rowH * c.rows.length + 22;
  let b = "";
  for (let v = lo; v <= hi; v += 20) {
    b += `<line class="ch-grid" x1="${x(v)}" x2="${x(v)}" y1="${top - 8}" y2="${h - 22}"/>`;
    b += `<text x="${x(v)}" y="${h - 6}" text-anchor="${v === hi ? "end" : v === lo ? "start" : "middle"}">${v} %</text>`;
  }
  const tx = x(c.target_pct);
  b += `<line class="ch-target" x1="${tx}" x2="${tx}" y1="${top - 12}" y2="${h - 22}"/>`;
  b += `<text class="ch-hl" x="${tx - 6}" y="${top - 16}" text-anchor="end">${c.target_pct} % target</text>`;
  c.rows.forEach((row, i) => {
    const y = top + i * rowH;
    const cls = row.calibrated ? "on" : "off";
    b += `<text class="ch-lbl" x="0" y="${y + 16}">${esc(row.label)}</text>`;
    b += `<text class="ch-val${row.calibrated ? " ch-hl" : ""}" x="${W}" y="${y + 16}" text-anchor="end">${f(row.pct)} %</text>`;
    b += `<line class="ch-axis" x1="0" x2="${W}" y1="${y + 36}" y2="${y + 36}"/>`;
    b += `<line class="ch-ci ${row.calibrated ? "on" : ""}" x1="${x(row.lo)}" x2="${x(row.hi)}" y1="${y + 36}" y2="${y + 36}"/>`;
    b += `<line class="ch-ci ${row.calibrated ? "on" : ""}" x1="${x(row.lo)}" x2="${x(row.lo)}" y1="${y + 31}" y2="${y + 41}"/>`;
    b += `<line class="ch-ci ${row.calibrated ? "on" : ""}" x1="${x(row.hi)}" x2="${x(row.hi)}" y1="${y + 31}" y2="${y + 41}"/>`;
    b += `<circle class="ch-dot ${cls}" cx="${x(row.pct)}" cy="${y + 36}" r="5.5"/>`;
  });
  const label = c.rows.map((r) => `${r.label} ${f(r.pct)} %`).join(", ");
  return svg(h, `Coverage at a ${c.target_pct} % target: ${label}`, b);
}

/** Residual per sensor: before damage (hollow) vs the last 5 flights (filled), one pair per engine. */
export function driftChart(d: Drift): string {
  const all = d.sensors.flatMap((s) => s.engines.flatMap((e) => [e.pre, e.last5]));
  const lo = Math.min(-0.1, Math.floor(Math.min(...all) * 10) / 10 - 0.05);
  const hi = Math.ceil(Math.max(...all) * 10) / 10 + 0.05;
  const x = (v: number) => r1(((v - lo) / (hi - lo)) * W);
  const top = 30;
  const rowH = 56;
  const h = top + rowH * d.sensors.length + 22;
  let b = "";
  for (let v = 0; v <= hi + 1e-9; v += 0.2) {
    const vv = Math.round(v * 10) / 10;
    b += `<line class="${vv === 0 ? "ch-axis" : "ch-grid"}" x1="${x(vv)}" x2="${x(vv)}" y1="${top - 8}" y2="${h - 22}"/>`;
    b += `<text x="${x(vv)}" y="${h - 6}" text-anchor="middle">${vv === 0 ? "0" : vv.toFixed(1)} σ</text>`;
  }
  b += `<circle class="ch-dot off" cx="6" cy="${top - 18}" r="4"/><text x="16" y="${top - 14}">before damage</text>`;
  b += `<circle class="ch-dot on" cx="134" cy="${top - 18}" r="4"/><text x="144" y="${top - 14}">last 5 flights</text>`;
  d.sensors.forEach((s, i) => {
    const y = top + i * rowH;
    b += `<text class="ch-lbl" x="0" y="${y + 16}">${esc(s.code)} <tspan class="ch-name">${esc(s.name)}</tspan></text>`;
    b += `<text class="ch-val ch-hl" x="${W}" y="${y + 16}" text-anchor="end">${esc(s.range)}</text>`;
    s.engines.forEach((e, k) => {
      const yy = y + 30 + (k % 3) * 5;
      b += `<line class="ch-link" x1="${x(e.pre)}" x2="${x(e.last5)}" y1="${yy}" y2="${yy}"/>`;
      b += `<circle class="ch-dot off" cx="${x(e.pre)}" cy="${yy}" r="3.5"/>`;
      b += `<circle class="ch-dot on" cx="${x(e.last5)}" cy="${yy}" r="3.5"/>`;
    });
  });
  const label = d.sensors.map((s) => `${s.code} ${s.range}`).join(", ");
  return svg(h, `Residual over the last 5 flights: ${label}`, b);
}

/** Where each label sits relative to its point (layout only). */
const POLICY_LABEL: Record<string, { dx: number; dy: number; anchor: "start" | "end" }> = {
  fixed_pooled: { dx: 0, dy: 22, anchor: "end" },
  fixed_subset: { dx: 0, dy: -14, anchor: "end" },
  point: { dx: 12, dy: 4, anchor: "start" },
  conformal_a10: { dx: 12, dy: 0, anchor: "start" },
  oracle: { dx: 2, dy: -14, anchor: "start" },
};

/** Failures in service vs life wasted, one point per policy: lower left is better. */
export function policyChart(p: Policy): string {
  const xmax = Math.ceil(Math.max(...p.points.map((q) => q.waste)) / 5) * 5 + 2;
  const ymax = Math.ceil(Math.max(...p.points.map((q) => q.failures))) + 0.6;
  const left = 30;
  const top = 16;
  const ph = 210;
  const h = top + ph + 40;
  const x = (v: number) => r1(left + (v / xmax) * (W - left - 6));
  const y = (v: number) => r1(top + ph - (v / ymax) * ph);
  let b = "";
  for (let v = 0; v <= ymax; v += 1) {
    b += `<line class="${v === 0 ? "ch-axis" : "ch-grid"}" x1="${left}" x2="${W}" y1="${y(v)}" y2="${y(v)}"/>`;
    b += `<text x="${left - 10}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  }
  for (let v = 0; v <= xmax; v += 5) {
    b += `<line class="${v === 0 ? "ch-axis" : "ch-grid"}" x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${y(0)}"/>`;
    b += `<text x="${x(v)}" y="${y(0) + 18}" text-anchor="middle">${v}</text>`;
  }
  b += `<text x="${W}" y="${h - 2}" text-anchor="end">life wasted per engine, flights</text>`;
  b += `<text x="${left - 10}" y="${top - 4}" text-anchor="start">failures of ${p.n_engines}</text>`;
  for (const q of p.points) {
    const lab = POLICY_LABEL[q.key] ?? { dx: 10, dy: 4, anchor: "start" as const };
    const cx = x(q.waste);
    const cy = y(q.failures);
    b += `<circle class="ch-dot ${q.highlight ? "on" : ""}" cx="${cx}" cy="${cy}" r="${q.highlight ? 7 : 5}"/>`;
    b += `<text class="${q.highlight ? "ch-val ch-hl" : "ch-val"}" x="${cx + lab.dx}" y="${cy + lab.dy}" text-anchor="${lab.anchor}">${esc(q.label)}</text>`;
  }
  const label = p.points.map((q) => `${q.label}: ${q.failures} failures, ${q.waste} flights wasted`).join("; ");
  return svg(h, `Failures vs life wasted per policy, ${p.n_engines} engines. ${label}`, b);
}
