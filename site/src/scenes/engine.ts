import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { createStage, edges, lathe } from "./stage";

const PAPER = new THREE.Color(0xf2f0eb);
const MINT = new THREE.Color(0x5ef2c6);
const INK = 0x0a0a0b;

interface Part {
  name: string;
  /** Line art (always drawn) and an optional ink fill that hides lines behind it. */
  lines: THREE.BufferGeometry[];
  fills: THREE.BufferGeometry[];
  /** Offset along the axis and up, at full explosion. */
  spread: [number, number];
  turbine?: boolean;
}

/** A ring of thin, twisted blades between radii r0 and r1, centred at axial x. */
function bladeRow(
  x: number,
  r0: number,
  r1: number,
  n: number,
  chord: number,
  twistDeg: number,
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const twist = THREE.MathUtils.degToRad(twistDeg);
  for (let k = 0; k < n; k++) {
    const g = new THREE.BoxGeometry(chord, r1 - r0, Math.max(0.012, chord * 0.08));
    g.rotateY(twist);
    g.translate(0, (r0 + r1) / 2, 0);
    g.rotateX((k / n) * Math.PI * 2);
    g.translate(x, 0, 0);
    parts.push(g);
  }
  const merged = mergeGeometries(parts)!;
  parts.forEach((p) => p.dispose());
  return merged;
}

/** Fan blades: wide chord, strong twist, from the hub to the case. */
function fanBlades(x: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const n = 18;
  for (let k = 0; k < n; k++) {
    const g = new THREE.BoxGeometry(0.3, 0.74, 0.018, 1, 4, 1);
    // twist along the span: rotate each vertex about the radial axis by a span-dependent angle
    const p = g.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i);
      const a = THREE.MathUtils.degToRad(55 - 30 * (y / 0.74 + 0.5));
      const px = p.getX(i);
      const pz = p.getZ(i);
      p.setXYZ(i, px * Math.cos(a) - pz * Math.sin(a), y, px * Math.sin(a) + pz * Math.cos(a));
    }
    g.translate(0, 0.33 + 0.37, 0);
    g.rotateX((k / n) * Math.PI * 2);
    g.translate(x, 0, 0);
    parts.push(g);
  }
  const merged = mergeGeometries(parts)!;
  parts.forEach((q) => q.dispose());
  return merged;
}

/** Small cylinders around the combustor front: the fuel nozzles. */
function nozzles(x: number, r: number, n: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  for (let k = 0; k < n; k++) {
    const g = new THREE.CylinderGeometry(0.028, 0.028, 0.16, 6);
    g.rotateZ(Math.PI / 2);
    g.translate(x, r, 0);
    g.rotateX((k / n) * Math.PI * 2);
    parts.push(g);
  }
  const merged = mergeGeometries(parts)!;
  parts.forEach((q) => q.dispose());
  return merged;
}

/** Profile helpers: a drum of radius r from x0 to x1 (closed at both ends). */
function drum(x0: number, x1: number, rA: number, rB: number): [number, number][] {
  return [
    [0.0001, x0],
    [rA, x0],
    [rB, x1],
    [0.0001, x1],
  ];
}

function buildParts(): Part[] {
  const fanCase = lathe(
    [
      [1.1, -3.08],
      [1.13, -3.0],
      [1.12, -2.55],
      [1.06, -2.25],
    ],
    24,
  );
  const spinnerProfile: [number, number][] = [];
  for (let i = 0; i <= 8; i++) {
    const u = i / 8;
    spinnerProfile.push([Math.max(0.0001, 0.32 * Math.sin((Math.PI / 2) * Math.pow(u, 0.6))), -3.3 + 0.42 * u]);
  }
  spinnerProfile.push([0.0001, -2.88]);

  const lpcRows = [-2.12, -1.94, -1.76].map((x, i) => bladeRow(x, 0.44, 0.74 - i * 0.03, 26, 0.1, 38));
  const hpcRows = [-1.38, -1.18, -0.98, -0.78, -0.58, -0.38].map((x, i) =>
    bladeRow(x, 0.36 + i * 0.008, 0.6 - i * 0.025, 30, 0.08, 34),
  );
  const hptRows = [0.82, 1.02].map((x, i) => bladeRow(x, 0.42, 0.62 + i * 0.03, 34, 0.09, -42));
  const lptRows = [1.34, 1.58, 1.82, 2.06].map((x, i) => bladeRow(x, 0.5, 0.74 + i * 0.07, 30, 0.12, -40));

  const liner = lathe(
    [
      [0.42, 0.02],
      [0.36, 0.14],
      [0.36, 0.56],
      [0.44, 0.66],
      [0.66, 0.66],
      [0.72, 0.56],
      [0.72, 0.14],
      [0.62, 0.02],
      [0.42, 0.02],
    ],
    24,
  );

  return [
    {
      name: "fan",
      lines: [edges(fanBlades(-2.78), 25), edges(lathe(spinnerProfile, 16), 25), edges(fanCase, 12)],
      fills: [fanBlades(-2.78), lathe(spinnerProfile, 16)],
      spread: [-1.9, 0.5],
    },
    {
      name: "lpc",
      lines: [...lpcRows.map((g) => edges(g.clone(), 25)), edges(lathe(drum(-2.24, -1.66, 0.44, 0.44), 16), 20)],
      fills: [...lpcRows, lathe(drum(-2.24, -1.66, 0.44, 0.44), 16)],
      spread: [-1.15, 0.32],
    },
    {
      name: "hpc",
      lines: [...hpcRows.map((g) => edges(g.clone(), 25)), edges(lathe(drum(-1.48, -0.3, 0.36, 0.4), 16), 20)],
      fills: [...hpcRows, lathe(drum(-1.48, -0.3, 0.36, 0.4), 16)],
      spread: [-0.4, 0.12],
    },
    {
      name: "combustor",
      lines: [edges(liner.clone(), 20), edges(nozzles(0.0, 0.53, 16), 30)],
      fills: [liner],
      spread: [0.35, -0.06],
    },
    {
      name: "hpt",
      lines: [...hptRows.map((g) => edges(g.clone(), 25)), edges(lathe(drum(0.74, 1.1, 0.42, 0.42), 16), 20)],
      fills: [...hptRows, lathe(drum(0.74, 1.1, 0.42, 0.42), 16)],
      spread: [1.05, -0.25],
      turbine: true,
    },
    {
      name: "lpt",
      lines: [
        ...lptRows.map((g) => edges(g.clone(), 25)),
        edges(lathe(drum(1.24, 2.16, 0.5, 0.5), 16), 20),
        edges(lathe([[0.5, 2.16], [0.36, 2.5], [0.0001, 2.86]], 16), 20),
      ],
      fills: [...lptRows, lathe(drum(1.24, 2.16, 0.5, 0.5), 16), lathe([[0.5, 2.16], [0.36, 2.5], [0.0001, 2.86]], 16)],
      spread: [1.9, -0.45],
      turbine: true,
    },
  ];
}

/** Sensor stations (N-CMAPSS X_s), placed at the engine station each one measures. */
interface Station {
  part: string;
  at: [number, number, number];
  codes: string[];
  note: string;
  /** Preferred side: hang the label below the point. Placement may flip it to avoid overlaps. */
  down?: boolean;
}
const STATIONS: Station[] = [
  { part: "fan", at: [-3.05, 0.95, 0.35], codes: ["P2"], note: "fan inlet" },
  { part: "fan", at: [-2.55, 1.05, -0.2], codes: ["P21", "P15", "Nf"], note: "fan exit, bypass" },
  { part: "lpc", at: [-1.68, 0.72, 0.1], codes: ["T24", "P24"], note: "LPC exit" },
  { part: "hpc", at: [-0.32, 0.56, 0.1], codes: ["T30", "Ps30", "Nc"], note: "HPC exit" },
  { part: "combustor", at: [0.3, 0.72, 0.1], codes: ["Wf", "P40"], note: "burner" },
  { part: "hpt", at: [1.08, -0.64, 0.1], codes: ["T48"], note: "HPT exit", down: true },
  { part: "lpt", at: [2.14, -0.98, 0.1], codes: ["T50", "P50"], note: "LPT exit", down: true },
];

/** A rectangle in the labels layer's coordinates (CSS px; the layer covers the pinned frame). */
export interface Box {
  l: number;
  t: number;
  r: number;
  b: number;
}
const hit = (a: Box, b: Box) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t;
const grow = (b: Box, p: number): Box => ({ l: b.l - p, t: b.t - p, r: b.r + p, b: b.b + p });

/** A snapshot for tests (exposed as `window.__engineState` by main.ts). */
export interface EngineDebug {
  explode: number;
  orbit: number;
  narrow: boolean;
  /** World position of each component group: [x, y, z]. */
  groups: Record<string, [number, number, number]>;
  /** Each label: the projected station point (`anchor`, px), its text box and its leader box. */
  labels: {
    codes: string;
    part: string;
    shown: boolean;
    opacity: number;
    anchor: [number, number];
    box: Box;
    lead: Box;
  }[];
  /** Areas labels must not cover: nav, step counter, step text, giant word. */
  zones: Box[];
  /** The step text's boxes (all four steps) and the engine drawing's screen box. */
  steps: Box[];
  engine: Box;
}

export interface EngineScene {
  /** 0 = assembled, 1 = fully exploded (a little more opens further); `orbit` 0..1 turns the camera. */
  set(explode: number, orbit: number): void;
  /** 0..1 blend of the turbine section's lines to mint. */
  setHot(h: number): void;
  /** 0..1 opacity of the sensor labels. */
  setLabels(o: number): void;
  /** Re-read the page layout the labels avoid (after a resize or a ScrollTrigger refresh). */
  refreshLayout(): void;
  debug(): EngineDebug;
}

interface Label {
  s: Station;
  div: HTMLElement;
  t: HTMLElement;
  v: THREE.Vector3;
  /** Text block size, measured once per layout. */
  w: number;
  h: number;
  /** Last placement, tried first next frame so labels don't hop between equal choices. */
  last: { stem: number; down: boolean; align: "start" | "end" | "mid" } | null;
  anchor: [number, number];
  /** Text box and leader box of the current placement. */
  box: Box;
  lead: Box;
  shown: boolean;
  css: string;
}

export function mountEngine(el: HTMLElement, labelsEl: HTMLElement): EngineScene {
  const stage = createStage(el, { animate: false, fov: 30 });
  const { scene, camera } = stage;
  const fillMat = new THREE.MeshBasicMaterial({
    color: INK,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const lineMat = new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.92 });
  const hotMat = lineMat.clone();

  const groups = new Map<string, THREE.Group>();
  const root = new THREE.Group();
  for (const p of buildParts()) {
    const g = new THREE.Group();
    g.add(new THREE.LineSegments(mergeGeometries(p.lines)!, p.turbine ? hotMat : lineMat));
    g.add(new THREE.Mesh(mergeGeometries(p.fills.map((f) => f.toNonIndexed()))!, fillMat));
    g.userData.spread = p.spread;
    groups.set(p.name, g);
    root.add(g);
  }
  // Shaft through the middle, never exploded.
  const shaft = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-3.6, 0, 0),
    new THREE.Vector3(3.4, 0, 0),
  ]);
  root.add(
    new THREE.LineSegments(
      shaft,
      new THREE.LineDashedMaterial({ color: 0x8b8b8b, dashSize: 0.06, gapSize: 0.05 }),
    ).computeLineDistances(),
  );
  scene.add(root);

  // All state and helpers are declared before stage.onResize below, which calls back at once.
  const pin = labelsEl.parentElement as HTMLElement;
  const labels: Label[] = STATIONS.map((s) => {
    const div = document.createElement("div");
    div.className = "slabel";
    div.innerHTML = `<span class="slabel__t"><b>${s.codes.join(" ")}</b><small>${s.note}</small></span>`;
    labelsEl.appendChild(div);
    const t = div.firstElementChild as HTMLElement;
    return { s, div, t, v: new THREE.Vector3(), w: 0, h: 0, last: null, anchor: [0, 0], box: { l: 0, t: 0, r: 0, b: 0 }, lead: { l: 0, t: 0, r: 0, b: 0 }, shown: false, css: "" };
  });
  let labelOpacity = 0;
  let zones: Box[] = [];
  let stepZones: Box[] = [];
  let wordZone: Box | null = null;
  let narrow = false;
  let state = { explode: 0, orbit: 0 };

  /** Camera distance that fits a projected half-length into `frac` of the canvas width. */
  function fitDistance(halfLen: number, frac: number): number {
    const tanH = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
    return (halfLen * 0.5) / (frac * tanH);
  }

  /**
   * Read the layout once (not per frame): label sizes, and the areas labels must stay out of:
   * the fixed nav, the step counter, the step text (the union of all four steps, ignoring their
   * slide transforms, so labels don't jump when the step changes) and the giant word.
   */
  function refreshLayout() {
    for (const l of labels) {
      l.w = l.t.offsetWidth;
      l.h = l.t.offsetHeight;
    }
    const o = labelsEl.getBoundingClientRect();
    const local = (r: DOMRect, p: number) =>
      grow({ l: r.left - o.left, t: r.top - o.top, r: r.right - o.left, b: r.bottom - o.top }, p);
    const out: Box[] = [];
    // The nav is fixed: its viewport box is its box in the pinned frame.
    for (const sel of [".nav__pill", ".nav__brand"]) {
      const r = document.querySelector(sel)?.getBoundingClientRect();
      if (r) out.push(grow({ l: r.left, t: r.top, r: r.right, b: r.bottom }, 10));
    }
    const head = pin.querySelector(".engine__head");
    if (head) out.push(local(head.getBoundingClientRect(), 14));
    const stepsEl = pin.querySelector<HTMLElement>(".engine__steps");
    stepZones = [];
    if (stepsEl) {
      const c = stepsEl.getBoundingClientRect();
      stepsEl.querySelectorAll<HTMLElement>(".step").forEach((st) => {
        stepZones.push(local(new DOMRect(c.left, c.top + st.offsetTop, c.width, st.offsetHeight), 14));
      });
    }
    out.push(...stepZones);
    // Last on purpose: placement lets leaders (not text) cross the giant word.
    const word = pin.querySelector(".engine__word");
    wordZone = word ? local(word.getBoundingClientRect(), 6) : null;
    out.push(wordZone ?? { l: 0, t: 0, r: 0, b: 0 });
    zones = out;
  }

  /**
   * Collision-aware placement. Each label hangs from its station on a vertical leader. Candidates,
   * in order of preference: the label's previous spot, then short to long leaders, its own side
   * (up or down) before the other, text starting at the leader, ending at it, or centred on it.
   * A candidate is taken if its text stays inside the frame, out of the keep-out areas and clear
   * of the other labels' text, leaders and station dots, and its leader stays out of the hard
   * keep-out areas (it may cross the giant word) and clear of other text and dots. Greedy
   * placement depends on the order, so a few orders are tried and the one showing the most
   * labels wins. Labels move; the engine never changes to make room. A label with no clear spot
   * is hidden rather than drawn over the step text (the e2e test checks all are shown at
   * steps 02-04).
   */
  type Cand = { stem: number; down: boolean; align: "start" | "end" | "mid" };
  type Geom = { left: number; top: number; text: Box; lead: Box };
  function placeLabels() {
    const ox = el.offsetLeft;
    const oy = el.offsetTop;
    const W = labelsEl.clientWidth;
    const H = labelsEl.clientHeight;
    const stems = narrow ? [14, 26, 40, 56, 74, 96] : [26, 44, 64, 88, 116, 148];
    const hard = zones.slice(0, -1);
    const word = zones.slice(-1);
    const pts = labels.map((l) => {
      l.v.set(...l.s.at).applyMatrix4(groups.get(l.s.part)!.matrixWorld).project(camera);
      const x = ox + ((l.v.x + 1) / 2) * stage.size.w;
      const y = oy + ((1 - l.v.y) / 2) * stage.size.h;
      l.anchor = [x, y];
      return { l, x, y, dot: { l: x - 5, t: y - 5, r: x + 5, b: y + 5 } };
    });
    const geom = (l: Label, x: number, y: number, c: Cand): Geom => {
      const w = Math.max(l.w, 7);
      const left = c.align === "start" ? x - 3.5 : c.align === "end" ? x + 3.5 - w : x - w / 2;
      // Column: text, 2 px gap, leader, 2 px gap, 7 px dot centred on the station (or reversed).
      const top = c.down ? y - 3.5 : y - l.h - c.stem - 7.5;
      const tt = c.down ? y + 7.5 + c.stem : top;
      const text: Box = { l: left, t: tt, r: left + w, b: tt + l.h };
      const lead: Box = c.down
        ? { l: x - 1, t: y + 4, r: x + 1, b: y + 5.5 + c.stem }
        : { l: x - 1, t: top + l.h + 2, r: x + 1, b: y - 4 };
      return { left, top, text, lead };
    };
    const pass = (order: typeof pts) => {
      const texts: Box[] = [];
      const leads: Box[] = [];
      const out = new Map<Label, { c: Cand; g: Geom } | null>();
      let stemSum = 0;
      for (const p of order) {
        const { l, x, y } = p;
        const others = pts.filter((o) => o !== p).map((o) => o.dot);
        const cands: Cand[] = l.last ? [l.last] : [];
        for (const stem of stems)
          for (const down of l.s.down ? [true, false] : [false, true])
            for (const align of ["start", "end", "mid"] as const) cands.push({ stem, down, align });
        let found: { c: Cand; g: Geom } | null = null;
        for (const c of cands) {
          const g = geom(l, x, y, c);
          const t = g.text;
          if (t.l < 4 || t.r > W - 4 || t.t < 2 || t.b > H - 2) continue;
          if (hard.some((z) => hit(t, z) || hit(g.lead, z)) || word.some((z) => hit(t, z))) continue;
          if (texts.some((q) => hit(grow(t, 6), q)) || leads.some((q) => hit(grow(t, 3), q))) continue;
          if (texts.some((q) => hit(g.lead, grow(q, 2)))) continue;
          if (others.some((d) => hit(t, d) || hit(g.lead, d))) continue;
          found = { c, g };
          break;
        }
        out.set(l, found);
        if (found) {
          texts.push(found.g.text);
          leads.push(found.g.lead);
          stemSum += found.c.stem;
        }
      }
      const shown = [...out.values()].filter(Boolean).length;
      return { out, score: shown * 1e6 - stemSum };
    };
    const byX = [...pts].sort((a, b) => a.x - b.x);
    const orders = [byX, [...byX].reverse(), [...pts].sort((a, b) => a.y - b.y), [...pts].sort((a, b) => b.y - a.y)];
    let best = pass(orders[0]);
    for (const o of orders.slice(1)) {
      if ([...best.out.values()].every(Boolean)) break;
      const r = pass(o);
      if (r.score > best.score) best = r;
    }
    for (const l of labels) {
      const f = best.out.get(l) ?? null;
      l.last = f?.c ?? null;
      l.shown = f !== null;
      if (f) {
        l.box = f.g.text;
        l.lead = f.g.lead;
      }
      const hot = l.div.classList.contains("hot") ? " hot" : "";
      const c = f?.c;
      const cls = `slabel${c?.down ? " down" : ""}${c && c.align !== "start" ? ` ${c.align}` : ""}${hot}`;
      const css = f ? `${cls}|${c!.stem}|${Math.round(f.g.left)},${Math.round(f.g.top)}|${labelOpacity}` : `${cls}|hidden`;
      if (css !== l.css) {
        l.css = css;
        l.div.className = cls;
        if (f) {
          l.div.style.setProperty("--stem", `${c!.stem}px`);
          l.div.style.transform = `translate(${Math.round(f.g.left)}px, ${Math.round(f.g.top)}px)`;
        }
        l.div.style.opacity = String(f ? labelOpacity : 0);
      }
    }
  }

  // Each part's box in its own (unexploded) frame, for measuring the engine on screen.
  const partBoxes = [...groups.values()].map((g) => ({ g, box: new THREE.Box3().setFromObject(g) }));
  const corner = new THREE.Vector3();

  /** The engine's screen box (labels-layer px) at the current camera. */
  function extent(): Box {
    const ox = el.offsetLeft;
    const oy = el.offsetTop;
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    for (const { g, box } of partBoxes) {
      for (let i = 0; i < 8; i++) {
        corner
          .set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z)
          .add(g.position)
          .project(camera);
        const x = ox + ((corner.x + 1) / 2) * stage.size.w;
        const y = oy + ((1 - corner.y) / 2) * stage.size.h;
        l = Math.min(l, x);
        r = Math.max(r, x);
        t = Math.min(t, y);
        b = Math.max(b, y);
      }
    }
    return { l, t, r, b };
  }

  function apply() {
    const e = state.explode;
    for (const g of groups.values()) {
      const [dx, dy] = g.userData.spread as [number, number];
      g.position.set(dx * e * (narrow ? 0.62 : 1), dy * e, 0);
    }
    // Camera: three-quarter view from the front left, swinging round as the steps advance.
    const az = THREE.MathUtils.degToRad(-58 + 26 * state.orbit);
    const el_ = THREE.MathUtils.degToRad(22 - 8 * state.orbit);
    let dist = fitDistance(2.9 + 1.9 * e, narrow ? 0.5 : 0.27);
    const place = () => {
      camera.position.set(
        dist * Math.cos(el_) * Math.sin(az) * -1,
        dist * Math.sin(el_),
        dist * Math.cos(el_) * Math.cos(az),
      );
      camera.lookAt(0, -0.05, 0);
      camera.updateMatrixWorld();
    };
    place();
    // Keep the drawing clear of the step text and of the giant word: zoom out about the view
    // centre when the engine's screen box would reach them (wide screens: the text column on
    // the right; phones: the text below). The orbit and the late opening change the projected
    // length, so this is checked on every update. Under reduced motion the labels layer and
    // the word are not displayed and the steps sit below the canvas: nothing to avoid.
    if (labelsEl.offsetParent !== null) {
      const stepsL = stepZones.length ? Math.min(...stepZones.map((z) => z.l)) : Infinity;
      const stepsT = stepZones.length ? Math.min(...stepZones.map((z) => z.t)) : Infinity;
      const limitR = narrow ? labelsEl.clientWidth - 8 : Math.min(labelsEl.clientWidth - 8, stepsL - 24);
      const limitB = Math.min(
        labelsEl.clientHeight - 8,
        (wordZone && wordZone.b > wordZone.t ? wordZone.t : Infinity) - 8,
        narrow ? stepsT - 8 : Infinity,
      );
      const cx = el.offsetLeft + (narrow ? 0.5 : 0.4) * stage.size.w; // principal point (view offset)
      const cy = el.offsetTop + 0.5 * stage.size.h;
      // A limit at or behind the view centre can't be met by zooming: ignore it. Cap at 2x.
      const need = (reach: number, room: number) => (room > 40 ? reach / room : 1);
      const fitted = dist;
      for (let i = 0; i < 3; i++) {
        const b = extent();
        const k = Math.max(1, need(b.r - cx, limitR - cx), need(b.b - cy, limitB - cy));
        if (k <= 1.001) break;
        dist = Math.min(dist * k, fitted * 2);
        place();
      }
    }
    root.updateMatrixWorld(true);
    stage.render();
    placeLabels();
  }

  // Phones: engine centred, filling the width. Desktop: engine centred at ~38 % of the width
  // (a view offset), leaving the right column to the step text.
  stage.onResize((w, h) => {
    narrow = window.innerWidth <= 760;
    if (narrow) camera.clearViewOffset();
    else camera.setViewOffset(w * 1.2, h, w * 0.2, 0, w, h);
    refreshLayout();
    apply();
  });
  document.fonts?.ready.then(() => {
    refreshLayout();
    placeLabels();
  });

  return {
    set(explode, orbit) {
      state = { explode, orbit };
      apply();
    },
    setHot(h) {
      hotMat.color.copy(PAPER).lerp(MINT, h);
      labels.forEach((l) => {
        l.div.classList.toggle("hot", h > 0.5 && ["hpt", "lpt"].includes(l.s.part));
        l.css = "";
      });
      stage.render();
      placeLabels();
    },
    setLabels(o) {
      labelOpacity = o;
      placeLabels();
    },
    refreshLayout() {
      refreshLayout();
      placeLabels();
    },
    debug() {
      const pos: Record<string, [number, number, number]> = {};
      groups.forEach((g, k) => (pos[k] = [g.position.x, g.position.y, g.position.z]));
      return {
        explode: state.explode,
        orbit: state.orbit,
        narrow,
        groups: pos,
        labels: labels.map((l) => ({
          codes: l.s.codes.join(" "),
          part: l.s.part,
          shown: l.shown,
          opacity: l.shown ? labelOpacity : 0,
          anchor: [...l.anchor] as [number, number],
          box: { ...l.box },
          lead: { ...l.lead },
        })),
        zones: zones.map((z) => ({ ...z })),
        steps: stepZones.map((z) => ({ ...z })),
        engine: extent(),
      };
    },
  };
}
