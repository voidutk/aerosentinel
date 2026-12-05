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
  /** Hang the label below the point (keeps the turbine labels clear of the step text). */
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

export interface EngineScene {
  /** 0 = assembled, 1 = fully exploded; `orbit` 0..1 turns the camera slowly. */
  set(explode: number, orbit: number): void;
  /** 0..1 blend of the turbine section's lines to mint. */
  setHot(h: number): void;
  /** 0..1 opacity of the sensor labels. */
  setLabels(o: number): void;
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
  const parts = buildParts();
  const root = new THREE.Group();
  for (const p of parts) {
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

  // Labels: one element per station, positioned from the projected station point.
  const labels = STATIONS.map((s) => {
    const div = document.createElement("div");
    div.className = s.down ? "slabel down" : "slabel";
    div.innerHTML = `<b>${s.codes.join(" ")}</b><small>${s.note}</small>`;
    labelsEl.appendChild(div);
    return { s, div, v: new THREE.Vector3() };
  });
  let labelOpacity = 0;

  // Phones: engine centred, filling the width. Desktop: engine centred at ~38 % of the width
  // (a view offset), leaving the right column to the step text.
  let narrow = false;
  let state = { explode: 0, orbit: 0 };
  stage.onResize((w, h) => {
    narrow = window.innerWidth <= 760;
    if (narrow) camera.clearViewOffset();
    else camera.setViewOffset(w * 1.2, h, w * 0.2, 0, w, h);
    apply();
  });
  /** Camera distance that fits a projected half-length into `frac` of the canvas width. */
  function fitDistance(halfLen: number, frac: number): number {
    const tanH = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
    return (halfLen * 0.5) / (frac * tanH);
  }

  function placeLabels() {
    const canvas = stage.renderer.domElement;
    const ox = canvas.offsetLeft + (el.offsetLeft || 0);
    const oy = el.offsetTop;
    for (const l of labels) {
      const g = groups.get(l.s.part)!;
      l.v.set(...l.s.at).applyMatrix4(g.matrixWorld).project(camera);
      const x = ox + ((l.v.x + 1) / 2) * stage.size.w;
      const y = oy + ((1 - l.v.y) / 2) * stage.size.h;
      const hgt = l.div.offsetHeight;
      const ty = l.s.down ? y - 4 : y - hgt + 4;
      l.div.style.transform = `translate(${x - 4}px, ${ty}px)`;
      l.div.style.opacity = String(labelOpacity);
    }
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
    const dist = fitDistance(2.9 + 1.9 * e, narrow ? 0.5 : 0.27);
    camera.position.set(
      dist * Math.cos(el_) * Math.sin(az) * -1,
      dist * Math.sin(el_),
      dist * Math.cos(el_) * Math.cos(az),
    );
    camera.lookAt(0, -0.05, 0);
    root.updateMatrixWorld(true);
    stage.render();
    placeLabels();
  }

  apply();
  return {
    set(explode, orbit) {
      state = { explode, orbit };
      apply();
    },
    setHot(h) {
      hotMat.color.copy(PAPER).lerp(MINT, h);
      labels.forEach((l) => l.div.classList.toggle("hot", h > 0.5 && ["hpt", "lpt"].includes(l.s.part)));
      stage.render();
    },
    setLabels(o) {
      labelOpacity = o;
      placeLabels();
    },
  };
}
