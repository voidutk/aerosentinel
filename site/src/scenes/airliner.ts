import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { createStage, edges } from "./stage";

/**
 * A low-poly twin-jet airliner, modelled here in code (no external asset), drawn in the same
 * white line art as the exploded engine: edges over a near-black fill. Nose points to +X,
 * right wing to +Z, up is +Y.
 */
function fuselage(): THREE.BufferGeometry {
  const prof: [number, number][] = [
    [3.05, 0.0001],
    [2.85, 0.17],
    [2.55, 0.3],
    [2.1, 0.38],
    [1.5, 0.4],
    [-1.6, 0.4],
    [-2.3, 0.33],
    [-2.9, 0.18],
    [-3.25, 0.05],
  ];
  const g = new THREE.LatheGeometry(
    prof.map(([x, r]) => new THREE.Vector2(r, x)),
    10,
  );
  g.rotateZ(-Math.PI / 2); // lathe Y -> X
  g.rotateX(Math.PI / 10); // put a facet edge along the top
  const p = g.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    if (x < -1.6) p.setY(i, p.getY(i) + (-1.6 - x) * 0.2); // tail upsweep
  }
  g.computeVertexNormals();
  return g;
}

/** A swept, tapered surface: root chord at span 0, tip chord at `span`, thickness `t`. */
function surface(
  rootLead: number,
  rootTrail: number,
  tipLead: number,
  tipTrail: number,
  span: number,
  t: number,
): THREE.BufferGeometry {
  const s = new THREE.Shape();
  s.moveTo(rootLead, 0);
  s.lineTo(tipLead, span);
  s.lineTo(tipTrail, span);
  s.lineTo(rootTrail, 0);
  s.closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth: t, bevelEnabled: false });
  g.translate(0, 0, -t / 2);
  g.rotateX(Math.PI / 2); // span (Y) -> +Z, thickness -> Y
  return g;
}

function pair(g: THREE.BufferGeometry, dihedral: number, y: number, x = 0): THREE.BufferGeometry[] {
  const right = g.clone();
  right.rotateX(-dihedral);
  right.translate(x, y, 0);
  const left = right.clone();
  left.scale(1, 1, -1);
  g.dispose();
  return [right, left];
}

function nacelle(z: number): THREE.BufferGeometry {
  const prof: [number, number][] = [
    [0.62, 0.2],
    [0.55, 0.23],
    [-0.15, 0.22],
    [-0.4, 0.14],
  ];
  const g = new THREE.LatheGeometry(
    prof.map(([x, r]) => new THREE.Vector2(r, x)),
    10,
  );
  g.rotateZ(-Math.PI / 2);
  g.translate(0.55, -0.46, z);
  return g;
}

function pylon(z: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(0.55, 0.22, 0.05);
  g.translate(0.3, -0.27, z);
  return g;
}

function fin(): THREE.BufferGeometry {
  const s = new THREE.Shape();
  s.moveTo(-2.15, 0.3);
  s.lineTo(-2.95, 1.45);
  s.lineTo(-3.3, 1.45);
  s.lineTo(-3.15, 0.3);
  s.closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.05, bevelEnabled: false });
  g.translate(0, 0, -0.025);
  return g;
}

function airlinerParts(): THREE.BufferGeometry[] {
  return [
    fuselage(),
    ...pair(surface(0.95, -0.55, -1.05, -1.42, 3.4, 0.07), 0.09, -0.2),
    ...pair(surface(-2.5, -3.05, -3.0, -3.3, 1.25, 0.045), 0.05, 0.3),
    fin(),
    nacelle(1.15),
    nacelle(-1.15),
    pylon(1.15),
    pylon(-1.15),
  ];
}

/** Build line art + fill from any set of geometries (also used for an optional GLB). */
function lineArt(geos: THREE.BufferGeometry[], threshold: number): THREE.Group {
  const g = new THREE.Group();
  const fills = geos.map((x) => {
    const n = x.index ? x.toNonIndexed() : x.clone();
    for (const k of Object.keys(n.attributes)) if (k !== "position") n.deleteAttribute(k);
    return n;
  });
  const lines = geos.map((x) => edges(x, threshold));
  g.add(
    new THREE.Mesh(
      mergeGeometries(fills)!,
      new THREE.MeshBasicMaterial({
        color: 0x0c0d0f,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
    ),
  );
  g.add(
    new THREE.LineSegments(
      mergeGeometries(lines)!,
      new THREE.LineBasicMaterial({ color: 0xf2f0eb, transparent: true, opacity: 0.9 }),
    ),
  );
  return g;
}

async function loadGlb(url: string): Promise<THREE.BufferGeometry[]> {
  const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
  const gltf = await new GLTFLoader().loadAsync(url);
  const out: THREE.BufferGeometry[] = [];
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) out.push(mesh.geometry.clone().applyMatrix4(mesh.matrixWorld));
  });
  // Normalise: centre, nose along +X is the asset's job; scale to ~6.4 units long.
  const box = new THREE.Box3();
  out.forEach((g) => {
    g.computeBoundingBox();
    box.union(g.boundingBox!);
  });
  const size = box.getSize(new THREE.Vector3());
  const c = box.getCenter(new THREE.Vector3());
  const k = 6.4 / Math.max(size.x, size.y, size.z);
  out.forEach((g) => g.translate(-c.x, -c.y, -c.z).scale(k, k, k));
  return out;
}

export async function mountAirliner(
  el: HTMLElement,
  opts: { animate: boolean; glb: string | null },
): Promise<void> {
  const stage = createStage(el, { animate: opts.animate, fov: 28 });
  const { scene, camera } = stage;
  const geos = opts.glb ? await loadGlb(opts.glb) : airlinerParts();
  const plane = lineArt(geos, opts.glb ? 30 : 18);
  // frame: placement in the sky (set on resize); rig: the bob; plane: heading, bank, pitch.
  const frame = new THREE.Group();
  const rig = new THREE.Group();
  rig.add(plane);
  frame.add(rig);
  scene.add(frame);

  // Heading towards the viewer's right, seen from slightly below and in front. Euler order
  // YXZ: yaw first, then bank (X) and pitch (Z) about the aircraft's own axes.
  const HEADING = -0.92;
  const REST = { x: 0.05, y: HEADING, z: 0 };
  plane.rotation.order = "YXZ";
  plane.rotation.set(REST.x, REST.y, REST.z);

  // The line-art vertices (every 3rd), for measuring the plane's on-screen box.
  const lines = plane.children.find((c) => (c as THREE.LineSegments).isLineSegments) as THREE.LineSegments;
  const pos = lines.geometry.getAttribute("position");
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < pos.count; i += 3) pts.push(new THREE.Vector3().fromBufferAttribute(pos, i));
  const v = new THREE.Vector3();
  const ELEV = THREE.MathUtils.degToRad(-11);

  /** Screen box (px) of the plane in its rest pose with the camera at distance d. */
  function measure(d: number, w: number, h: number) {
    camera.position.set(0, d * Math.sin(ELEV), d * Math.cos(ELEV));
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const saved = plane.rotation.clone();
    const savedY = rig.position.y;
    plane.rotation.set(REST.x, REST.y, REST.z);
    rig.position.y = 0;
    frame.updateMatrixWorld(true);
    let l = Infinity, r = -Infinity, t = Infinity, b = -Infinity;
    for (const p of pts) {
      v.copy(p).applyMatrix4(plane.matrixWorld).project(camera);
      const x = ((v.x + 1) / 2) * w;
      const y = ((1 - v.y) / 2) * h;
      l = Math.min(l, x);
      r = Math.max(r, x);
      t = Math.min(t, y);
      b = Math.max(b, y);
    }
    plane.rotation.copy(saved);
    rig.position.y = savedY;
    return { l, r, t, b };
  }

  // Frame the aircraft from its measured screen box: ~76 % of the width (25 % larger than
  // the first version), but never taller than the band between the nav and the closing
  // title, centred in that band. The bob and bank stay inside the margins.
  stage.onResize((w, h) => {
    const narrow = window.innerWidth <= 760;
    camera.clearViewOffset();
    const body = el.parentElement?.querySelector<HTMLElement>(".close__body");
    const top = narrow ? 96 : 124; // below the fixed nav, with room for the bob and bank
    const bottom = (body ? body.offsetTop : h * 0.6) - (narrow ? 32 : 48);
    const maxW = 0.76 * w;
    const maxH = Math.max(80, bottom - top);
    frame.position.set(0, 0, 0);
    let d = 20;
    for (let i = 0; i < 3; i++) {
      const m = measure(d, w, h);
      d /= Math.min(maxW / (m.r - m.l), maxH / (m.b - m.t));
    }
    const m = measure(d, w, h);
    // Shift along the camera's right and up axes to centre the box in the band.
    const perPx = (2 * d * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / h;
    const dx = (w / 2 - (m.l + m.r) / 2) * perPx;
    const dy = ((top + bottom) / 2 - (m.t + m.b) / 2) * perPx;
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
    frame.position.addScaledVector(right, dx).addScaledVector(up, -dy);
  });

  stage.onFrame((_dt, t) => {
    rig.position.y = Math.sin(t * 0.55) * 0.12;
    plane.rotation.x = Math.sin(t * 0.38) * 0.1; // bank
    plane.rotation.z = Math.sin(t * 0.55 + 0.8) * 0.025; // pitch with the bob
    plane.rotation.y = HEADING + Math.sin(t * 0.38 - 0.6) * 0.05; // yaw follows the bank
  });
  stage.render();
}
