import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { createStage } from "./stage";

const N_BLADES = 22;
const HUB = 0.3;
const TIP = 1.0;

/**
 * One wide-chord fan blade as a cambered, twisted surface. Local frame: the blade runs along
 * +Y (radius), the engine axis is Z (towards the viewer), rotation is about Z.
 */
function bladeGeometry(): THREE.BufferGeometry {
  const nu = 14; // chord
  const nv = 28; // span
  const pos: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j <= nv; j++) {
    const t = j / nv;
    const r = HUB + (TIP - HUB) * t;
    const chord = 0.36 + 0.1 * Math.sin(Math.PI * Math.min(1, t * 1.15));
    const twist = THREE.MathUtils.lerp(1.12, 0.36, Math.pow(t, 0.85)); // pitch angle, rad
    const sweep = 0.09 * t * t;
    for (let i = 0; i <= nu; i++) {
      const s = i / nu - 0.5;
      const camber = 0.07 * chord * (1 - 4 * s * s);
      const c = Math.cos(twist);
      const sn = Math.sin(twist);
      const x = s * chord * c - camber * sn + sweep;
      const z = s * chord * sn + camber * c;
      pos.push(x, r, z);
    }
  }
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i;
      const b = a + nu + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/**
 * Spinner (nose cone): an ogive that meets the hub with a short cylindrical skirt and ends in a
 * small rounded tip, revolved about Z. No painted marking, so it reads as hardware, not a glyph.
 */
function spinner(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [new THREE.Vector2(HUB * 1.04, -0.08), new THREE.Vector2(HUB * 1.04, 0.0)];
  const L = 0.56; // cone length along +Z
  for (let i = 1; i <= 32; i++) {
    const u = i / 32; // 0 at the base, 1 at the tip
    // tangent ogive: r = R * sqrt(1 - u^1.6), slightly blunted at the tip
    const r = HUB * 1.04 * Math.sqrt(Math.max(0, 1 - Math.pow(u, 1.6)));
    pts.push(new THREE.Vector2(Math.max(r, 0.0001), L * u));
  }
  // Base first (increasing y): LatheGeometry's normals then point outwards.
  const g = new THREE.LatheGeometry(pts, 72);
  g.rotateX(Math.PI / 2); // lathe Y -> Z: the tip points at the viewer (+Z)
  return g;
}

/** A thin ring where the spinner meets the blade roots. */
function spinnerSeam(): THREE.BufferGeometry {
  return new THREE.TorusGeometry(HUB * 1.045, 0.006, 6, 96);
}

/** Nacelle inlet: a rounded lip and the inner duct wall. */
function nacelle(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i <= 30; i++) {
    const a = Math.PI * (i / 30);
    pts.push(new THREE.Vector2(1.13 + 0.08 * Math.sin(a), 0.25 + 0.1 * Math.cos(a)));
  }
  pts.push(new THREE.Vector2(1.07, -0.9));
  const g = new THREE.LatheGeometry(pts.reverse(), 96);
  g.rotateX(Math.PI / 2);
  return g;
}

export function mountFan(el: HTMLElement, opts: { animate: boolean }): void {
  const stage = createStage(el, { animate: opts.animate, fov: 32 });
  const { scene, camera, renderer } = stage;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.55;
  scene.fog = new THREE.Fog(0x0a0a0b, 2.2, 5.2);

  const metal = new THREE.MeshStandardMaterial({
    color: 0x2b2e33,
    metalness: 0.92,
    roughness: 0.3,
    side: THREE.DoubleSide,
  });
  const dark = new THREE.MeshStandardMaterial({ color: 0x0d0e10, metalness: 0.4, roughness: 0.7 });

  const rotor = new THREE.Group();
  const blades = new THREE.InstancedMesh(bladeGeometry(), metal, N_BLADES);
  const m = new THREE.Matrix4();
  for (let k = 0; k < N_BLADES; k++) {
    m.makeRotationZ((k / N_BLADES) * Math.PI * 2);
    blades.setMatrixAt(k, m);
  }
  rotor.add(blades);
  const cone = new THREE.Mesh(
    spinner(),
    new THREE.MeshStandardMaterial({ color: 0x3b4048, metalness: 0.8, roughness: 0.3 }),
  );
  rotor.add(cone);
  rotor.add(
    new THREE.Mesh(spinnerSeam(), new THREE.MeshStandardMaterial({ color: 0x14161a, roughness: 0.6 })),
  );
  scene.add(rotor);

  // Core behind the fan (blocks the background) and the inlet.
  const core = new THREE.Mesh(new THREE.CircleGeometry(1.2, 64), dark);
  core.position.z = -0.55;
  scene.add(core);
  scene.add(new THREE.Mesh(nacelle(), metal.clone()));

  // Lights: cool key from upper left, faint mint rim from lower right.
  const key = new THREE.DirectionalLight(0xdfe6ee, 2.4);
  key.position.set(-2.2, 2.6, 2.4);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x5ef2c6, 1.3);
  rim.position.set(2.6, -1.8, 0.6);
  scene.add(rim);
  scene.add(new THREE.AmbientLight(0x9aa3ad, 0.15));

  // Close-up framing: desktop shows the fan off-centre to the right; phones centre it lower.
  const target = new THREE.Vector3();
  stage.onResize((w, h) => {
    const narrow = w / h < 0.9;
    if (narrow) {
      camera.position.set(0.05, -0.25, 3.35);
      target.set(0.05, -0.05, 0);
    } else {
      camera.position.set(-0.9, 0.35, 2.45);
      target.set(-0.42, 0.05, 0);
    }
    camera.lookAt(target);
  });

  rotor.rotation.z = 0.35;
  stage.onFrame((dt) => {
    rotor.rotation.z -= dt * 0.22;
  });
  stage.render();
}
