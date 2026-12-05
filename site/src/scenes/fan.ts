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

/** Spinner (nose cone) profile revolved about Z. */
function spinner(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i <= 24; i++) {
    const u = i / 24;
    const r = HUB * 1.02 * Math.sin((Math.PI / 2) * Math.pow(u, 0.62));
    pts.push(new THREE.Vector2(Math.max(r, 0.0001), 0.42 * (1 - u)));
  }
  const g = new THREE.LatheGeometry(pts, 64);
  g.rotateX(Math.PI / 2); // lathe Y -> Z
  return g;
}

/** The white spiral painted on real spinners (a rotation cue for ground crews). */
function spiral(): THREE.BufferGeometry {
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i <= 80; i++) {
    const u = i / 80;
    const r = HUB * 1.03 * Math.sin((Math.PI / 2) * Math.pow(u, 0.62));
    const a = u * Math.PI * 1.6;
    pts.push(new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), 0.425 * (1 - u) + 0.004));
  }
  return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 120, 0.009, 6, false);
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
  scene.environmentIntensity = 0.32;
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
    new THREE.MeshStandardMaterial({ color: 0x1c1e22, metalness: 0.85, roughness: 0.22 }),
  );
  rotor.add(cone);
  rotor.add(new THREE.Mesh(spiral(), new THREE.MeshBasicMaterial({ color: 0xf2f0eb })));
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
