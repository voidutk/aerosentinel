import * as THREE from "three";

export interface Stage {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  /** Size of the drawing area in CSS pixels. */
  size: { w: number; h: number };
  /** Render one frame now. */
  render(): void;
  /** Called each frame while the container is on screen (animated mode only). */
  onFrame(fn: (dt: number, t: number) => void): void;
  /** Called after every resize. */
  onResize(fn: (w: number, h: number) => void): void;
}

/**
 * A renderer bound to a container: resizes with it, caps the pixel ratio, and runs its frame
 * loop only while the container is visible. With `animate = false` it renders on demand only
 * (reduced motion, or a scroll-driven scene that renders when the scroll moves).
 */
export function createStage(
  el: HTMLElement,
  opts: { fov?: number; animate: boolean; alpha?: boolean },
): Stage {
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: opts.alpha ?? true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
  renderer.setClearColor(0x000000, 0);
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(opts.fov ?? 35, 1, 0.05, 200);
  const size = { w: 1, h: 1 };
  const frameFns: ((dt: number, t: number) => void)[] = [];
  const resizeFns: ((w: number, h: number) => void)[] = [];
  const render = () => renderer.render(scene, camera);

  const resize = () => {
    const w = Math.max(1, el.clientWidth);
    const h = Math.max(1, el.clientHeight);
    if (w === size.w && h === size.h) return;
    size.w = w;
    size.h = h;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    resizeFns.forEach((fn) => fn(w, h));
    render();
  };
  new ResizeObserver(resize).observe(el);

  if (opts.animate) {
    const timer = new THREE.Timer();
    timer.connect(document);
    let visible = false;
    new IntersectionObserver(
      ([entry]) => {
        visible = entry.isIntersecting;
        renderer.setAnimationLoop(visible ? loop : null);
      },
      { rootMargin: "100px" },
    ).observe(el);
    function loop() {
      timer.update();
      const dt = Math.min(timer.getDelta(), 1 / 20);
      const t = timer.getElapsed();
      frameFns.forEach((fn) => fn(dt, t));
      render();
    }
  }

  resize();
  return {
    renderer,
    scene,
    camera,
    size,
    render,
    onFrame: (fn) => frameFns.push(fn),
    onResize: (fn) => {
      resizeFns.push(fn);
      fn(size.w, size.h);
    },
  };
}

/** White line art: edges of a geometry above a threshold angle. */
export function edges(geo: THREE.BufferGeometry, thresholdDeg = 20): THREE.BufferGeometry {
  const e = new THREE.EdgesGeometry(geo, thresholdDeg);
  geo.dispose();
  return e;
}

/** Revolve a (radius, axial) profile about the X axis (engine axis = X). */
export function lathe(profile: [number, number][], segments: number): THREE.BufferGeometry {
  const pts = profile.map(([r, x]) => new THREE.Vector2(r, x));
  const g = new THREE.LatheGeometry(pts, segments);
  g.rotateZ(-Math.PI / 2); // lathe axis Y -> X
  return g;
}
