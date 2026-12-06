import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import { config } from "./config";
import type { EngineScene } from "./scenes/engine";

gsap.registerPlugin(ScrollTrigger);

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const motion = !reduced;
document.documentElement.classList.toggle("rm", reduced);

const $ = <T extends Element = HTMLElement>(s: string, root: ParentNode = document) =>
  root.querySelector(s) as T;
const $$ = <T extends Element = HTMLElement>(s: string, root: ParentNode = document) =>
  Array.from(root.querySelectorAll(s)) as T[];

/** Mount a three.js scene when its container comes near the viewport (code-split). */
function whenNear(el: Element, margin: string, fn: () => void): void {
  const io = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        fn();
      }
    },
    { rootMargin: margin },
  );
  io.observe(el);
}

/* ---------- Smooth scroll ---------- */
let lenis: Lenis | null = null;
if (motion) {
  lenis = new Lenis({ lerp: 0.11, wheelMultiplier: 0.95 });
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.add((t) => lenis!.raf(t * 1000));
  gsap.ticker.lagSmoothing(0);
}
$$<HTMLAnchorElement>('a[href^="#"]').forEach((a) =>
  a.addEventListener("click", (ev) => {
    const id = a.getAttribute("href")!;
    const target = id === "#top" ? document.body : $(id);
    if (!target) return;
    ev.preventDefault();
    if (lenis) lenis.scrollTo(target as HTMLElement, { duration: 1.4 });
    else target.scrollIntoView();
    history.replaceState(null, "", id);
  }),
);

/* ---------- 1 Hero ---------- */
const fanEl = $(".hero__canvas");
/**
 * True when WebGL runs on a software rasteriser (SwiftShader, llvmpipe: no GPU, as in headless
 * test browsers and some VMs). There the hero keeps its static poster image instead of a live
 * render, and the other scenes draw static frames, so the page stays responsive.
 */
function softwareGL(): boolean {
  if (new URLSearchParams(location.search).has("gl")) return false; // ?gl forces WebGL
  try {
    const gl = document.createElement("canvas").getContext("webgl");
    if (!gl) return true;
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const name = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return /swiftshader|llvmpipe|software|basic render/i.test(name);
  } catch {
    return true;
  }
}
let soft = false;
const startFan = () => {
  soft = softwareGL();
  if (soft) return;
  import("./scenes/fan").then(({ mountFan }) => {
    mountFan(fanEl, { animate: motion });
    gsap.from(fanEl.querySelector("canvas"), { autoAlpha: 0, duration: motion ? 1.6 : 0, ease: "power2.out" });
  });
};
// After load and idle: the poster is the first paint, the live fan replaces it.
window.addEventListener("load", () => {
  if ("requestIdleCallback" in window) requestIdleCallback(startFan, { timeout: 1500 });
  else setTimeout(startFan, 300);
});

if (motion) {
  const tl = gsap.timeline({
    scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true },
  });
  tl.to(".hero__l1", { xPercent: -6, ease: "none" }, 0)
    .to(".hero__l2", { xPercent: 8, ease: "none" }, 0)
    .to(".hero__canvas", { scale: 1.08, autoAlpha: 0.35, ease: "none" }, 0);
}

/* ---------- 2 Scroll reveal: grey -> paper, word by word ---------- */
const revealEl = $("[data-reveal]");
const words = revealEl.textContent!.trim().split(/\s+/);
revealEl.innerHTML = words.map((w) => `<span class="w">${w}</span>`).join(" ");
if (motion) {
  gsap.to($$(".w", revealEl), {
    color: "#f2f0eb",
    stagger: 0.12,
    ease: "none",
    scrollTrigger: { trigger: revealEl, start: "top 78%", end: "bottom 42%", scrub: true },
  });
}

/* ---------- 3 Tag network ---------- */
const stageEl = $(".net__stage");
const svg = $<SVGSVGElement>(".net__lines");
const centre = $(".net__centre");
const tags = $$(".tag");
const RING: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [4, 5],
  [5, 6],
  [3, 6],
];
const NS = "http://www.w3.org/2000/svg";
const spokes = tags.map(() => svg.appendChild(document.createElementNS(NS, "line")));
const ring = RING.map(() => {
  const l = svg.appendChild(document.createElementNS(NS, "line"));
  l.classList.add("ring");
  return l;
});
const dots = tags.map(() => {
  const c = svg.appendChild(document.createElementNS(NS, "circle"));
  c.setAttribute("r", "2.5");
  return c;
});

function centreOf(el: Element, base: DOMRect) {
  const r = el.getBoundingClientRect();
  return { x: r.left - base.left + r.width / 2, y: r.top - base.top + r.height / 2, w: r.width, h: r.height };
}
function drawNetwork() {
  const base = stageEl.getBoundingClientRect();
  const c = centreOf(centre, base);
  const pts = tags.map((t) => centreOf(t, base));
  pts.forEach((p, i) => {
    // end the spoke on the centre text's box, padded
    const dx = p.x - c.x;
    const dy = p.y - c.y;
    const hw = c.w / 2 + 18;
    const hh = c.h / 2 + 18;
    const k = Math.min(hw / Math.abs(dx || 1e-6), hh / Math.abs(dy || 1e-6), 1);
    const ex = c.x + dx * k;
    const ey = c.y + dy * k;
    const l = spokes[i];
    l.setAttribute("x1", String(p.x));
    l.setAttribute("y1", String(p.y));
    l.setAttribute("x2", String(ex));
    l.setAttribute("y2", String(ey));
    dots[i].setAttribute("cx", String(ex));
    dots[i].setAttribute("cy", String(ey));
  });
  RING.forEach(([a, b], i) => {
    ring[i].setAttribute("x1", String(pts[a].x));
    ring[i].setAttribute("y1", String(pts[a].y));
    ring[i].setAttribute("x2", String(pts[b].x));
    ring[i].setAttribute("y2", String(pts[b].y));
  });
}
drawNetwork();
new ResizeObserver(drawNetwork).observe(stageEl);
document.fonts?.ready.then(drawNetwork);

if (motion) {
  const lines = [...spokes, ...ring];
  lines.forEach((l) => l.setAttribute("pathLength", "1"));
  gsap.set(lines, { strokeDasharray: 1, strokeDashoffset: 1 });
  gsap.set(tags, { autoAlpha: 0, y: 14 });
  gsap.set(dots, { autoAlpha: 0 });
  // Starts as soon as the section's heading is on screen, and each spoke draws with its tag,
  // so there is no empty stretch between the heading and the network.
  ScrollTrigger.create({
    trigger: ".net",
    start: "top 82%",
    once: true,
    onEnter: () => {
      const tl = gsap.timeline();
      tl.to(tags, { autoAlpha: 1, y: 0, duration: 0.7, stagger: 0.08, ease: "power3.out" })
        .to(spokes, { strokeDashoffset: 0, duration: 1.0, stagger: 0.08, ease: "power2.inOut" }, 0)
        .to(dots, { autoAlpha: 1, duration: 0.3, stagger: 0.08 }, 0.6)
        .to(ring, { strokeDashoffset: 0, duration: 1.3, stagger: 0.05, ease: "power1.inOut" }, 0.4)
        .add(() => {
          lines.forEach((l) => l.removeAttribute("pathLength"));
          gsap.set(spokes, { clearProps: "strokeDasharray,strokeDashoffset" });
          gsap.set(ring, { strokeDasharray: "2 5", strokeDashoffset: 0 });
        });
      // slow float: tags drift a few pixels, lines follow
      tags.forEach((t, i) =>
        gsap.to(t, {
          y: i % 2 ? 6 : -6,
          x: i % 3 ? 4 : -4,
          duration: 3.2 + i * 0.37,
          repeat: -1,
          yoyo: true,
          ease: "sine.inOut",
          delay: 1.2,
        }),
      );
    },
  });
  let netOn = false;
  ScrollTrigger.create({ trigger: stageEl, start: "top bottom", end: "bottom top", onToggle: (s) => (netOn = s.isActive) });
  gsap.ticker.add(() => {
    if (netOn) drawNetwork();
  });
}

/* ---------- 4 Pinned exploded engine ---------- */
const engineSec = $(".engine");
const enginePin = $(".engine__pin");
const steps = $$(".step");
const bigWords = $$(".engine__word span");
const dotsEls = $$(".engine__dots li");
const numEl = $(".engine__num");
let engine: EngineScene | null = null;
let progress = 0;
let current = 0;

const ease = (x: number) => x * x * (3 - 2 * x);
const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
/**
 * Scroll progress q (0..1 over the pin) to the scene: assembled at the start of step 01, the
 * parts separate along the axis through late step 01 and step 02 (q 0.10-0.40), then keep
 * opening a little through steps 03-04 so the scroll always moves something. Labels fade in
 * early in step 01 and stay.
 */
function engineState(q: number) {
  const explode = ease(clamp01((q - 0.1) / 0.3)) + 0.18 * clamp01((q - 0.4) / 0.6);
  return { explode, orbit: q, labels: clamp01((q - 0.03) / 0.06) };
}
function applyEngine() {
  if (!engine) return;
  const s = engineState(progress);
  engine.set(s.explode, s.orbit);
  engine.setLabels(s.labels);
}

function showStep(i: number) {
  if (i === current) return;
  const prev = current;
  current = i;
  numEl.textContent = String(i + 1).padStart(2, "0");
  dotsEls.forEach((d, k) => d.classList.toggle("on", k === i));
  const dir = i > prev ? 1 : -1;
  steps.forEach((s, k) => s.classList.toggle("is-active", k === i));
  gsap.fromTo(steps[i], { autoAlpha: 0, y: 24 * dir }, { autoAlpha: 1, y: 0, duration: 0.6, ease: "power3.out" });
  gsap.to(steps[prev], { autoAlpha: 0, y: -24 * dir, duration: 0.35, ease: "power2.in" });
  gsap.to(bigWords[prev], { yPercent: -100 * dir, autoAlpha: 0, duration: 0.6, ease: "power3.inOut" });
  gsap.fromTo(
    bigWords[i],
    { yPercent: 100 * dir, autoAlpha: 1 },
    { yPercent: 0, autoAlpha: 1, duration: 0.7, ease: "power3.inOut" },
  );
  const hot = { h: i === 2 ? 0 : 1 };
  if ((prev === 2) !== (i === 2) && engine) {
    const e = engine;
    gsap.to(hot, { h: i === 2 ? 1 : 0, duration: 0.6, ease: "power2.out", onUpdate: () => e.setHot(hot.h) });
  }
}

// Test hook: a snapshot of the engine scene (component positions, labels, keep-out areas).
Object.defineProperty(window, "__engineState", {
  configurable: true,
  get: () => ({ mounted: engine !== null, progress, step: current + 1, ...(engine?.debug() ?? {}) }),
});
ScrollTrigger.addEventListener("refresh", () => engine?.refreshLayout());

whenNear(engineSec, "120% 0px", () =>
  import("./scenes/engine").then(({ mountEngine }) => {
    engine = mountEngine($(".engine__canvas"), $(".engine__labels"));
    if (motion) {
      applyEngine();
      if (current === 2) engine.setHot(1);
    } else {
      engine.set(1, 0.35);
      engine.setHot(0);
    }
  }),
);

if (motion) {
  gsap.set(bigWords.slice(1), { yPercent: 100, autoAlpha: 0 });
  ScrollTrigger.create({
    trigger: engineSec,
    pin: enginePin,
    start: "top top",
    end: () => `+=${window.innerHeight * 3.2}`,
    scrub: true,
    anticipatePin: 1,
    onUpdate: (self) => {
      progress = self.progress;
      applyEngine();
      showStep(Math.min(3, Math.floor(progress * 4 * 0.999 + 0.0001)));
    },
  });
}

/* ---------- 5 White interlude: cards float at different speeds ---------- */
if (motion) {
  const mm = gsap.matchMedia();
  mm.add("(min-width: 1101px)", () => {
    $$(".card").forEach((card) => {
      const speed = Number(card.dataset.speed ?? 0);
      gsap.fromTo(
        card,
        { yPercent: -speed * 2.2 },
        {
          yPercent: speed * 2.2,
          ease: "none",
          scrollTrigger: { trigger: ".honest", start: "top bottom", end: "bottom top", scrub: true },
        },
      );
    });
  });
}

/* Nav brand turns ink while the light section sits under it. */
ScrollTrigger.create({
  trigger: ".honest",
  start: "top 40px",
  end: "bottom 40px",
  toggleClass: { targets: ".nav", className: "nav--light" },
});

/* ---------- 6 Big numbers: count up once ---------- */
if (motion) {
  $$("[data-count]").forEach((el) => {
    const final = el.textContent!.trim();
    const target = Number(final);
    if (!Number.isFinite(target)) return;
    const decimals = (final.split(".")[1] ?? "").length;
    const obj = { v: 0 };
    el.textContent = (0).toFixed(decimals);
    ScrollTrigger.create({
      trigger: el.closest(".num")!,
      start: "top 85%",
      once: true,
      onEnter: () =>
        gsap.to(obj, {
          v: target,
          duration: 1.6,
          ease: "power3.out",
          onUpdate: () => (el.textContent = obj.v.toFixed(decimals)),
          onComplete: () => (el.textContent = final),
        }),
    });
  });
}

/* ---------- 7 Closing airliner ---------- */
if (motion) {
  // Clouds drift a little against the scroll, at their own depths.
  $$<SVGGElement>(".sky__cloud").forEach((g) => {
    const d = Number(g.dataset.drift ?? 0);
    gsap.fromTo(
      g,
      { x: -d },
      { x: d, ease: "none", scrollTrigger: { trigger: ".close", start: "top bottom", end: "bottom top", scrub: true } },
    );
  });
}
const credit = $(".close__credit");
if (config.AIRLINER_GLB && config.AIRLINER_CREDIT) credit.textContent = config.AIRLINER_CREDIT;
whenNear($(".close"), "80% 0px", () =>
  import("./scenes/airliner").then(({ mountAirliner }) =>
    mountAirliner($(".close__canvas"), {
      animate: motion && !soft,
      glb: config.AIRLINER_GLB ? `${import.meta.env.BASE_URL}${config.AIRLINER_GLB}` : null,
    }),
  ),
);

window.addEventListener("load", () => ScrollTrigger.refresh());
