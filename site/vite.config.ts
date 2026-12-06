import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import { coverageChart, driftChart, policyChart } from "./src/charts.ts";
import { config, demoHref, DEMO_URL_PLACEHOLDER } from "./src/config.ts";

type Json = Record<string, unknown>;

/** Look up `a.b.0.c` in the generated data (site/data.json, written by scripts/make_site_data.py). */
function lookup(data: Json, path: string): unknown {
  return path.split(".").reduce<unknown>((cur, key) => {
    if (cur === null || typeof cur !== "object") throw new Error(`data.json: no ${path}`);
    const next = (cur as Json)[key];
    if (next === undefined) throw new Error(`data.json: no ${path}`);
    return next;
  }, data);
}

/**
 * Fill {{data:path}}, {{chart:name}} and {{config:KEY}} placeholders in index.html at build time, so every
 * number is in the static HTML (no hand-typed values, no layout shift, readable without JS).
 * A missing key fails the build.
 */
function siteData(): Plugin {
  return {
    name: "aerosentinel-site-data",
    transformIndexHtml: {
      order: "pre",
      handler(html) {
      const data = JSON.parse(readFileSync(resolve(import.meta.dirname, "data.json"), "utf8")) as Json;
      const cfg: Record<string, string> = {
        DEMO_HREF: demoHref(),
        REPO_URL: config.REPO_URL,
        AIRLINER_CREDIT: config.AIRLINER_CREDIT ?? "",
      };
      if (config.DEMO_URL === DEMO_URL_PLACEHOLDER) {
        console.warn(
          "\n[site] DEMO_URL is still the placeholder (site/src/config.ts): demo buttons point to the README.\n",
        );
      }
      const charts = lookup(data, "charts") as Json;
      const draw: Record<string, () => string> = {
        coverage: () => coverageChart(charts.coverage as Parameters<typeof coverageChart>[0]),
        drift: () => driftChart(charts.drift as Parameters<typeof driftChart>[0]),
        policy: () => policyChart(charts.policy as Parameters<typeof policyChart>[0]),
      };
      return html
        .replace(/\{\{chart:(\w+)\}\}/g, (_, k: string) => {
          if (!(k in draw)) throw new Error(`chart: no ${k}`);
          return draw[k]();
        })
        .replace(/\{\{data:([\w.]+)\}\}/g, (_, p: string) => String(lookup(data, p)))
        .replace(/\{\{config:(\w+)\}\}/g, (_, k: string) => {
          if (!(k in cfg)) throw new Error(`config: no ${k}`);
          return cfg[k];
        });
      },
    },
  };
}

export default defineConfig({
  base: "/aerosentinel/",
  plugins: [siteData()],
  build: { target: "es2022", assetsInlineLimit: 0, chunkSizeWarningLimit: 800 },
});
