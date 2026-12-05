import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import { config, demoHref, DEMO_URL_PLACEHOLDER } from "./src/config";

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
 * Fill {{data:path}} and {{config:KEY}} placeholders in index.html at build time, so every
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
      return html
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
