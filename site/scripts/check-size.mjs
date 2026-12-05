// Fail the build if the deployed page would weigh more than 3 MB (every file in dist/).
import { readdirSync, statSync } from "node:fs";
import { join } from "node:path";

const LIMIT = 3 * 1024 * 1024;
const files = [];
(function walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else files.push([p, statSync(p).size]);
  }
})("dist");
const total = files.reduce((s, [, n]) => s + n, 0);
files.sort((a, b) => b[1] - a[1]);
for (const [p, n] of files.slice(0, 8)) console.log(`${(n / 1024).toFixed(0).padStart(6)} KB  ${p}`);
console.log(`total ${(total / 1024 / 1024).toFixed(2)} MB in ${files.length} files (limit 3 MB)`);
if (total > LIMIT) {
  console.error("page weight over 3 MB");
  process.exit(1);
}
