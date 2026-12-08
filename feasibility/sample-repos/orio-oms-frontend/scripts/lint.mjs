// "lint" check for this sample repo, with no dependencies.
// Rules: no console.log in src, no `var`, lines at most 120 characters.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";

function walk(dir) {
  return readdirSync(dir).flatMap((name) => {
    const full = join(dir, name);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

const problems = [];
for (const file of walk("src").filter((f) => /\.(ts|tsx)$/.test(f))) {
  readFileSync(file, "utf8").split("\n").forEach((line, i) => {
    const where = `${file}:${i + 1}`;
    if (/console\.log\(/.test(line)) problems.push(`${where}: no-console: remove console.log`);
    if (/\bvar\s+\w/.test(line)) problems.push(`${where}: no-var: use const or let`);
    if (line.length > 120) problems.push(`${where}: max-len: line is ${line.length} characters (max 120)`);
  });
}

if (problems.length) {
  console.error(`lint failed: ${problems.length} problem(s)`);
  for (const p of problems) console.error("  " + p);
  process.exit(1);
}
console.log("lint ok");
