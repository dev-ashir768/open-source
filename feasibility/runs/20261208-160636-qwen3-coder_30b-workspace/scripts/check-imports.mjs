// "build" check for this sample repo, with no dependencies (no npm install needed).
// Verifies that every relative import points at a real file and that every
// named import is actually exported by that file. Catches broken renames.
import { readFileSync, readdirSync, existsSync, statSync } from "node:fs";
import { join, dirname, relative } from "node:path";

const SRC = "src";
const EXTENSIONS = [".tsx", ".ts", "/index.tsx", "/index.ts"];

function walk(dir) {
  return readdirSync(dir).flatMap((name) => {
    const full = join(dir, name);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

function resolveImport(fromFile, spec) {
  const base = join(dirname(fromFile), spec);
  for (const ext of ["", ...EXTENSIONS]) {
    const candidate = base + ext;
    if (existsSync(candidate) && statSync(candidate).isFile()) return candidate;
  }
  return null;
}

function exportsOf(file) {
  const text = readFileSync(file, "utf8");
  const names = new Set();
  for (const m of text.matchAll(/export\s+(?:default\s+)?(?:async\s+)?(?:function|const|let|class|type|interface)\s+(\w+)/g)) {
    names.add(m[1]);
  }
  for (const m of text.matchAll(/export\s*\{([^}]*)\}/g)) {
    for (const part of m[1].split(",")) {
      const name = part.trim().split(/\s+as\s+/).pop();
      if (name) names.add(name);
    }
  }
  return names;
}

const errors = [];
const files = walk(SRC).filter((f) => /\.(ts|tsx)$/.test(f));
for (const file of files) {
  const text = readFileSync(file, "utf8");
  for (const m of text.matchAll(/import\s+(?:(\w+)\s*,?\s*)?(?:\{([^}]*)\})?\s*from\s*["'](\.[^"']*)["']/g)) {
    const [, , named, spec] = m;
    const target = resolveImport(file, spec);
    if (!target) {
      errors.push(`${file}: cannot resolve import "${spec}"`);
      continue;
    }
    if (named) {
      const available = exportsOf(target);
      for (const part of named.split(",")) {
        const name = part.trim().split(/\s+as\s+/)[0];
        if (name && !available.has(name)) {
          errors.push(`${file}: "${name}" is not exported by ${relative(".", target)}`);
        }
      }
    }
  }
}

if (errors.length) {
  console.error(`build failed: ${errors.length} error(s)`);
  for (const e of errors) console.error("  " + e);
  process.exit(1);
}
console.log(`build ok: ${files.length} files, all imports resolve`);
