// Reads cases from stdin, runs web/core.js and prints what it answered (see tests/test_web.py).
//   node tests/web_parity.mjs <folder of the exported index>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Index, canonical, identify, matchLabels, resize, searchLabels } from "../web/core.js";

const folder = process.argv[2], cases = JSON.parse(readFileSync(0, "utf8"));
const manifest = JSON.parse(readFileSync(join(folder, "manifest.json"), "utf8"));
const bytes = readFileSync(join(folder, manifest.index.file));
const index = new Index(manifest, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const b64 = (s) => new Uint8Array(Buffer.from(s, "base64"));
console.log(JSON.stringify({
  results: (cases.vectors ?? []).map((v) => identify(index, Float32Array.from(v))),
  neighbors: (cases.vectors ?? []).map((v) => index.neighbors(Float32Array.from(v), 50)),
  resized: (cases.images ?? []).map(({ rgba, width, height }) => Buffer.from(resize(b64(rgba), width, height)).toString("base64")),
  canonical: (cases.names ?? []).map(canonical),
  families: (cases.names ?? []).map((n) => index.vocabulary.family(n)),
  search: (cases.queries ?? []).map((q) => { const labels = matchLabels(index, q); return { labels, ...searchLabels(index, labels, 6) }; }),
}));
