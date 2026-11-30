// Runs the built site in Node, with the real model in WebAssembly, and compares its answers with the
// ones that Python gave for the same held-out images. Nothing is published if they differ.
//   node scripts/check_site.mjs dist
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const dist = resolve(process.argv[2] ?? "dist"), site = `${dist}/site`;
const at = (f) => pathToFileURL(`${site}/${f}`).href;
const ort = await import(at("ort/ort.wasm.min.mjs"));
const { Index, identify, tensor, unit } = await import(at("core.js"));
ort.env.wasm.wasmPaths = at("ort/");
ort.env.wasm.numThreads = 1;
const manifest = JSON.parse(readFileSync(`${site}/data/manifest.json`, "utf8"));
const bytes = (f) => new Uint8Array(readFileSync(`${site}/data/${f}`));
const index = new Index(manifest, bytes(manifest.index.file).buffer);
const session = await ort.InferenceSession.create(bytes(manifest.model.file), { executionProviders: ["wasm"] });
const checks = JSON.parse(readFileSync(`${dist}/checks.json`, "utf8"));
let bad = checks.length ? 0 : 1, worst = 1, exact = 0;
for (const [i, c] of checks.entries()) {
  const x = new ort.Tensor("float32", tensor(new Uint8Array(Buffer.from(c.pixels, "base64"))), [1, 3, 224, 224]);
  const v = unit((await session.run({ pixel_values: x }, ["pooler_output"])).pooler_output.data);
  const cos = v.reduce((s, a, k) => s + a * c.vector[k], 0);
  worst = Math.min(worst, cos);
  // The search and the rules must agree exactly on the same vector; the model, almost exactly
  const same = identify(index, Float32Array.from(c.vector)), own = identify(index, v);
  const key = (r) => JSON.stringify([r.identification, r.identification_status, r.category, r.references.map((x) => x.source_id)]);
  if (key(same) !== key(c.result) || cos < 0.99) { bad++; console.error(`Image ${i} differs (cos ${cos.toFixed(4)}):`, key(same), key(c.result)); }
  exact += own.identification === c.result.identification && own.identification_status === c.result.identification_status;
}
console.log(`${checks.length - bad}/${checks.length} images agree with Python; lowest vector similarity ${worst.toFixed(4)}; same final answer ${exact}/${checks.length}`);
if (exact < checks.length - 1) { console.error("The model gives other answers in WebAssembly"); bad++; }
process.exit(bad ? 1 : 0);
