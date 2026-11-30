// Runs the model and the search outside the page, so that it never freezes.
import * as ort from "./ort/ort.wasm.min.mjs";
import { canvasIsFaithful } from "./canvas.js";
import { Index, identify, matchLabels, resize, searchLabels, tensor, unit } from "./core.js";

const MAX_PIXELS = 16e6;  // phones cannot draw larger canvases
let index, session, last = null;

async function cached(file, size, onBytes) {
  const url = new URL(`data/${file}`, self.location.href).href;
  // The name has the hash of the content: a stored copy never goes stale
  const store = await self.caches?.open("data-v1").catch(() => null);
  const hit = await store?.match(url).catch(() => null);
  if (hit) {
    const b = await hit.arrayBuffer();
    if (b.byteLength === size) { onBytes(size); return b; }
    await store.delete(url);
  }
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${file} could not be downloaded (${r.status})`);
  const out = new Uint8Array(size), reader = r.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error(`${file} is larger than expected`);
    out.set(value, at);
    at += value.length;
    onBytes(value.length);
  }
  if (at !== size) throw new Error("The download was interrupted: reload the page");
  await store?.put(url, new Response(out)).catch(() => {});  // private windows may refuse
  return out.buffer;
}

async function forget(keep) {
  const store = await self.caches?.open("data-v1").catch(() => null);
  for (const k of (await store?.keys().catch(() => [])) ?? []) if (!keep.some((f) => k.url.endsWith(`/${f}`))) await store.delete(k);
}

async function load(manifest, threads) {
  const { model, index: file } = manifest, total = model.bytes + file.bytes;
  const count = self.crossOriginIsolated && threads !== 1 ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let got = 0, sent = -1;
  const onBytes = (n) => {
    got += n;
    const percent = Math.floor((100 * got) / total);
    if (percent !== sent) self.postMessage({ type: "progress", percent: (sent = percent), total, threads: count });
  };
  const [weights, refs] = await Promise.all([cached(model.file, model.bytes, onBytes), cached(file.file, file.bytes, onBytes)]);
  index = new Index(manifest, refs);
  ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
  ort.env.wasm.numThreads = count;
  // WASM on purpose: the WebGPU backend returns wrong vectors for this model, without any error
  try {
    session = await ort.InferenceSession.create(new Uint8Array(weights), { executionProviders: ["wasm"] });
  } catch {
    throw new Error("This browser cannot run the model on the device: it is too old, or there is not enough memory.");
  }
  forget([model.file, file.file]);
  return { threads: ort.env.wasm.numThreads };
}

async function pixels(blob) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new Error("This browser cannot read that image. Try JPG, PNG or WebP (iPhone HEIC photos only open in Safari).");
  }
  let { width, height } = bitmap;
  const full = { width, height };
  if (Math.min(width, height) < 64) throw new Error(`The image is too small (${width}x${height}): at least 64x64 is needed`);
  const shrink = Math.min(1, Math.sqrt(MAX_PIXELS / (width * height)));
  width = Math.max(1, Math.round(width * shrink));
  height = Math.max(1, Math.round(height * shrink));
  const ctx = self.OffscreenCanvas && new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("This browser is too old to identify images on the device.");
  canvasIsFaithful(new OffscreenCanvas(8, 8).getContext("2d", { willReadFrequently: true }));
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return { ...full, rgb: resize(ctx.getImageData(0, 0, width, height).data, width, height) };
}

async function embed(rgb) {
  const out = await session.run({ pixel_values: new ort.Tensor("float32", tensor(rgb), [1, 3, 224, 224]) }, ["pooler_output"]);
  return unit(out.pooler_output.data);
}

const keepCategory = (c) => (c ? (i) => index.m.sources[index.source[i]].category === c : null);

const ACTIONS = {
  load: ({ manifest, threads }) => load(manifest, threads),
  async identify({ blob }) {
    const t0 = performance.now();
    const { rgb, width, height } = await pixels(blob);
    last = await embed(rgb);
    const result = identify(index, last);
    return { ...result, image: { width, height }, duration_ms: Math.round(performance.now() - t0) };
  },
  similar({ category }) {
    if (!last) throw new Error("Choose an image first");
    return { hits: index.neighbors(last, 24, keepCategory(category)) };
  },
  search({ query, category }) {
    const labels = matchLabels(index, query);
    return { labels, ...searchLabels(index, labels, 24, keepCategory(category)) };
  },
};

let queue = Promise.resolve();  // one at a time: the model and `last` are shared
self.onmessage = ({ data: { id, action, ...args } }) => {
  queue = queue.then(async () => {
    try {
      self.postMessage({ id, result: await ACTIONS[action](args) });
    } catch (e) {
      self.postMessage({ id, error: e?.message || String(e) });
    }
  });
};
