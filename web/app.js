import { pagePixels } from "./canvas.js";
import * as qwen from "./qwen.js";

const $ = (id) => document.getElementById(id);
const STATUS = { confirmed: "Confirmed", probable: "Likely", unidentifiable: "Not identified" };
const CATEGORY = { object_photo: "photo", document: "document", screenshot: "screenshot", diagram: "diagram", equipment: "tools",
  electronic_component: "electronic component", ambiguous: "unclear" };
const CANNOT_RUN = "This browser cannot run the model on the device";  // the same text as in worker.js
const TOO_OLD = "This browser cannot identify images on the device. Update it or use another one.";

/** Builds elements with text nodes only: nothing that comes from data can become markup. */
function h(tag, props = {}, ...children) {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}
const badge = (s) => h("span", { className: `badge ${s in STATUS ? s : "unidentifiable"}` }, STATUS[s] ?? "Not identified");
const list = (xs, className = "") => h("ul", { className }, xs.map((x) => h("li", {}, x)));
const link = (url, text) => /^https:\/\/huggingface\.co\//.test(url ?? "") ? h("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, text) : "";
const error = (e) => h("p", { className: "error" }, e.message);
const mb = (n) => Math.round(n / 1e6);

// ---------------------------------------------------------------- Worker

let worker = null, calls = 0;
const pending = new Map();

function stopWorker(reason) {
  worker?.terminate();
  worker = null;  // the next call starts another one
  for (const p of pending.values()) p.reject(new Error(reason));
  pending.clear();
}

function startWorker() {
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      $("bar").hidden = data.percent >= 100;
      $("bar").value = data.percent;
      $("status").textContent = data.percent < 100 ? `Preparing: ${data.percent}% of ${mb(data.total)} MB` : "Starting the model…";
      clearTimeout(starting);
      if (data.percent >= 100 && data.threads > 1) starting = setTimeout(() => stopWorker(`${CANNOT_RUN}: it took too long to start.`), START);
      return;
    }
    const p = pending.get(data.id);
    pending.delete(data.id);
    data.error ? p?.reject(new Error(data.error)) : p?.resolve(data.result);
  };
  worker.onerror = () => { loading = null; stopWorker(TOO_OLD); };
}

const call = (action, args = {}) => new Promise((resolve, reject) => {
  if (!globalThis.Worker || !globalThis.WebAssembly) return reject(new Error(TOO_OLD));
  if (!worker) startWorker();
  const id = ++calls;
  pending.set(id, { resolve, reject });
  worker.postMessage({ id, action, ...args });
});

const manifest = fetch("data/manifest.json", { cache: "no-cache" }).then((r) => {
  if (!r.ok) throw new Error(`The site could not be loaded (${r.status})`);
  return r.json();
});

// Chrome 112 and older never finish starting several threads, and phones with little memory may refuse them.
// Then it starts again with one, and remembers it.
const START = 15_000;
const oneThread = { get: () => { try { return localStorage.getItem("threads") === "1"; } catch { return false; } },
  set: () => { try { localStorage.setItem("threads", "1"); } catch { /* private window */ } } };
let loading = null, starting = null;

async function start(m) {
  if (globalThis.crossOriginIsolated && !oneThread.get()) {
    try {
      return await call("load", { manifest: m });
    } catch (e) {
      if (!e.message.startsWith(CANNOT_RUN)) throw e;  // a failed download has nothing to do with threads
      stopWorker(e.message);
    } finally {
      clearTimeout(starting);
    }
    const r = await call("load", { manifest: m, threads: 1 });
    oneThread.set();
    return r;
  }
  return call("load", { manifest: m, threads: 1 });
}

function load() {
  return loading ??= manifest.then(start).then((r) => {
    $("bar").hidden = true;
    $("status").textContent = "Ready. Everything runs on this device.";
    return r;
  }).catch((e) => { loading = null; $("bar").hidden = true; $("status").textContent = ""; throw e; });
}

// ---------------------------------------------------------------- References

/** Reference images come from Hugging Face, one by one and only on request. */
async function thumbnail(ref) {
  const m = ref.source_id.match(/^hf:(.+)\/([^/]+)\/([^/]+)\/(\d+)$/);
  const q = new URLSearchParams({ dataset: m[1], config: m[2], split: m[3], offset: m[4], length: "1" });
  const r = await fetch(`https://datasets-server.huggingface.co/rows?${q}`);
  if (!r.ok) throw new Error(r.status);
  const cell = Object.values((await r.json()).rows[0].row).find((c) => /^https:/.test(c?.src ?? ""));
  return h("img", { crossOrigin: "anonymous", alt: `Reference: ${ref.labels.join(", ")}`, src: cell.src });  // in this order: CORS first
}

function references(refs) {
  const cards = refs.map((r) => h("div", { className: "ref" }, h("div", {}, r.ref ? `${r.ref}: ` : "", r.labels.join(", ")),
    h("div", { className: "muted" }, r.similarity ? `similarity ${r.similarity.toFixed(2)} · ` : "", link(r.link, r.dataset))));
  const show = h("button", { type: "button" }, "Show the reference images");
  show.onclick = async () => {
    show.remove();
    let failed = 0;
    for (let i = 0; i < refs.length; i += 4) {  // a few at a time: the free service limits the requests
      await Promise.all(refs.slice(i, i + 4).map((r, k) => thumbnail(r).then((img) => cards[i + k].prepend(img)).catch(() => failed++)));
    }
    if (failed) box.append(h("p", { className: "muted" }, `${failed} could not be loaded. Use the links.`));
  };
  const box = h("div", {}, h("div", { className: "refs" }, cards), h("div", { className: "row" }, show));
  return box;
}

// ---------------------------------------------------------------- Answer

function answer(j) {
  const others = (j.objects ?? []).filter((o) => o.name !== j.identification);
  const out = h("div", {}, badge(j.identification_status),
    h("p", { className: "answer" }, j.abstained ? "Not enough evidence to identify this image" : j.identification),
    j.more_specific && j.more_specific !== j.identification && h("p", {}, "More specifically, it is likely to be ", h("b", {}, j.more_specific), "."),
    j.description && h("p", {}, j.description));
  if (j.justification?.length) out.append(h("h3", {}, "Why"), list(j.justification));
  if (j.abstained) out.append(h("p", {}, "Nothing in the references supports a name well enough. Closest candidates, none of them reliable: ",
    j.evidence.candidates.slice(0, 3).map((c) => c.label).join(", ") + "."));
  if (j.visible_features?.length) out.append(h("h3", {}, "Visible features"), list(j.visible_features));
  if (others.length) out.append(h("h3", {}, "Also supported"), list(others.map((o) => [badge(o.identification_status), o.name,
    o.model_or_part_number && h("code", {}, o.model_or_part_number),
    o.visible_features?.length ? h("span", { className: "muted" }, o.visible_features.join(", ")) : ""]), "objects"));
  if (j.visible_text?.length) out.append(h("h3", {}, "Visible text"), list(j.visible_text));
  if (j.uncertainties?.length) out.append(h("h3", {}, "Cannot be determined"), list(j.uncertainties));
  if (j.grounding_checks?.length) out.append(h("h3", {}, "Automatic corrections"), list(j.grounding_checks));
  if (j.references?.length) out.append(h("h3", {}, "Closest references, at most two of each kind"), references(j.references));
  out.append(h("details", {}, h("summary", {}, "Technical details"),
    h("p", { className: "muted" }, `Category: ${CATEGORY[j.category] ?? j.category}. ${((j.duration_ms ?? 0) / 1000).toFixed(1)} s.`),
    h("pre", {}, JSON.stringify(j, null, 2))));
  return out;
}

let current = null, turn = 0;
async function send(file) {
  if (!file) return;
  const mine = ++turn;
  current = file;
  $("out").hidden = false;
  resetExplanation();
  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("size").textContent = "";
  $("result").replaceChildren(h("p", { className: "muted" }, "Identifying…"));
  try {
    await load();
    const j = (await call("identify", { blob: file })) ?? (await call("identify", { image: await pagePixels(file) }));
    if (mine !== turn) return;  // another image was chosen meanwhile
    $("size").textContent = `${j.image.width} × ${j.image.height}`;
    $("result").replaceChildren(answer(j));
    $("like").hidden = false;
  } catch (e) {
    if (mine !== turn) return;
    const alternative = await manifest.then(qwen.available, () => false);
    $("result").replaceChildren(error(e), ...(alternative ? [h("p", { className: "muted" }, "You can still connect to Qwen, which does not depend on this device.")] : []));
  }
}

// ---------------------------------------------------------------- Qwen (optional; the photo leaves the device)

const OFF = "Optional. Qwen2.5-VL describes the photo and reads its text, and the evidence still decides what is confirmed. It runs on a free Hugging Face Space, so a reduced copy of the photo leaves this device, but only when you press “Explain with Qwen”. About three explanations per day.";
const QWEN = {
  off: ["Not connected", "unidentifiable", "Connect to Qwen"],
  connecting: ["Connecting…", "probable", "Cancel"],
  on: ["Connected", "confirmed", "Disconnect"],
  failed: ["Not available", "unidentifiable", "Try again"],
};
let qwenLink = "off", connecting = null, asking = null;

function setQwen(state, text) {
  qwenLink = state;
  const [label, look, action] = QWEN[state];
  $("qwenState").textContent = label;
  $("qwenState").className = `badge ${look}`;
  $("qwenText").textContent = text;
  $("qwenButton").textContent = action;
  $("ask").hidden = state !== "on";
  $("askConnect").hidden = state === "on";
  $("askConnect").disabled = state === "connecting";
  $("askConnect").textContent = state === "connecting" ? "Connecting to Qwen…" : "Connect to Qwen to explain this photo";
}

async function connectQwen() {
  const mine = connecting = new AbortController();
  setQwen("connecting", "Connecting. No image is sent.");
  try {
    await qwen.connect(await manifest, mine.signal, () => {
      if (mine === connecting) $("qwenText").textContent = "Qwen is asleep and is waking up. It takes a few minutes; you can keep using the page.";
    });
    if (mine === connecting) setQwen("on", "Choose a photo and press “Explain with Qwen”. Nothing is sent before that.");
  } catch (e) {
    if (mine === connecting) setQwen("failed", e.message);
  }
}

function disconnectQwen() {
  connecting?.abort();
  connecting = null;
  asking?.abort();
  setQwen("off", OFF);
}

function resetExplanation() {
  asking?.abort();
  asking = null;
  $("explained").replaceChildren();
  $("send").disabled = false;
}

async function askQwen() {
  const mine = asking = new AbortController();
  $("send").disabled = true;
  $("explained").replaceChildren(h("p", { className: "notice" }, "Asking Qwen. It may take a minute…"));
  let shown;
  try {
    shown = answer(await qwen.explain(await manifest, current, $("question").value, mine.signal));
  } catch (e) {
    shown = error(mine.signal.aborted ? new Error("Cancelled.") : e);
  }
  if (mine !== asking) return;  // another photo was chosen meanwhile
  $("explained").replaceChildren(shown);
  $("send").disabled = false;
}

$("qwenButton").addEventListener("click", () => (qwenLink === "on" || qwenLink === "connecting" ? disconnectQwen() : connectQwen()));
$("askConnect").addEventListener("click", connectQwen);
$("send").addEventListener("click", askQwen);
setQwen("off", OFF);

// ---------------------------------------------------------------- Search

async function showHits(title, action, args) {
  $("hits").replaceChildren(h("p", { className: "notice" }, "Searching…"));
  try {
    await load();
    const r = await call(action, { ...args, category: $("cat").value });
    if (!r.hits.length) return $("hits").replaceChildren(h("p", { className: "notice" }, r.labels && !r.labels.length
      ? "That is not one of the names that the index knows. Try a more general one." : "No results in this category."));
    const text = action === "search" ? `${r.total.toLocaleString("en")} references of ${r.labels.slice(0, 6).join(", ")}${r.labels.length > 6 ? "…" : ""}` : title;
    $("hits").replaceChildren(h("p", { className: "notice" }, text), references(r.hits));
  } catch (e) {
    $("hits").replaceChildren(error(e));
  }
}
$("searchForm").addEventListener("submit", (e) => { e.preventDefault(); showHits("", "search", { query: $("q").value }); });
$("like").addEventListener("click", () => showHits("The closest references. Being listed does not confirm that they show the same thing.", "similar", {}));

// ---------------------------------------------------------------- Input and start

$("file").addEventListener("change", (e) => { send(e.target.files[0]); e.target.value = ""; });
const drop = $("drop");
addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) drop.classList.remove("over"); });
addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); send(e.dataTransfer.files[0]); });
addEventListener("paste", (e) => send([...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"))));

const percent = (x) => `${(100 * x).toFixed(0)}%`;
manifest.then(async (m) => {
  $("labels").append(...m.labels.map((x) => h("option", { value: x })));
  $("metrics").append(...[
    `${m.count.toLocaleString("en")} reference images and ${m.labels.length.toLocaleString("en")} names`,
    `Measured on ${m.metrics.images} images that are not in the index:`,
    `the first answer is right ${percent(m.metrics.top1_accuracy)} of the time`,
    `${percent(m.metrics.confirmed_precision)} of what is marked as confirmed is right, and ${percent(m.metrics.images_with_confirmed)} of the images get something confirmed`,
    `for things it has never seen, it confirms something wrong ${percent(m.metrics.open_set_false_confirmed)} of the time`,
  ].map((x) => h("li", {}, x)));
  $("datasets").append(...Object.values(m.datasets).map((d) => h("li", {}, link(`https://huggingface.co/datasets/${d.dataset}`, d.dataset),
    ` (${d.images.toLocaleString("en")} references)`)));
  $("built").textContent = `Index built on ${m.built.slice(0, 10)}. Model: SigLIP2 base, Google, Apache 2.0.`;
  for (const id of ["privacyExplain", "qwen", "explain"]) $(id).hidden = !qwen.available(m);
  const files = [m.model, m.index];
  const store = await globalThis.caches?.open("data-v1").catch(() => null);
  const have = await Promise.all(files.map((f) => store?.match(new URL(`data/${f.file}`, location.href).href)));
  if (have.every(Boolean)) load().catch((e) => { $("status").textContent = e.message; });
  else $("status").textContent = `The first image downloads ${mb(m.model.bytes + m.index.bytes)} MB, kept for the next visits. Your photo stays on this device.`;
}).catch((e) => { $("status").replaceChildren(error(e)); });
