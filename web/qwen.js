// Optional language model: a Hugging Face Space that runs Qwen2.5-VL. Plain fetch and <img>, without Workers,
// WebAssembly or recent APIs, so that it also works in browsers that cannot run the model on the device.
import { canvasIsFaithful } from "./canvas.js";

const SIDE = 1024, CHECK = 20_000, EXPLAIN = 180_000, WAKE = 10 * 60_000, PAUSE = 5_000;
const MAX = 5.5e6;  // the Space refuses more; only a browser that writes PNG instead of JPEG gets there
const BROKEN = ["BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE", "PAUSED", "DELETING"];
export const UNREADABLE = "This browser cannot read that image. Try JPG, PNG or WebP (iPhone HEIC photos only open in Safari).";

export const available = (m) => /^https:\/\/[a-z0-9-]+\.hf\.space$/.test(m.explain ?? "");

/** AbortSignal.timeout and AbortSignal.any are too recent for some browsers. */
async function timed(signal, ms, work) {
  const c = new AbortController(), stop = () => c.abort();
  if (signal.aborted) stop();
  signal.addEventListener("abort", stop);
  let late = false;
  const timer = setTimeout(() => { late = true; stop(); }, ms);
  try {
    return await work(c.signal);
  } catch (e) {
    throw late ? new Error("It took too long. Try again later.") : e;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}

const json = (url, signal) => timed(signal, CHECK, async (s) => {
  const r = await fetch(url, { signal: s, cache: "no-store", referrerPolicy: "no-referrer" });
  return r.ok ? await r.json() : {};
}).catch(() => (signal.aborted ? Promise.reject(new Error("Cancelled")) : null));  // null: it did not answer

const pause = (signal) => new Promise((resolve) => {
  const done = () => { clearTimeout(t); signal.removeEventListener("abort", done); resolve(); };
  const t = setTimeout(done, PAUSE);
  signal.addEventListener("abort", done);
});

/** Resolves when the Space answers. The first request wakes it up if it is asleep. Sends no image. */
export async function connect(m, signal, onWaking) {
  const space = /^[\w.-]+\/[\w.-]+$/.test(m.explain_space ?? "") ? m.explain_space : null;
  const until = Date.now() + WAKE;
  for (let silent = 0; ;) {
    const info = await json(`${m.explain}/gradio_api/info`, signal);
    if (info?.named_endpoints?.["/explain"]) return;
    const state = space && await json(`https://huggingface.co/api/spaces/${space}/runtime`, signal);
    if (BROKEN.includes(state?.stage)) throw new Error("The language model is not available at the moment. The identification above does not need it.");
    silent = info || state ? 0 : silent + 1;
    if (silent === 3) throw new Error("The language model could not be reached. Check the connection, or whether an extension blocks Hugging Face.");
    if (Date.now() > until) throw new Error("The language model is taking too long to wake up. Try again later.");
    onWaking();
    await pause(signal);
  }
}

/** A smaller JPEG. Encoding it again also drops the EXIF data (location). */
async function reduced(file) {
  const img = new Image(), url = URL.createObjectURL(file);
  try {
    img.src = url;
    await img.decode().catch(() => { throw new Error(UNREADABLE); });
    const k = Math.min(1, SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement("canvas"), ctx = canvas.getContext("2d");
    canvas.width = canvas.height = 8;
    canvasIsFaithful(ctx);
    canvas.width = Math.max(1, Math.round(img.naturalWidth * k));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * k));
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const out = canvas.toDataURL("image/jpeg", 0.9);
    if (out.length > MAX) throw new Error("This browser cannot make a copy of the photo that is small enough. Try a smaller photo or another browser.");
    return out;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function explain(m, file, question, signal) {
  const data = [await reduced(file), question];
  return timed(signal, EXPLAIN, async (s) => {
    const url = `${m.explain}/gradio_api/call/explain`;
    const start = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data }), signal: s, referrerPolicy: "no-referrer" });
    if (!start.ok) throw new Error(start.status === 429 ? "Too many requests. Try again in a minute." : "The language model is not answering. It may be waking up: try again in a minute.");
    const { event_id } = await start.json();
    const r = await fetch(`${url}/${encodeURIComponent(event_id)}`, { signal: s, referrerPolicy: "no-referrer" });
    const events = (await r.text()).split(/\r?\n\r?\n/).map((e) => ({ event: e.match(/^event: ?(.*)$/m)?.[1], data: e.match(/^data: ?(.*)$/m)?.[1] }));
    const done = events.find((e) => e.event === "complete");
    if (!done) throw new Error("The free GPU time of today is used up, or the Space failed. The answer above does not depend on it.");
    const [j] = JSON.parse(done.data);
    if (j.error) throw new Error(j.error);
    return j;
  }).catch((e) => { throw e instanceof TypeError ? new Error("The language model could not be reached. The answer above does not depend on it.") : e; });
}
