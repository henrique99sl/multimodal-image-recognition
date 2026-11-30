// The site in real browsers: the real model identifies a photo, and Qwen is replaced by a stub, so that no
// GPU time is used. Run by .github/workflows/browsers.yml on Linux and Windows, or by hand:
//   npm install --no-save playwright && npx playwright install
//   node tests/browsers/check.mjs https://user-space.static.hf.space [chromium,firefox,webkit,msedge,chrome]
// The second form tests the files of web/ with the model and the index of a site that is online or built:
//   LOCAL=1 node tests/browsers/check.mjs <url or dist/site> [browsers]
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import playwright from "playwright";

const SITE = (process.argv[2] ?? "").replace(/\/$/, ""), NAMES = (process.argv[3] ?? "chromium,firefox,webkit").split(",");
const WEB = fileURLToPath(new URL("../../web", import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm" };
const CORS = { "access-control-allow-origin": "*", "access-control-allow-headers": "*", "access-control-allow-methods": "*" };
const SPACE = "https://stub-explain.hf.space", IDENTIFY = 240_000;
const ANSWER = { category: "document", identification: "receipt", identification_status: "confirmed", abstained: false, description: "A description written by the stub.",
  justification: [], objects: [], references: [], visible_text: ["TOTAL 10"], uncertainties: [], grounding_checks: [], duration_ms: 1, evidence: { candidates: [] } };

const asJson = (x) => ({ status: 200, headers: { ...CORS, "content-type": "application/json" }, body: JSON.stringify(x) });
const check = (ok, what) => { if (!ok) throw new Error(what); };

/** A receipt of the test split, which is not in the index. It is kept in memory only. */
async function photo() {
  const rows = "https://datasets-server.huggingface.co/rows?dataset=naver-clova-ix/cord-v2&config=naver-clova-ix--cord-v2&split=test&offset=0&length=1";
  for (let i = 0; i < 5; i++) {
    const r = await fetch(i % 2 ? rows : rows.replace("naver-clova-ix--cord-v2", "default")).catch(() => null);
    const src = r?.ok && Object.values((await r.json()).rows[0].row).find((c) => c?.src)?.src;
    const image = src && await fetch(src).catch(() => null);
    if (image?.ok) return Buffer.from(await image.arrayBuffer());
    await new Promise((x) => setTimeout(x, 5000));
  }
  throw new Error("The test photo could not be read");
}

/** Adds EXIF data to a JPEG, as a phone does: the maker and the GPS position. */
function withLocation(jpeg) {
  check(jpeg.readUInt16BE(0) === 0xffd8, "the test photo is not a JPEG");
  const entry = (tag, type, count, value) => { const b = Buffer.alloc(12); b.writeUInt16BE(tag, 0); b.writeUInt16BE(type, 2); b.writeUInt32BE(count, 4); b.writeUInt32BE(value, 8); return b; };
  const n = (...x) => { const b = Buffer.alloc(4 * x.length); x.forEach((v, i) => b.writeUInt32BE(v, 4 * i)); return b; };
  const two = Buffer.from([0, 2]), one = Buffer.from([0, 1]), maker = Buffer.from("SECRETCAMERA\0\0\0\0");
  const tiff = Buffer.concat([Buffer.from("MM\0*"), n(8), two, entry(0x010f, 2, 13, 38), entry(0x8825, 4, 1, 54), n(0), maker, one, entry(2, 5, 3, 72), n(0), n(38, 1, 42, 1, 0, 1)]);
  const size = Buffer.alloc(2), exif = Buffer.concat([Buffer.from("Exif\0\0"), tiff]);
  size.writeUInt16BE(exif.length + 2);
  return Buffer.concat([jpeg.subarray(0, 2), Buffer.from([0xff, 0xe1]), size, exif, jpeg.subarray(2)]);
}

/** Safari writes a small EXIF block of its own (size and colors): what matters is what came from the photo. */
function leaks(jpeg) {
  const at = jpeg.indexOf("Exif\0\0"), block = at < 0 ? Buffer.alloc(0) : jpeg.subarray(at, at + jpeg.readUInt16BE(at - 2));
  return jpeg.includes("SECRETCAMERA") || block.includes(Buffer.from([0x88, 0x25])) || block.includes(Buffer.from([0x25, 0x88]));
}

async function localServer() {
  const cache = new Map();
  const remote = async (path) => {
    if (!cache.has(path)) cache.set(path, (async () => (SITE.startsWith("https:") ? Buffer.from(await (await fetch(SITE + path)).arrayBuffer()) : readFile(join(SITE, path))))());
    return cache.get(path);
  };
  const server = createServer(async (req, res) => {
    const path = req.url === "/" ? "/index.html" : req.url.split("?")[0];
    try {
      const body = /^\/(data|ort)\/[\w.-]+$/.test(path) ? await remote(path) : /^\/[\w-]+\.(js|css|html)$/.test(path) ? await readFile(join(WEB, path)) : null;
      if (!body) throw new Error("not found");
      res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
}

/** Replaces the Space. `asleep`: how many checks fail before it answers. Returns what was sent to it. */
async function stub(page, { asleep = 0, stage = "RUNNING", reply = ANSWER } = {}) {
  const seen = { checks: 0, posts: [] };
  await page.route("**/data/manifest.json", async (route) => {
    const m = await (await fetch(route.request().url())).json();
    await route.fulfill(asJson({ ...m, explain: SPACE, explain_space: "stub/explain" }));
  });
  await page.route("https://huggingface.co/api/spaces/**", (route) => route.fulfill(asJson({ stage })));
  await page.route(`${SPACE}/**`, (route) => {
    const req = route.request(), path = new URL(req.url()).pathname;
    if (req.method() === "OPTIONS") return route.fulfill({ status: 200, headers: CORS });
    if (path === "/gradio_api/info") return ++seen.checks <= asleep ? route.fulfill({ status: 503, headers: CORS, body: "" }) : route.fulfill(asJson({ named_endpoints: { "/explain": {} } }));
    if (req.method() === "POST") { seen.posts.push(req.postDataJSON().data); return route.fulfill(asJson({ event_id: "e1" })); }
    return route.fulfill({ headers: { ...CORS, "content-type": "text/event-stream" }, body: `event: heartbeat\ndata: null\n\nevent: complete\ndata: ${JSON.stringify([reply])}\n\n` });
  });
  return seen;
}

const state = (page, text, timeout = 60_000) => page.locator("#qwenState", { hasText: new RegExp(`^${text}$`) }).waitFor({ timeout });

async function explainWithQwen(page, seen, image) {
  const before = seen.posts.length;
  await page.locator("#qwenButton").click();
  await state(page, "Connected");
  check(seen.posts.length === before, "connecting sent something");
  await page.locator("#question").fill("the total");
  await page.locator("#send").click();
  await page.locator("#explained p", { hasText: "A description written by the stub." }).waitFor({ timeout: 60_000 });
  check(seen.posts.length === before + 1, "one press must be one request");
  const [uri, question] = seen.posts.at(-1), sent = Buffer.from(uri.split(",")[1], "base64");
  check(/^data:image\/(jpeg|png);base64,/.test(uri) &&  // old WebKit on Linux only writes PNG
     sent.length > 5000 && sent.length < 4e6 && question === "the total", "what was sent to Qwen");
  check(leaks(image) && !leaks(sent), "the location or the camera left the device");
}

async function scenarios(type, options, url, image, run) {
  const file = { name: "receipt.jpg", mimeType: "image/jpeg", buffer: image };
  const open = async (browser, context, config, init) => {
    const ctx = await browser.newContext(context), page = await ctx.newPage(), errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    if (init) await page.addInitScript(init);
    const seen = await stub(page, config);
    await page.goto(url);
    await page.locator("#qwen").waitFor();
    return { ctx, page, seen, errors };
  };
  const browser = await type.launch(options);
  try {
    await run("identify, connect, explain, disconnect", async () => {
      const { ctx, page, seen, errors } = await open(browser, {}, {});
      await state(page, "Not connected");
      await page.locator("#file").setInputFiles(file);
      await page.locator("#result .badge, #result .error").first().waitFor({ timeout: IDENTIFY });
      const text = await page.locator("#result").innerText();
      check(/Confirmed/.test(text) && /receipt/i.test(text), `the receipt was not identified: ${text.slice(0, 80)}`);
      check(!seen.checks && !seen.posts.length, "the Space was contacted without permission");
      await explainWithQwen(page, seen, image);
      await page.locator("#qwenButton").click();
      await state(page, "Not connected");
      check(await page.locator("#ask").isHidden(), "still possible to send after disconnecting");
      check(!errors.length, errors.join("; "));
      await ctx.close();
    });
    await run("identify without a canvas in the worker", async () => {
      const { ctx, page } = await open(browser, {}, {});
      await page.route("**/worker.js", async (route) => route.fulfill({ status: 200, body: `${await (await fetch(route.request().url())).text()}\ndelete self.OffscreenCanvas;`,
        headers: { "content-type": "text/javascript", "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin" } }));
      await page.reload();
      await page.locator("#file").setInputFiles(file);
      await page.locator("#result .badge, #result .error").first().waitFor({ timeout: IDENTIFY });
      check(/Confirmed[^]*receipt/i.test(await page.locator("#result").innerText()), "the receipt was not identified");
      await ctx.close();
    });
    await run("Qwen without the model of the device (old browser)", async () => {
      const { ctx, page, seen } = await open(browser, {}, {}, () => { delete globalThis.Worker; });
      await page.locator("#file").setInputFiles(file);
      await page.locator("#result .error").waitFor();
      await explainWithQwen(page, seen, image);
      await ctx.close();
    });
    await run("Qwen without recent APIs", async () => {
      const { ctx, page, seen } = await open(browser, {}, {}, () => {
        for (const k of ["Worker", "OffscreenCanvas", "createImageBitmap", "caches", "WebAssembly", "SharedArrayBuffer"]) { try { delete globalThis[k]; } catch { /* fixed in this browser */ } }
        delete AbortSignal.timeout;
        delete AbortSignal.any;
      });
      await page.locator("#file").setInputFiles(file);
      await explainWithQwen(page, seen, image);
      await ctx.close();
    });
    await run("the Space wakes up, and it can be cancelled", async () => {
      const { ctx, page, seen } = await open(browser, {}, { asleep: 2, stage: "SLEEPING" });
      await page.locator("#qwenButton").click();
      await page.locator("#qwenText", { hasText: "is waking up" }).waitFor();
      await page.locator("#qwenButton").click();
      await state(page, "Not connected");
      await page.locator("#qwenButton").click();
      await state(page, "Connected");
      check(!seen.posts.length, "connecting sent something");
      await ctx.close();
    });
    await run("a paused Space and a used up quota are explained", async () => {
      let t = await open(browser, {}, { asleep: 99, stage: "PAUSED" });
      await t.page.locator("#qwenButton").click();
      await state(t.page, "Not available");
      await t.ctx.close();
      t = await open(browser, {}, { reply: { error: "Your free GPU time for today is used up. Try again tomorrow." } }, () => { delete globalThis.Worker; });
      await t.page.locator("#file").setInputFiles(file);
      await t.page.locator("#askConnect").click();
      await t.page.locator("#send").click();
      await t.page.locator("#explained .error", { hasText: "used up" }).waitFor();
      check(await t.page.locator("#send").isEnabled(), "the button stayed disabled");
      await t.ctx.close();
    });
    for (const [width, height] of [[320, 640], [390, 844], [768, 1024], [1440, 900]]) {
      await run(`${width} pixels wide`, async () => {
        const { ctx, page } = await open(browser, { viewport: { width, height } }, {}, () => { delete globalThis.Worker; });
        await page.locator("#file").setInputFiles(file);
        await page.locator("#qwenButton").click();
        await page.locator("#send").waitFor();
        check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "the page scrolls sideways");
        if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/${type.name()}-${width}.png`, fullPage: true });
        await ctx.close();
      });
    }
  } finally {
    await browser.close();
  }
  if (type.name() !== "firefox") return;
  const strict = await type.launch({ firefoxUserPrefs: { "privacy.resistFingerprinting": true } });
  try {
    await run("fingerprinting protection: refuses instead of answering about random pixels", async () => {
      const { ctx, page, seen } = await open(strict, {}, {});
      await page.locator("#file").setInputFiles(file);
      await page.locator("#result .error", { hasText: "privacy setting" }).waitFor({ timeout: IDENTIFY });
      await page.locator("#qwenButton").click();
      await page.locator("#send").click();
      await page.locator("#explained .error", { hasText: "privacy setting" }).waitFor();
      check(!seen.posts.length, "random pixels were sent");
      await ctx.close();
    });
  } finally {
    await strict.close();
  }
}

if (!SITE) throw new Error("Which site? See the top of this file");
const image = withLocation(await photo()), server = process.env.LOCAL ? await localServer() : null;
let failed = 0;
for (const name of NAMES) {
  const channel = ["msedge", "chrome"].includes(name) ? name : undefined;
  await scenarios(playwright[channel ? "chromium" : name], { channel }, server?.url ?? SITE, image, async (what, test) => {
    const t0 = Date.now();
    try {
      await test();
      console.log(`ok    ${name}: ${what} (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
    } catch (e) {
      failed++;
      console.log(`FAIL  ${name}: ${what}\n      ${e.message.split("\n").slice(0, 4).join("\n      ")}`);
    }
  }).catch((e) => { failed++; console.log(`FAIL  ${name}: ${e.message}`); });
}
server?.close();
process.exit(failed ? 1 : 0);
