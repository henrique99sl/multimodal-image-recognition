// Identification in the browser: a port of app/evidence.py, of the LLM-free part of app/rag.py and
// of the image preparation. No network, no DOM. tests/web_parity.mjs compares it with the Python code.

const VOTE_NEIGHBORS = 30, VOTE_TEMPERATURE = 0.05, SCALE = 100, JUSTIFY_WITH = 10;
export const SIZE = 224;

// ---------------------------------------------------------------- Image preparation

/** Coefficients of Pillow's antialiased bilinear filter, in the same fixed point. */
function coefficients(from, to) {
  const scale = from / to, filter = Math.max(scale, 1), out = [];
  for (let i = 0; i < to; i++) {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(center - filter + 0.5));
    const last = Math.min(from, Math.trunc(center + filter + 0.5));
    const k = new Float64Array(last - first);
    let sum = 0;
    for (let x = first; x < last; x++) sum += k[x - first] = Math.max(0, 1 - Math.abs((x - center + 0.5) / filter));
    out.push({ first, k: Int32Array.from(k, (v) => Math.trunc((sum ? v / sum : v) * (1 << 22) + 0.5)) });
  }
  return out;
}

const clip = (v) => (v >>= 22) < 0 ? 0 : v > 255 ? 255 : v;

function horizontal(src, width, height, to) {
  const c = coefficients(width, to), out = new Uint8Array(to * height * 3);
  for (let y = 0, o = 0; y < height; y++) {
    const start = y * width * 3;
    for (let x = 0; x < to; x++, o += 3) {
      const { first, k } = c[x];
      let r = 1 << 21, g = r, b = r;
      for (let t = 0, j = start + first * 3; t < k.length; t++, j += 3) { r += src[j] * k[t]; g += src[j + 1] * k[t]; b += src[j + 2] * k[t]; }
      out[o] = clip(r); out[o + 1] = clip(g); out[o + 2] = clip(b);
    }
  }
  return out;
}

function vertical(src, width, height, to) {
  const c = coefficients(height, to), line = width * 3, out = new Uint8Array(line * to), sum = new Int32Array(line);
  for (let y = 0; y < to; y++) {
    const { first, k } = c[y];
    sum.fill(1 << 21);
    for (let t = 0; t < k.length; t++) for (let x = 0, j = (first + t) * line; x < line; x++, j++) sum[x] += src[j] * k[t];
    for (let x = 0, o = y * line; x < line; x++) out[o + x] = clip(sum[x]);
  }
  return out;
}

/** RGBA pixels of any size -> 224x224x3 bytes, like `resize((224, 224), BILINEAR)` of Pillow 13.
 *  Transparent areas become white. */
export function resize(rgba, width, height, size = SIZE) {
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    const a = rgba[i + 3];
    if (a === 255) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
    else for (let c = 0; c < 3; c++) rgb[j + c] = Math.round((rgba[i + c] * a + 255 * (255 - a)) / 255);
  }
  return height > size && height - size > (width - size) * 2
    ? horizontal(vertical(rgb, width, height, size), width, size, size)
    : vertical(horizontal(rgb, width, height, size), size, height, size);
}

/** 224x224x3 bytes -> what SigLIP2 expects: [3, 224, 224] in [-1, 1] */
export function tensor(rgb, size = SIZE) {
  const n = size * size, out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = rgb[i * 3 + c] / 127.5 - 1;
  return out;
}

export function unit(v) {
  let s = 0;
  for (const x of v) s += x * x;
  const norm = Math.sqrt(s);
  if (!Number.isFinite(norm) || norm === 0) throw new Error("the model returned an invalid vector");
  return Float32Array.from(v, (x) => x / norm);
}

// ---------------------------------------------------------------- Names

export const normalizeLabel = (s) =>
  String(s).replace(/^\d+\./, "").replace(/[_/]/g, " ").toLowerCase().split(/\s+/).filter(Boolean).join(" ");

/** Spelling variants share it: "cup cakes", "cupcake" and "Cupcakes". */
export function canonical(label) {
  const words = normalizeLabel(label).replaceAll("-", " ").split(" ").filter(Boolean);
  const last = words.at(-1);
  if (last && last.length > 3 && last.endsWith("s") && !last.endsWith("ss")) words[words.length - 1] = last.slice(0, -1);
  return words.join("");
}

class Vocabulary {
  constructor(labels, parents) {
    this.labels = labels;
    this.parents = parents;
    this.position = new Map(labels.map((x, i) => [x, i]));
    this.spelling = new Map();
    for (const x of labels) this.#add(this.spelling, canonical(x), x);
    this.children = new Map();
    for (const [child, names] of Object.entries(parents)) for (const n of names) this.#add(this.children, n, child);
  }
  #add(map, key, value) { map.has(key) ? map.get(key).push(value) : map.set(key, [value]); }

  /** Labels that make `name` true: itself, its kinds, or the labels that a longer name starts. */
  family(name) {
    const same = this.spelling.get(canonical(name)) ?? [];
    let out = new Set(same);
    for (const x of same) for (const c of this.children.get(x) ?? []) out.add(c);
    if (!out.size && name.split(/\s+/).filter(Boolean).length >= 2) out = new Set(this.labels.filter((x) => x.startsWith(name + " ")));
    return [...out].filter((x) => this.position.has(x)).sort();
  }
}

// ---------------------------------------------------------------- Index

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
}

const TYPES = { int8: Int8Array, uint32: Uint32Array, float32: Float32Array, float16: Uint16Array };

export class Index {
  constructor(manifest, buffer) {
    if (manifest.format !== 1) throw new Error("This page is out of date: reload it");
    this.m = manifest;
    for (const [name, { offset, type, shape }] of Object.entries(manifest.sections)) {
      const a = new TYPES[type](buffer, offset, shape.reduce((x, y) => x * y, 1));
      this[name === "text" ? "textVectors" : name] = type === "float16" ? Float32Array.from(a, halfToFloat) : a;
    }
    this.n = manifest.count;
    this.full = this.mean.length;
    this.dim = this.scale.length;
    this.vocabulary = new Vocabulary(manifest.labels.slice(0, manifest.vocabulary), manifest.parents);
    this.textRow = new Map(manifest.labels.map((x, i) => [x, i]));
  }

  scores(q) {
    const { n, dim, full, codes, basis } = this;
    const p = new Float32Array(dim), out = new Float32Array(n);
    let base = 0;
    for (let i = 0; i < full; i++) {
      const c = q[i] - this.mean[i];
      base += c * this.mean[i];
      for (let d = 0; d < dim; d++) p[d] += basis[i * dim + d] * c;
    }
    for (let d = 0; d < dim; d++) p[d] *= this.scale[d];
    for (let i = 0, o = 0; i < n; i++) {
      let s = 0;
      for (let d = 0; d < dim; d++) s += codes[o++] * p[d];
      out[i] = s + this.bias[i] + base;
    }
    return out;
  }

  labelsOf(i) { return this.m.sets[this.set[i]].map((x) => this.m.labels[x]); }

  reference(i, similarity = 0) {
    const s = this.m.sources[this.source[i]], row = this.row[i];
    const [, dataset, config, split] = s.prefix.match(/^hf:(.+)\/([^/]+)\/([^/]+)$/);
    return { source_id: `${s.prefix}/${row}`, link: `https://huggingface.co/datasets/${dataset}/viewer/${config}/${split}?row=${row}`,
      labels: this.labelsOf(i), dataset: s.dataset, category: s.category, similarity };
  }

  /** The closest references, best first. `keep` filters by the position of the reference. */
  neighbors(q, limit = 50, keep = null) {
    const scores = this.scores(q), ids = [];
    for (let i = 0; i < this.n; i++) if (!keep || keep(i)) ids.push(i);
    limit = Math.min(limit, ids.length);
    // Selection with a threshold: cheaper than sorting 100,000 scores
    const top = [];
    let worst = -Infinity;
    for (const i of ids) {
      if (top.length === limit && scores[i] <= worst) continue;
      let at = top.length;
      while (at > 0 && scores[top[at - 1]] < scores[i]) at--;
      top.splice(at, 0, i);
      if (top.length > limit) top.pop();
      if (top.length === limit) worst = scores[top.at(-1)];
    }
    return top.map((i) => this.reference(i, scores[i]));
  }

  /** Similarity between the image and the text of a label */
  text(label, q) {
    const at = this.textRow.get(label);
    if (at === undefined) throw new Error(`No text vector for '${label}'`);
    let s = 0;
    for (let d = 0, o = at * this.full; d < this.full; d++) s += this.textVectors[o + d] * q[d];
    return s;
  }
}
// ---------------------------------------------------------------- Evidence

const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
const RANK = { unidentifiable: 0, probable: 1, confirmed: 2 };

function logistic(w, x) {
  let s = w[0];
  for (let i = 0; i < x.length; i++) s += w[i + 1] * x[i];
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, s))));
}

export class Evidence {
  constructor(index, visual, neighbors = index.neighbors(visual)) {
    Object.assign(this, { index, visual, neighbors, calibration: index.m.calibration, vocabulary: index.vocabulary });
    this.scores = Float32Array.from(this.vocabulary.labels, (x) => index.text(x, visual));
    let sum = 0, sq = 0;
    for (const s of this.scores) sum += s;
    this.mean = sum / this.scores.length;
    for (const s of this.scores) sq += (s - this.mean) ** 2;
    this.std = Math.sqrt(sq / this.scores.length) || 1;
    this.weights = this.#weights();
    this.votes = new Map();
    this.weights.forEach((w, i) => { for (const x of neighbors[i].labels) this.votes.set(x, (this.votes.get(x) ?? 0) + w); });
    this.topSimilarity = neighbors[0]?.similarity ?? 0;
    this.cache = new Map();
  }

  #weights() {
    const top = this.neighbors.slice(0, VOTE_NEIGHBORS);
    const w = top.map((n) => Math.exp((n.similarity - top[0].similarity) / VOTE_TEMPERATURE));
    const total = w.reduce((a, b) => a + b, 0);
    return w.map((x) => x / total);
  }

  cos(label) {
    const p = this.vocabulary.position.get(label);
    return p === undefined ? this.index.text(label, this.visual) : this.scores[p];
  }

  z(label) { return (this.cos(label) - this.mean) / this.std; }

  /** [z, absolute text match, top similarity, share, margin, vote]: see app/evidence.py */
  features(label) {
    const family = this.vocabulary.family(label), mine = new Set(family.map((x) => this.vocabulary.position.get(x)));
    const own = mine.size ? [...mine].map((i) => this.scores[i]) : [this.cos(label)];
    const others = this.scores.filter((_, i) => !mine.has(i));
    const cos = Math.max(...own), best = others.length ? others.reduce((a, b) => Math.max(a, b)) : 0, top = Math.max(cos, best);
    const sum = (xs) => xs.reduce((a, x) => a + Math.exp(SCALE * (x - top)), 0);
    const a = sum(own), share = a / (a + sum(others));
    const names = new Set([...family, label]);
    let votes = 0;
    this.weights.forEach((w, i) => { if (this.neighbors[i].labels.some((x) => names.has(x))) votes += w; });
    return [(cos - this.mean) / this.std, 10 * cos, this.topSimilarity, share, (SCALE * (cos - best)) / 10, votes];
  }

  support(label) {
    if (this.cache.has(label)) return this.cache.get(label);
    const c = this.calibration, known = this.vocabulary.family(label).length > 0, x = this.features(label);
    const p = known ? logistic(c.with_vote, x) : logistic(c.free, x.slice(0, -1));
    const [hi, lo] = known ? [c.confirmed, c.probable] : [c.confirmed_free, c.probable_free];
    const out = { label, support: p, status: p >= hi ? "confirmed" : p >= lo ? "probable" : "unidentifiable",
      z: x[0], vote: x.at(-1), known };
    this.cache.set(label, out);
    return out;
  }

  candidates(limit = 8) {
    const voted = [...this.votes].sort((a, b) => b[1] - a[1]).slice(0, 10).map((x) => x[0]);
    const matched = [...this.scores.keys()].sort((a, b) => this.scores[b] - this.scores[a]).slice(0, 10)
      .map((i) => this.vocabulary.labels[i]);
    // Their generic names too: no reference is labeled just "bird"
    const generic = [...new Set([...voted, ...matched].flatMap((x) => this.vocabulary.parents[x] ?? []))].sort();
    return [...new Set([...voted, ...matched, ...generic])].map((x) => this.support(x)).sort((a, b) => round(b.support, 4) - round(a.support, 4)).slice(0, limit);
  }

  rerank(hits, limit = 6) {
    const score = (h) => {
      const zs = h.labels.filter((x) => this.vocabulary.position.has(x)).map((x) => this.z(x));
      return h.similarity + this.calibration.rerank_alpha * (zs.length ? Math.max(...zs) : 0);
    };
    const out = [], seen = new Map();
    for (const h of hits.map((h) => ({ ...h, rerank_score: round(score(h), 4) })).sort((a, b) => b.rerank_score - a.rerank_score)) {
      const key = JSON.stringify([...h.labels].sort()), n = seen.get(key) ?? 0;
      if (n < 2) { seen.set(key, n + 1); out.push(h); }
      if (out.length === limit) break;
    }
    return out;
  }
}

// ---------------------------------------------------------------- Answer

const asDict = (s) => ({ label: s.label, support: round(s.support, 3), status: s.status, text_match_z: round(s.z, 2),
  neighbor_vote: round(s.vote, 3), in_vocabulary: s.known });

/** The best supported label, or a kind of it ("samoyed" for "dog") with the same status. */
function mostSpecific(found, vocabulary) {
  const best = found[0];
  return found.find((s) => s.status === best.status && (vocabulary.parents[s.label] ?? []).includes(best.label)) ?? best;
}

/** Category of most of the closest references; ambiguous without a clear majority. */
function category(ev) {
  const top = ev.neighbors.slice(0, JUSTIFY_WITH).map((n) => n.category), count = new Map();
  for (const c of top) count.set(c, (count.get(c) ?? 0) + 1);
  const [best, n] = [...count].sort((a, b) => b[1] - a[1])[0] ?? [null, 0];
  return best && n >= 0.6 * top.length ? best : "ambiguous";
}

/** What the answer is based on, in numbers that were measured (nothing is generated). */
function justify(ev, name) {
  const top = ev.neighbors.slice(0, JUSTIFY_WITH);
  if (!top.length) return [];
  const s = ev.support(name), names = new Set([s.label, ...ev.vocabulary.family(s.label)]);
  const same = top.filter((n) => n.labels.some((x) => names.has(x))).length;
  const kind = names.size > 1 ? " or a kind of it" : "";
  return [`${same} of the ${top.length} most similar reference images are labeled '${s.label}'${kind}`,
    `The closest reference image has a visual similarity of ${ev.topSimilarity.toFixed(2)}`,
    `The match between the image and the name is ${s.z.toFixed(1)} standard deviations from the average name`];
}

export function identify(index, visual) {
  const ev = new Evidence(index, visual), candidates = ev.candidates();
  const found = candidates.filter((s) => RANK[s.status] > 0);
  const main = found.length ? mostSpecific(found, ev.vocabulary) : null, best = candidates[0];
  return {
    mode: "evidence_only", model: null, category: main ? category(ev) : "ambiguous", description: "",
    identification: main?.label ?? "unknown", identification_status: main?.status ?? "unidentifiable",
    objects: found.map((s) => ({ name: s.label, identification_status: s.status, visible_features: [], model_or_part_number: null, uncertainties: [] })),
    visible_text: [], visible_features: [], uncertainties: [], abstained: !main,
    // A kind of the answer that is only likely: "bird" is confirmed, "house wren" is probable
    more_specific: candidates.find((s) => main && s.status === "probable" && (ev.vocabulary.parents[s.label] ?? []).includes(main.label))?.label ?? null,
    justification: main ? justify(ev, main.label) : [], calibrated: true,
    best_supported: best && RANK[best.status] > 0 ? asDict(best) : null,
    evidence: { claims: [], candidates: candidates.map(asDict), top_similarity: round(ev.topSimilarity, 4) },
    references: ev.rerank(ev.neighbors).map((r, i) => ({ ref: `R${i + 1}`, source_id: r.source_id, link: r.link, labels: r.labels,
      dataset: r.dataset, rerank_score: r.rerank_score, similarity: round(r.similarity, 4) })),
  };
}

// ---------------------------------------------------------------- Search by name

/** Labels that match what was typed: the same name (any spelling) and its kinds, else every word. */
export function matchLabels(index, query) {
  const name = normalizeLabel(query);
  if (!name) return [];
  const known = index.vocabulary.family(name);
  if (known.length) return known;
  const words = name.split(" ");
  return index.m.labels.filter((x) => { const w = x.split(/[ -]/); return words.every((q) => w.some((t) => t === q || (q.length > 2 && t.startsWith(q)))); });
}

/** References with any of the labels, spread over the results instead of one label first. */
export function searchLabels(index, labels, limit = 24, keep = null) {
  const wanted = new Set(labels.map((x) => index.textRow.get(x)));
  const sets = new Set(index.m.sets.flatMap((s, i) => (s.some((x) => wanted.has(x)) ? [i] : [])));
  const all = [];
  for (let i = 0; i < index.n; i++) if (sets.has(index.set[i]) && (!keep || keep(i))) all.push(i);
  const step = Math.max(1, all.length / limit);
  return { total: all.length, hits: Array.from({ length: Math.min(limit, all.length) }, (_, k) => index.reference(all[Math.floor(k * step)])) };
}
