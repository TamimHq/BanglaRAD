// BanglaRAD in the browser: image preparation, beam search and text formatting.
// Pure functions shared by the web page (index.html) and the Node test
// (tests/test_web.mjs). Each one mirrors the Python code named in its comment,
// so the browser writes the same report as model/predict.py.

export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];
export const CACHE_SIZE = 256;
export const CROP = 224;

// RGBA pixels -> grey, as Pillow's convert("L") (ITU-R 601-2, fixed point)
export function rgbaToGrey(rgba) {
  const n = rgba.length / 4, out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
    out[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >>> 16;
  }
  return out;
}

// Pillow's BILINEAR resize for 8-bit images (Resample.c): a triangle filter
// widened by the scale when shrinking, 22-bit fixed-point weights,
// horizontal pass then vertical pass, each rounded to 8 bits.
const PRECISION_BITS = 22;

function coeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1);
  const support = filterscale, ss = 1 / filterscale;
  const res = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      const w = t < 1 ? 1 - t : 0;
      k[x] = w; ww += w;
    }
    const kk = new Float64Array(xmax);
    for (let x = 0; x < xmax; x++) {
      const v = ww ? k[x] / ww : 0;
      kk[x] = v < 0 ? Math.trunc(v * (1 << PRECISION_BITS) - 0.5) : Math.trunc(v * (1 << PRECISION_BITS) + 0.5);
    }
    res.push([xmin, kk]);
  }
  return res;
}

const clip8 = (ss) => { const v = Math.floor(ss / (1 << PRECISION_BITS)); return v < 0 ? 0 : v > 255 ? 255 : v; };

export function resizeLikePIL(grey, w, h, ow = CACHE_SIZE, oh = CACHE_SIZE) {
  let src = grey, sw = w;
  if (ow !== w) {                                   // horizontal pass
    const cs = coeffs(w, ow), tmp = new Uint8Array(ow * h);
    for (let y = 0; y < h; y++) for (let xx = 0; xx < ow; xx++) {
      const [xmin, k] = cs[xx]; let ss = 1 << (PRECISION_BITS - 1);
      for (let x = 0; x < k.length; x++) ss += src[y * sw + x + xmin] * k[x];
      tmp[y * ow + xx] = clip8(ss);
    }
    src = tmp; sw = ow;
  }
  if (oh !== h) {                                   // vertical pass
    const cs = coeffs(h, oh), tmp = new Uint8Array(sw * oh);
    for (let yy = 0; yy < oh; yy++) {
      const [ymin, k] = cs[yy];
      for (let x = 0; x < sw; x++) {
        let ss = 1 << (PRECISION_BITS - 1);
        for (let y = 0; y < k.length; y++) ss += src[(y + ymin) * sw + x] * k[y];
        tmp[yy * sw + x] = clip8(ss);
      }
    }
    src = tmp;
  }
  return src;
}

// Two 256x256 grey views -> Float32Array (1, 2, 3, 224, 224), as predict.prepare:
// /255, centre crop 224, the grey value in all 3 channels, ImageNet normalisation
export function prepare(frontal256, lateral256 = null) {
  const views = [frontal256, lateral256 || frontal256];
  const off = Math.round((CACHE_SIZE - CROP) / 2), plane = CROP * CROP;
  const out = new Float32Array(2 * 3 * plane);
  views.forEach((g, v) => {
    for (let c = 0; c < 3; c++) {
      const base = (v * 3 + c) * plane;
      for (let y = 0; y < CROP; y++) for (let x = 0; x < CROP; x++) {
        const p = Math.fround(g[(y + off) * CACHE_SIZE + x + off] / 255);
        out[base + y * CROP + x] = (p - MEAN[c]) / STD[c];
      }
    }
  });
  return out;
}

// Beam search, as ReportGenerator.generate and export_onnx.onnx_generate.
// runDecoder(tokens BigInt64Array, beams, length) -> Promise<Float32Array (beams x V)>
// returns the word ids of the best report (no <bos>/<eos>).
export async function beamSearch(runDecoder, cfg, onStep = null) {
  const k = cfg.beam, V = cfg.itos.length, { bos, eos, pad } = cfg, n = cfg.no_repeat_ngram;
  let seqs = Array.from({ length: k }, () => [bos]);
  let scores = [0, ...Array(k - 1).fill(-Infinity)];
  let done = Array(k).fill(false), lengths = Array(k).fill(0);
  for (let step = 0; step <= cfg.max_len; step++) {
    const t = seqs[0].length, tok = new BigInt64Array(k * t);
    seqs.forEach((s, i) => s.forEach((w, j) => { tok[i * t + j] = BigInt(w); }));
    const logp = Float64Array.from(await runDecoder(tok, k, t));
    for (let i = 0; i < k; i++) {
      const row = seqs[i], o = i * V;
      logp[o + bos] = -Infinity; logp[o + pad] = -Infinity;
      if (n && row.length >= n) {
        const prefix = row.slice(-(n - 1)).join(",");
        for (let j = 0; j + n <= row.length; j++)
          if (row.slice(j, j + n - 1).join(",") === prefix) logp[o + row[j + n - 1]] = -Infinity;
      }
      if (done[i]) { logp.fill(-Infinity, o, o + V); logp[o + eos] = 0; }
    }
    // the k best (beam, word) pairs; ties go to the lower index (numpy stable argsort)
    const best = [];
    for (let i = 0; i < k; i++) for (let w = 0; w < V; w++) {
      const s = scores[i] + logp[i * V + w], idx = i * V + w;
      if (best.length < k || s > best[best.length - 1][0]) {
        let p = best.length;
        while (p > 0 && best[p - 1][0] < s) p--;
        best.splice(p, 0, [s, idx]);
        if (best.length > k) best.pop();
      }
    }
    const nb = best.map(([, idx]) => Math.floor(idx / V)), nt = best.map(([, idx]) => idx % V);
    seqs = nb.map((b, i) => [...seqs[b], nt[i]]);
    lengths = nb.map((b) => (done[b] ? lengths[b] : lengths[b] + 1));
    done = nb.map((b, i) => done[b] || nt[i] === eos);
    scores = best.map(([s]) => s);
    if (onStep) onStep(step);
    if (done.every(Boolean)) break;
  }
  const norm = scores.map((s, i) => s / Math.pow(Math.max(lengths[i], 1), cfg.length_alpha));
  let bi = 0; norm.forEach((v, i) => { if (v > norm[bi]) bi = i; });
  const row = seqs[bi].slice(1), e = row.indexOf(eos);
  return e >= 0 ? row.slice(0, e) : row;
}

// word ids -> text, as Vocab.decode
export function decode(ids, cfg) {
  const out = [];
  for (const i of ids) {
    if (i === cfg.eos) break;
    if (i === cfg.pad || i === cfg.bos) continue;
    out.push(cfg.itos[i]);
  }
  return out.join(" ");
}

// 'the heart is normal . no effusion .' -> 'The heart is normal. No effusion.', as predict.readable
export function readable(text, lang) {
  const end = lang === "bn" ? "।" : ".";
  let sents = text.split(` ${end}`).map((s) => s.trim())
    .filter((s) => s.replace(new RegExp(`^[ ${end}]+|[ ${end}]+$`, "g"), "") !== "");
  if (lang === "en") return sents.map((s) => s.charAt(0).toUpperCase() + s.slice(1) + ".").join(" ");
  return sents.map((s) => s + "।").join(" ");
}

// C1 on the page: the English model's sentences -> checked Bengali translations
// (model/sentence_table.py). Sentences without one stay in English.
export function sentenceKeys(text) {
  return text.split(" .").map((s) => s.trim()).filter((s) => s.replace(/^[ .]+|[ .]+$/g, "") !== "");
}

export function toBengali(text, table) {
  const keys = sentenceKeys(text);
  const missing = keys.filter((k) => !(k in table));
  const out = keys.map((k) => (k in table ? table[k] : k.charAt(0).toUpperCase() + k.slice(1) + "."));
  return { text: out.join(" "), missing, total: keys.length };
}
