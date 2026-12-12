// Parity test: banglarad.js + onnxruntime-web (WebAssembly, the browser's engine)
// against Pillow and PyTorch. Fixtures come from tests/test_web.py.
//   node web/test_parity.mjs fixtures.json
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { rgbaToGrey, resizeLikePIL, prepare, beamSearch, decode, readable, toBengali } from "./banglarad.js";

const fx = JSON.parse(readFileSync(process.argv[2], "utf8"));
let fails = 0;
const check = (name, ok, extra = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${name} ${extra}`); if (!ok) fails++; };
const b64 = (s, T) => { const b = Buffer.from(s, "base64"); return new T(b.buffer, b.byteOffset, b.byteLength / T.BYTES_PER_ELEMENT); };

// 1. image preparation
for (const im of fx.images) {
  const grey = rgbaToGrey(b64(im.rgba, Uint8Array));
  const g256 = resizeLikePIL(grey, im.w, im.h);
  const ref256 = b64(im.grey256, Uint8Array);
  let diff = 0; g256.forEach((v, i) => { diff = Math.max(diff, Math.abs(v - ref256[i])); });
  check(`resize ${im.w}x${im.h} ${im.mode} like Pillow`, diff <= 1, `(max difference ${diff})`);
  const x = prepare(g256), ref = b64(im.tensor, Float32Array);
  let td = 0; x.forEach((v, i) => { td = Math.max(td, Math.abs(v - ref[i])); });
  check(`  tensor like predict.prepare`, td < 0.02, `(max difference ${td.toExponential(1)})`);
}

// 2. reports: ONNX in WebAssembly + JS beam search vs PyTorch generate
for (const m of fx.models) {
  const cfg = JSON.parse(readFileSync(`${m.dir}/config.json`, "utf8"));
  const enc = await ort.InferenceSession.create(`${m.dir}/encoder_web.onnx`);
  const dec = await ort.InferenceSession.create(`${m.dir}/decoder_web.onnx`);
  let same = 0;
  for (const c of m.cases) {
    const x = b64(c.tensor, Float32Array);
    const { memory, find_probs } = await enc.run({ images: new ort.Tensor("float32", x, [1, 2, 3, 224, 224]) });
    const [M, d] = memory.dims.slice(1);
    const run = async (tok, k, t) => {
      const mem = new Float32Array(k * M * d);
      for (let i = 0; i < k; i++) mem.set(memory.data, i * M * d);
      const r = await dec.run({ tokens: new ort.Tensor("int64", tok, [k, t]),
                                memory: new ort.Tensor("float32", mem, [k, M, d]) });
      return r.logp.data;
    };
    const ids = await beamSearch(run, cfg);
    const text = readable(decode(ids, cfg), cfg.lang);
    const ok = JSON.stringify(ids) === JSON.stringify(c.ids) && text === c.report;
    if (!ok) console.log("   js:", ids.slice(0, 12), text.slice(0, 60), "\n   py:", c.ids.slice(0, 12), c.report.slice(0, 60));
    same += ok;
    if (c.probs) {
      let pd = 0; c.probs.forEach((p, i) => { pd = Math.max(pd, Math.abs(p - find_probs.data[i])); });
      if (pd > 1e-3) { check(`  ${m.name} finding probabilities`, false, pd); }
    }
  }
  check(`${m.name}: same report as PyTorch`, same === m.cases.length, `(${same}/${m.cases.length})`);
}
for (const [txt, lang, want] of fx.readable) check(`readable ${lang}`, readable(txt, lang) === want);
const tb = toBengali("the heart is normal . no effusion .", { "the heart is normal": "হৃদপিণ্ড স্বাভাবিক।" });
check("sentence table: translated + English fallback",
      tb.text === "হৃদপিণ্ড স্বাভাবিক। No effusion." && tb.missing.length === 1 && tb.total === 2);
console.log(fails ? `\n${fails} FAILED` : "\nall web parity tests passed");
process.exit(fails ? 1 : 0);
