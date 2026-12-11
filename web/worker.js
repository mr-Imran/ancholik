// Runs the model off the main thread so the page stays responsive.
import { env, AutoTokenizer, AutoModelForSeq2SeqLM } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { normalize } from "./normalizer.js";

const MODEL = "mrimranbd/banglat5-ancholik";
const MAX_LEN = 96;
env.allowLocalModels = false;

let tok = null, model = null;

async function load(revision) {
  // Several files download at once; report their combined progress.
  const files = new Map();
  const progress_callback = p => {
    if (p.status !== "progress" || !p.total) return;
    files.set(p.file, [p.loaded, p.total]);
    let loaded = 0, total = 0;
    for (const [l, t] of files.values()) { loaded += l; total += t; }
    self.postMessage({ type: "progress", loaded, total });
  };
  tok = await AutoTokenizer.from_pretrained(MODEL, { revision, progress_callback });
  model = await AutoModelForSeq2SeqLM.from_pretrained(MODEL, { revision, dtype: "q8", device: "wasm", progress_callback });
}

async function translate(sentence, prefix) {
  const enc = tok(`${prefix}: ${normalize(sentence)}`, { truncation: true, max_length: MAX_LEN });
  const out = await model.generate({ ...enc, max_length: MAX_LEN, num_beams: 1, do_sample: false });
  return tok.decode(out[0], { skip_special_tokens: true }).trim();
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load(data.revision || "main");
      self.postMessage({ type: "ready" });
    } else if (data.type === "translate") {
      for (let i = 0; i < data.sentences.length; i++) {
        self.postMessage({ type: "sentence", job: data.job, index: i, text: await translate(data.sentences[i], data.prefix) });
      }
      self.postMessage({ type: "done", job: data.job });
    }
  } catch (e) {
    self.postMessage({ type: "error", job: data.job, message: String(e && e.message || e) });
  }
};
