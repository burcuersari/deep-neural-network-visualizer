// Transformer uploads (v3.9 §23): model files (AI-NV schema 2.0 export, or the "ai-nv-transformer" format the PyTorch
// snippet writes) and next-token sequence datasets (text lines or JSON, parsed by the RNN sequence reader). In the browser.
import { tfInit, paramCount } from './engine.ts';
import type { TfModel, TfBlock, LNParams } from './engine.ts';
import type { TfCustom } from './sim.ts';
import { TF_PRESETS } from './presets.ts';
import { parseSeqText } from '../rnn/upload.ts';
import type { SeqData } from '../rnn/upload.ts';

export const TF_UPLOAD_LIMITS = { maxVocab: 12, maxD: 32, maxHeads: 4, maxBlocks: 2, maxDff: 128, maxT: 12, maxBytes: 2_000_000, maxAbs: 1e4 };
const L = TF_UPLOAD_LIMITS;

const shapeOf = (v: unknown): number[] => { const s: number[] = []; let t = v; while (Array.isArray(t)) { s.push(t.length); t = t[0]; } return s; };
function tensor(v: unknown, want: number[], path: string, errs: string[]): boolean {
  const got = shapeOf(v);
  if (JSON.stringify(got) !== JSON.stringify(want)) { errs.push(`${path}: expected shape [${want.join(', ')}], got [${got.join(', ')}]`); return false; }
  const ok = (x: unknown): boolean => Array.isArray(x) ? x.every(ok) : typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= L.maxAbs;
  if (!ok(v)) { errs.push(`${path}: every value must be a finite number with |v| ≤ 10⁴`); return false; }
  return true;
}

/** Sequences for the Transformer: next-token text lines or JSON. Sequence-to-one CSV files are refused (the output is tied to the vocabulary). */
export function parseTfSeq(text: string, name: string, scoreFrom = 1): { data?: SeqData; errors: string[] } {
  const r = parseSeqText(text, name, scoreFrom);
  if (!r.data) return r.errors.some(e => /at most 8/.test(e)) && !/at most 12/.test(r.errors.join()) ? retryBigVocab(text, name, scoreFrom, r.errors) : r;
  if (r.data.task !== 'next_token') return { errors: ['This file is a sequence-to-one (label) dataset. The Transformer predicts the next token at every position, so upload one sequence per line instead (or use it with the RNN).'] };
  return r;
}
// the RNN reader caps the vocabulary at 8; the Transformer allows 12
function retryBigVocab(text: string, name: string, scoreFrom: number, errs: string[]): { data?: SeqData; errors: string[] } {
  const lines = text.replace(/^﻿/, '').trim().split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  const tok = (l: string) => l.includes(' ') ? l.split(/\s+/) : [...l];
  const seqs = lines.map(tok), vocab = [...new Set(seqs.flat())].sort();
  if (vocab.length > L.maxVocab || lines.some(l => /[,;\t]/.test(l))) return { errors: errs.map(e => e.replace('at most 8', `at most ${L.maxVocab}`)) };
  if (seqs.some(s => s.length < 3 || s.length - 1 > L.maxT)) return { errors: ['every line needs 3–13 tokens (2–12 inputs and their next tokens)'] };
  const samples = seqs.map(s => { const ids = s.map(t => vocab.indexOf(t)); return { x: ids.slice(0, -1), y: ids.slice(1), mask: ids.slice(1).map((_, i) => i + 1 >= scoreFrom) }; });
  return { data: { name, vocab, classes: vocab, samples, task: 'next_token', notes: [`${seqs.length} sequences, next-token prediction`] }, errors: [] };
}

/** Model files: AI-NV export (schemaVersion "2.0", family "transformer") or { "format": "ai-nv-transformer", ... }. */
export function parseTfModel(text: string, fileName = 'model'): { model?: TfCustom; errors: string[] } {
  if (text.length > L.maxBytes) return { errors: ['The file is larger than 2 MB.'] };
  let d: any; try { d = JSON.parse(text.replace(/^﻿/, '')); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
  if (!d || typeof d !== 'object') return { errors: ['Expected a JSON object.'] };
  const errs: string[] = [];
  const base = String(d.modelName ?? d.name ?? fileName.replace(/\.[^.]+$/, '') ?? 'model').slice(0, 40);
  let m: any;
  if (d.schemaVersion === '2.0') { if (d.family !== 'transformer') return { errors: [`family "${d.family}" is not the Transformer family.`] }; m = d.model ?? {}; }
  else if (d.format === 'ai-nv-transformer') m = d;
  else if (Array.isArray(d.layers) || d.graph || d.cell || d.format === 'ai-nv-rnn') return { errors: ['This is not a Transformer model. Switch the Model menu to MLP, CNN or RNN to upload it.'] };
  else return { errors: ['Unrecognised model file: expected an AI-NV Transformer export (schemaVersion "2.0", family "transformer") or { "format": "ai-nv-transformer", "vocab": [...], "dModel": 16, "heads": 2, "dff": 64, "context": 8, "nBlocks": 1 }.'] };
  const V = m.vocabSize ?? d.vocab?.length, dM = m.dModel, H = m.heads, dff = m.dff, Tmax = m.context, nb = m.nBlocks ?? m.blocks?.length ?? 1;
  if (!(Number.isInteger(V) && V >= 2 && V <= L.maxVocab)) errs.push(`vocabulary size: 2–${L.maxVocab} (got ${V})`);
  if (!(Number.isInteger(dM) && dM >= 4 && dM <= L.maxD)) errs.push(`dModel: 4–${L.maxD} (got ${dM})`);
  if (!(Number.isInteger(H) && H >= 1 && H <= L.maxHeads && dM % H === 0)) errs.push(`heads: 1–${L.maxHeads} and must divide dModel (got ${H})`);
  if (!(Number.isInteger(dff) && dff >= 4 && dff <= L.maxDff)) errs.push(`dff: 4–${L.maxDff} (got ${dff})`);
  if (!(Number.isInteger(Tmax) && Tmax >= 2 && Tmax <= L.maxT)) errs.push(`context: 2–${L.maxT} positions (got ${Tmax})`);
  if (!(Number.isInteger(nb) && nb >= 1 && nb <= L.maxBlocks)) errs.push(`nBlocks: 1–${L.maxBlocks} (got ${nb})`);
  if (errs.length) return { errors: errs };
  const seed = Number.isInteger(d.seed) && d.seed > 0 ? d.seed : 1;
  let model: TfModel = tfInit({ V, d: dM, heads: H, dff, Tmax, nBlocks: nb }, seed);
  const hadWeights = !!m.E;
  if (hadWeights) {
    const ln = (p: any, path: string): LNParams | null => tensor(p?.g, [dM], `${path}.g`, errs) && tensor(p?.b, [dM], `${path}.b`, errs) ? { g: p.g, b: p.b } : null;
    tensor(m.E, [V, dM], 'E', errs); tensor(m.P, [Tmax, dM], 'P', errs);
    const lnf = ln(m.lnf, 'lnf');
    if (!Array.isArray(m.blocks) || m.blocks.length !== nb) errs.push(`blocks: expected ${nb} blocks`);
    const blocks: TfBlock[] = (m.blocks ?? []).map((B: any, i: number) => {
      const p = `blocks[${i}]`;
      const sq = ['Wq', 'Wk', 'Wv', 'Wo'].every(k => tensor(B?.[k], [dM, dM], `${p}.${k}`, errs)) && ['bq', 'bk', 'bv', 'bo', 'b2'].every(k => tensor(B?.[k], [dM], `${p}.${k}`, errs));
      const mlp = tensor(B?.W1, [dM, dff], `${p}.W1`, errs) && tensor(B?.b1, [dff], `${p}.b1`, errs) && tensor(B?.W2, [dff, dM], `${p}.W2`, errs);
      const l1 = ln(B?.ln1, `${p}.ln1`), l2 = ln(B?.ln2, `${p}.ln2`);
      return sq && mlp && l1 && l2 ? { ln1: l1, Wq: B.Wq, bq: B.bq, Wk: B.Wk, bk: B.bk, Wv: B.Wv, bv: B.bv, Wo: B.Wo, bo: B.bo, ln2: l2, W1: B.W1, b1: B.b1, W2: B.W2, b2: B.b2 } : null;
    });
    if (errs.length) return { errors: errs.slice(0, 6) };
    model = { V, d: dM, heads: H, dff, Tmax, E: m.E, P: m.P, blocks, lnf: lnf! };
  }
  const eta = d.learningRate ?? 0.1;
  if (!(typeof eta === 'number' && eta >= 0.001 && eta <= 5)) return { errors: ['learningRate: must be 0.001–5'] };
  const vocab: string[] = Array.isArray(d.vocab) && d.vocab.length === V ? d.vocab.map(String) : Array.from({ length: V }, (_, i) => String.fromCharCode(65 + i));
  let data: SeqData | undefined;
  if (d.dataset?.samples) {
    const r = parseTfSeq(JSON.stringify({ ...d.dataset, vocab, classes: vocab }), d.dataset.name ?? 'dataset');
    if (!r.data) return { errors: r.errors.map(e => `dataset: ${e}`) };
    if (r.data.samples.some(s => s.x.length > Tmax)) return { errors: [`dataset: sequences are longer than the model's ${Tmax} positions`] };
    data = r.data;
  }
  const P = TF_PRESETS.tiny_lm_cycle;
  return { model: { ...P, id: 'tiny_lm_cycle', name: `Custom: ${base}`, modelName: base, hadWeights, learningRate: eta, seed, convergenceLoss: 0.05,
    whatToTry: 'Your uploaded Transformer. Press Forward, or Play to train it, then click an op to inspect it.',
    model, vocab, samples: data?.samples ?? [], datasetName: data?.name ?? '' }, errors: [] };
}

export const fitsTf = (m: Pick<TfModel, 'V' | 'Tmax'>, ds: SeqData) => ds.vocab.length === m.V && ds.samples.every(s => s.x.length <= m.Tmax);
export const describeTf = (m: TfModel) => `${m.blocks.length} block${m.blocks.length > 1 ? 's' : ''} · d = ${m.d} · ${m.heads} head${m.heads > 1 ? 's' : ''} · MLP ${m.d} → ${m.dff} → ${m.d} · ${m.Tmax} positions · vocab ${m.V} · ${paramCount(m)} parameters`;

export const TF_SNIPPET_TORCH = `import json, math, torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):                  # pre-LN: LN -> attention -> (+) -> LN -> MLP -> (+)
    def __init__(s, d, heads, dff):
        super().__init__(); s.h = heads
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
        s.fc1, s.fc2 = nn.Linear(d, dff), nn.Linear(dff, d)
    def forward(s, x):
        T, d = x.shape; dh = d // s.h; a = s.ln1(x)
        q, k, v = (f(a).view(T, s.h, dh).transpose(0, 1) for f in (s.q, s.k, s.v))
        S = q @ k.transpose(1, 2) / math.sqrt(dh)
        S = S.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        x = x + s.o((S.softmax(-1) @ v).transpose(0, 1).reshape(T, d))
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x)), approximate="tanh"))

class TinyGPT(nn.Module):
    def __init__(s, V, d=16, heads=2, dff=64, context=8, n_blocks=1):
        super().__init__()
        s.E, s.P = nn.Embedding(V, d), nn.Embedding(context, d)
        s.blocks = nn.ModuleList(Block(d, heads, dff) for _ in range(n_blocks)); s.lnf = nn.LayerNorm(d)
    def forward(s, x):                   # x: LongTensor [T] -> logits [T, V] (tied unembedding)
        h = s.E(x) + s.P(torch.arange(len(x)))
        for b in s.blocks: h = b(h)
        return s.lnf(h) @ s.E.weight.T

def export_tiny_gpt(model, vocab, path="my_transformer.json", name="my_transformer"):
    t = lambda w: w.detach().double().tolist()
    W = lambda lin: t(lin.weight.T)      # stored [in][out]: y = x W + b
    ln = lambda l: {"g": t(l.weight), "b": t(l.bias)}
    blocks = [{"ln1": ln(b.ln1), "Wq": W(b.q), "bq": t(b.q.bias), "Wk": W(b.k), "bk": t(b.k.bias),
               "Wv": W(b.v), "bv": t(b.v.bias), "Wo": W(b.o), "bo": t(b.o.bias), "ln2": ln(b.ln2),
               "W1": W(b.fc1), "b1": t(b.fc1.bias), "W2": W(b.fc2), "b2": t(b.fc2.bias)} for b in model.blocks]
    d = model.E.weight.shape[1]
    out = {"format": "ai-nv-transformer", "name": name, "vocab": list(map(str, vocab)), "dModel": d,
           "heads": model.blocks[0].h, "dff": model.blocks[0].fc1.out_features, "context": model.P.weight.shape[0],
           "nBlocks": len(blocks), "E": t(model.E.weight), "P": t(model.P.weight), "blocks": blocks,
           "lnf": ln(model.lnf), "learningRate": 0.1}
    json.dump(out, open(path, "w"))`;
