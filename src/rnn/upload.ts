// RNN uploads (v3.8 §22): model files (AI-NV schema 2.0 export or the Simple RNN format the PyTorch snippet writes)
// and sequence datasets (text lines, labelled CSV, JSON). Everything is parsed in the browser.
import { rnnInit, GATES, paramCount } from './engine.ts';
import type { RnnModel, SeqSample, CellType, Affine, Gate } from './engine.ts';
import type { RnnCustom } from './sim.ts';
import { RNN_PRESETS } from './presets.ts';

export const RNN_UPLOAD_LIMITS = { maxVocab: 8, maxHidden: 16, minT: 2, maxT: 12, minClasses: 2, maxClasses: 8, maxSamples: 64, maxBytes: 1_000_000, maxAbs: 1e4 };
const L = RNN_UPLOAD_LIMITS;

export interface SeqData { name: string; vocab: string[]; classes: string[]; samples: SeqSample[]; task: 'next_token' | 'seq_to_one'; notes: string[] }

const shapeOf = (v: unknown): number[] => { const s: number[] = []; let t = v; while (Array.isArray(t)) { s.push(t.length); t = t[0]; } return s; };
function tensor(v: unknown, want: number[], path: string, errs: string[]): boolean {
  const got = shapeOf(v);
  if (JSON.stringify(got) !== JSON.stringify(want)) { errs.push(`${path}: expected shape [${want.join(', ')}], got [${got.join(', ')}]`); return false; }
  const ok = (x: unknown): boolean => Array.isArray(x) ? x.every(ok) : typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= L.maxAbs;
  if (!ok(v)) { errs.push(`${path}: every value must be a finite number with |v| ≤ 10⁴`); return false; }
  return true;
}

/** Tokenise one line: space-separated tokens when the line has spaces, otherwise one token per character. */
export const tokenize = (line: string) => line.trim().includes(' ') ? line.trim().split(/\s+/) : [...line.trim()];

/**
 * Text: one sequence per line. Next-token task: x = tokens[0..n−2], y = tokens[1..]; targets before `scoreFrom` are not scored.
 * CSV `sequence,label` (or a JSON file) gives a sequence-to-one task: only the last step is scored.
 */
export function parseSeqText(text: string, name: string, scoreFrom = 1): { data?: SeqData; errors: string[] } {
  if (text.length > L.maxBytes) return { errors: ['The file is larger than 1 MB.'] };
  const t = text.replace(/^﻿/, '').trim();
  if (t.startsWith('{') || t.startsWith('[')) return parseSeqJson(t, name);
  const lines = t.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  if (!lines.length) return { errors: ['No sequences found.'] };
  const errs: string[] = [], notes: string[] = [];
  const csv = lines.every(l => /[,;\t]/.test(l));
  if (csv) {
    const sep = lines[0].includes('\t') ? '\t' : lines[0].includes(';') ? ';' : ',';
    let rows = lines.map(l => { const i = l.lastIndexOf(sep); return [l.slice(0, i).trim(), l.slice(i + 1).trim()]; });
    if (/^(sequence|seq|text|input|x)$/i.test(rows[0][0]) && /^(label|class|y|target)$/i.test(rows[0][1])) rows = rows.slice(1);
    const seqs = rows.map(r => tokenize(r[0])), labels = rows.map(r => r[1]);
    const vocab = [...new Set(seqs.flat())].sort(), classes = [...new Set(labels)].sort();
    checkCommon(vocab, seqs.map(s => s.length), rows.length, errs, 'sequence');
    if (classes.length < L.minClasses || classes.length > L.maxClasses) errs.push(`labels: ${classes.length} classes, need 2–8`);
    if (errs.length) return { errors: errs };
    const samples = seqs.map((s, n) => ({ x: s.map(tok => vocab.indexOf(tok)), y: s.map((_, i) => i === s.length - 1 ? classes.indexOf(labels[n]) : 0), mask: s.map((_, i) => i === s.length - 1) }));
    notes.push(`${rows.length} sequences, sequence-to-one: only the last step is scored`);
    return { data: { name, vocab, classes, samples, task: 'seq_to_one', notes }, errors: [] };
  }
  const seqs = lines.map(tokenize);
  const vocab = [...new Set(seqs.flat())].sort();
  checkCommon(vocab, seqs.map(s => s.length - 1), seqs.length, errs, 'line');
  if (seqs.some(s => s.length < 3)) errs.push('every line needs at least 3 tokens (2 inputs and their next tokens)');
  if (!(scoreFrom >= 1 && scoreFrom <= 11)) errs.push('score from: 1–11');
  if (errs.length) return { errors: errs };
  const samples = seqs.map(s => { const ids = s.map(tok => vocab.indexOf(tok)); return { x: ids.slice(0, -1), y: ids.slice(1), mask: ids.slice(1).map((_, i) => i + 1 >= scoreFrom) }; });
  if (samples.some(s => !s.mask.some(Boolean))) return { errors: [`score from step ${scoreFrom}: some lines are too short to have any scored target`] };
  notes.push(`${seqs.length} sequences, next-token prediction${scoreFrom > 1 ? `; targets before step ${scoreFrom} are not scored` : ''}`);
  return { data: { name, vocab, classes: vocab, samples, task: 'next_token', notes }, errors: [] };
}
function checkCommon(vocab: string[], lens: number[], n: number, errs: string[], what: string) {
  if (vocab.length > L.maxVocab) errs.push(`vocabulary: ${vocab.length} different tokens (${vocab.slice(0, 12).join(' ')}${vocab.length > 12 ? ' …' : ''}); at most 8`);
  if (vocab.length < 2) errs.push('vocabulary: at least 2 different tokens');
  const bad = lens.findIndex(l => l < L.minT || l > L.maxT);
  if (bad >= 0) errs.push(`${what} ${bad + 1}: ${lens[bad]} timesteps; sequences must have 2–12 steps`);
  if (n > L.maxSamples) errs.push(`${n} sequences: at most 64`);
}
function parseSeqJson(text: string, name: string): { data?: SeqData; errors: string[] } {
  let d: any; try { d = JSON.parse(text); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
  if (d?.schemaVersion === '2.0') d = { ...d.dataset, vocab: d.vocab, classes: d.classes, task: d.task };
  const raw = Array.isArray(d) ? d : d?.samples;
  if (!Array.isArray(raw)) return { errors: ['JSON: expected { "samples": [{ "x": [...], "y": [...] }] }'] };
  const errs: string[] = [];
  const strTok = raw.some((s: any) => typeof s.x?.[0] === 'string');
  const vocab: string[] = Array.isArray(d.vocab) ? d.vocab.map(String) : strTok ? [...new Set<string>(raw.flatMap((s: any) => s.x))].sort() : Array.from({ length: Math.max(...raw.flatMap((s: any) => s.x)) + 1 }, (_, i) => String(i));
  const seqToOne = raw.every((s: any) => !Array.isArray(s.y));
  const labels: string[] = raw.flatMap((s: any) => Array.isArray(s.y) ? s.y : [s.y]).map(String);
  const classes: string[] = Array.isArray(d.classes) ? d.classes.map(String) : seqToOne ? [...new Set(labels)].sort() : vocab;
  const idx = (arr: string[], v: unknown) => typeof v === 'number' ? v : arr.indexOf(String(v));
  const samples: SeqSample[] = raw.map((s: any) => {
    const x = (s.x ?? []).map((v: unknown) => idx(vocab, v));
    if (seqToOne) return { x, y: x.map((_: number, i: number) => i === x.length - 1 ? idx(classes, s.y) : 0), mask: x.map((_: number, i: number) => i === x.length - 1) };
    const y = s.y.map((v: unknown) => idx(classes, v));
    return { x, y, mask: Array.isArray(s.mask) ? s.mask.map(Boolean) : y.map(() => true) };
  });
  checkCommon(vocab, samples.map(s => s.x.length), samples.length, errs, 'sample');
  if (classes.length < L.minClasses || classes.length > L.maxClasses) errs.push(`classes: ${classes.length}, need 2–8`);
  samples.forEach((s, n) => {
    if (s.x.some(v => !(Number.isInteger(v) && v >= 0 && v < vocab.length))) errs.push(`samples[${n}].x: unknown token`);
    if (s.y.length !== s.x.length || s.mask.length !== s.x.length) errs.push(`samples[${n}]: x, y and mask must have the same length`);
    if (s.y.some((v, i) => s.mask[i] && !(Number.isInteger(v) && v >= 0 && v < classes.length))) errs.push(`samples[${n}].y: unknown class`);
    if (!s.mask.some(Boolean)) errs.push(`samples[${n}]: no scored step`);
  });
  if (errs.length) return { errors: errs.slice(0, 6) };
  return { data: { name: d.name ?? name, vocab, classes, samples, task: seqToOne ? 'seq_to_one' : (d.task ?? 'next_token'), notes: [`${samples.length} sequences from JSON`] }, errors: [] };
}

/** Model files: AI-NV export (schemaVersion "2.0", family "rnn") or { "format": "ai-nv-rnn", "cell", "vocabSize"|"vocab", "hidden", "classes", "weights"? }. */
export function parseRnnModel(text: string, fileName = 'model'): { model?: RnnCustom; errors: string[] } {
  if (text.length > L.maxBytes) return { errors: ['The file is larger than 1 MB.'] };
  let d: any; try { d = JSON.parse(text.replace(/^﻿/, '')); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
  if (!d || typeof d !== 'object') return { errors: ['Expected a JSON object.'] };
  const errs: string[] = [];
  const base = String(d.modelName ?? d.name ?? fileName.replace(/\.[^.]+$/, '') ?? 'model').slice(0, 40);
  let cell: CellType, V: number, H: number, K: number, w: any;
  if (d.schemaVersion === '2.0') {
    if (d.family !== 'rnn') return { errors: [`family "${d.family}" is not the RNN family.`] };
    const m = d.model ?? {};
    cell = m.cell; V = m.vocabSize; H = m.hidden; K = m.classes; w = m.rnn || m.lstm ? { rnn: m.rnn, lstm: m.lstm, Why: m.Why, by: m.by } : null;
  } else if (d.format === 'ai-nv-rnn') {
    cell = String(d.cell ?? 'rnn').toLowerCase() as CellType; V = d.vocabSize ?? d.vocab?.length; H = d.hidden; K = d.numClasses ?? d.classes?.length ?? V; w = d.weights ?? null;
  } else if (Array.isArray(d.layers) || d.graph) return { errors: ['This is not an RNN model. Switch the Model menu to MLP or CNN to upload it.'] };
  else return { errors: ['Unrecognised model file: expected an AI-NV RNN export (schemaVersion "2.0", family "rnn") or { "format": "ai-nv-rnn", "cell": "rnn" | "lstm", "vocab": [...], "hidden": 8 }.'] };
  if (/gru/i.test(String(cell))) errs.push('cell: GRU is out of scope (vanilla RNN and LSTM only)');
  else if (cell !== 'rnn' && cell !== 'lstm') errs.push(`cell: "${cell}" — use "rnn" (tanh) or "lstm"`);
  if (d.bidirectional || (d.numLayers ?? 1) > 1) errs.push('only one recurrent layer, not bidirectional');
  if (!(Number.isInteger(V) && V >= 2 && V <= L.maxVocab)) errs.push(`vocabulary size: 2–8 (got ${V})`);
  if (!(Number.isInteger(H) && H >= 1 && H <= L.maxHidden)) errs.push(`hidden: 1–16 (got ${H})`);
  if (!(Number.isInteger(K) && K >= L.minClasses && K <= L.maxClasses)) errs.push(`classes: 2–8 (got ${K})`);
  if (errs.length) return { errors: errs };
  const seed = Number.isInteger(d.seed) && d.seed > 0 ? d.seed : 1;
  let model = rnnInit({ cell, V, H, K }, seed);
  const hadWeights = !!w;
  if (w) {
    const aff = (a: any, p: string): Affine | null => { const ok = tensor(a?.Wx, [H, V], `${p}.Wx`, errs) && tensor(a?.Wh, [H, H], `${p}.Wh`, errs) && tensor(a?.b, [H], `${p}.b`, errs); return ok ? { Wx: a.Wx, Wh: a.Wh, b: a.b } : null; };
    const okHead = tensor(w.Why, [K, H], 'Why', errs) && tensor(w.by, [K], 'by', errs);
    if (cell === 'rnn') { const a = aff(w.rnn, 'rnn'); if (a && okHead) model = { ...model, rnn: a, Why: w.Why, by: w.by }; }
    else { const gs = Object.fromEntries(GATES.map(q => [q, aff(w.lstm?.[q], `lstm.${q}`)])) as Record<Gate, Affine | null>; if (GATES.every(q => gs[q]) && okHead) model = { ...model, lstm: gs as Record<Gate, Affine>, Why: w.Why, by: w.by }; }
    if (errs.length) return { errors: errs.slice(0, 6) };
  }
  const eta = d.learningRate ?? 0.1;
  if (!(typeof eta === 'number' && eta >= 0.001 && eta <= 5)) return { errors: ['learningRate: must be 0.001–5'] };
  const vocab: string[] = Array.isArray(d.vocab) && d.vocab.length === V ? d.vocab.map(String) : Array.from({ length: V }, (_, i) => String.fromCharCode(65 + i));
  const classes: string[] = Array.isArray(d.classes) && d.classes.length === K ? d.classes.map(String) : K === V ? vocab : Array.from({ length: K }, (_, i) => `class ${i}`);
  let data: SeqData | undefined;
  if (d.dataset?.samples) { const r = parseSeqJson(JSON.stringify({ ...d.dataset, vocab, classes }), d.dataset.name ?? 'dataset'); if (r.data) data = r.data; else return { errors: r.errors.map(e => `dataset: ${e}`) }; }
  const P = RNN_PRESETS.rnn_cycle;
  const custom: RnnCustom = {
    ...P, id: 'rnn_cycle', name: `Custom: ${base}`, modelName: base, hadWeights, learningRate: eta, seed, convergenceLoss: 0.05,
    whatToTry: 'Your uploaded RNN. Press Forward, or Play to train it, then click a timestep to inspect it.',
    model, vocab, classes, samples: data?.samples ?? [], datasetName: data?.name ?? '', task: data?.task ?? (K === V ? 'next_token' : 'seq_to_one'),
  };
  return { model: custom, errors: [] };
}

/** Does this dataset fit the model as it is (same vocabulary size and class count)? */
export const fitsModel = (m: Pick<RnnModel, 'V' | 'K'>, ds: SeqData) => ds.vocab.length === m.V && ds.classes.length === m.K;
/** A seeded starter model for a dataset (§22.4): vanilla RNN or LSTM, hidden 8. */
export function starterModel(ds: SeqData, cell: CellType = 'rnn', H = 8, seed = 1): RnnModel { return rnnInit({ cell, V: ds.vocab.length, H, K: ds.classes.length }, seed); }
export const describeModel = (m: RnnModel) => `${m.cell === 'lstm' ? 'LSTM' : 'Vanilla RNN (tanh)'} · vocab ${m.V} → hidden ${m.H} → ${m.K} classes · ${paramCount(m)} parameters`;

export const RNN_SNIPPET_TORCH = `import json, torch, torch.nn as nn

def export_rnn(rnn, head, vocab, classes=None, path="my_rnn.json", name="my_rnn"):
    """rnn: nn.RNN(nonlinearity="tanh") or nn.LSTM with one layer; head: nn.Linear(hidden, classes)."""
    assert rnn.num_layers == 1 and not rnn.bidirectional, "one layer, not bidirectional"
    H = rnn.hidden_size
    t = lambda x: x.detach().double().tolist()
    b = (rnn.bias_ih_l0 + rnn.bias_hh_l0) if rnn.bias else torch.zeros(rnn.weight_ih_l0.shape[0])
    if isinstance(rnn, nn.LSTM):
        cell, w = "lstm", {"lstm": {}}
        for k, q in enumerate("ifgo"):           # PyTorch stacks the gates as (i, f, g, o)
            s = slice(k * H, (k + 1) * H)
            w["lstm"][q] = {"Wx": t(rnn.weight_ih_l0[s]), "Wh": t(rnn.weight_hh_l0[s]), "b": t(b[s])}
    elif isinstance(rnn, nn.RNN) and rnn.nonlinearity == "tanh":
        cell, w = "rnn", {"rnn": {"Wx": t(rnn.weight_ih_l0), "Wh": t(rnn.weight_hh_l0), "b": t(b)}}
    else:
        raise ValueError("use nn.RNN(nonlinearity='tanh') or nn.LSTM (GRU is not supported)")
    w["Why"], w["by"] = t(head.weight), t(head.bias)
    out = {"format": "ai-nv-rnn", "name": name, "cell": cell, "vocab": list(map(str, vocab)),
           "hidden": H, "classes": list(map(str, classes or vocab)), "weights": w, "learningRate": 0.1}
    json.dump(out, open(path, "w"))`;
