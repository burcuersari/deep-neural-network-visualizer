// Spec v3.5 §19: parsing and validation for uploaded models and datasets (pure, no DOM).
import { initLayers } from './engine.ts';
import type { ActivationType, BiasInitType, DataSample, DenseLayer, InitType, LossType } from './engine.ts';
import type { DatasetConfig } from './presets.ts';

export const LIMITS = { maxDense: 5, maxUnits: 16, maxSamples: 256, maxCols: 16, maxClasses: 16, maxBytes: 1_000_000, maxAbsWeight: 1e4 };

export interface ParsedModel {
  name: string; inputDim: number; layers: DenseLayer[]; hadWeights: boolean;
  learningRate: number; loss: LossType; seed: number; dataset?: DatasetConfig; notices: string[];
}

const ACT_ALIASES: Record<string, ActivationType> = {
  relu: 'relu', leaky_relu: 'leaky_relu', leakyrelu: 'leaky_relu', 'leaky-relu': 'leaky_relu', sigmoid: 'sigmoid', logistic: 'sigmoid',
  tanh: 'tanh', linear: 'linear', identity: 'linear', none: 'linear', '': 'linear',
};
const REJECT = /softmax|dropout|batch|norm|conv|lstm|gru|rnn|attention|embedding|pool/i;
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function checkDataset(d: unknown, inDim: number, outDim: number, errs: string[], path: string): DatasetConfig | undefined {
  const o = d as { samples?: unknown; name?: unknown; meta?: unknown };
  const arr = Array.isArray(d) ? d : o?.samples;
  if (!Array.isArray(arr)) { errs.push(`${path}: expected a samples array`); return; }
  if (arr.length < 1 || arr.length > LIMITS.maxSamples) { errs.push(`${path}: needs 1–${LIMITS.maxSamples} samples, got ${arr.length}`); return; }
  const samples: DataSample[] = [];
  arr.forEach((s: { x?: unknown; y?: unknown }, i: number) => {
    if (!Array.isArray(s?.x) || !Array.isArray(s?.y)) { errs.push(`${path}.samples[${i}]: needs x and y arrays`); return; }
    if (s.x.length !== inDim) errs.push(`${path}.samples[${i}].x: expected ${inDim} values, got ${s.x.length}`);
    if (s.y.length !== outDim) errs.push(`${path}.samples[${i}].y: expected ${outDim} values, got ${s.y.length}`);
    if (![...s.x, ...s.y].every(v => isNum(v) && v >= -100 && v <= 100)) errs.push(`${path}.samples[${i}]: values must be finite and in [-100, 100]`);
    samples.push({ x: s.x as number[], y: s.y as number[] });
  });
  return { id: 'custom', name: typeof o?.name === 'string' ? o.name : 'Uploaded dataset', samples, ...(o?.meta ? { meta: o.meta } : {}) } as DatasetConfig;
}

/** Accepts an AI-NV export (schema 1.0/1.1) or the Simple MLP format (§19.2). */
export function parseModel(text: string, fileName = 'model'): { model?: ParsedModel; errors: string[] } {
  const errors: string[] = [], notices: string[] = [];
  let d: any;
  try { d = JSON.parse(text); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
  if (!d || typeof d !== 'object' || !Array.isArray(d.layers)) return { errors: ['A model file needs a "layers" array (an AI-NV export or the "ai-nv-mlp" format).'] };
  if (d.family && !['mlp', 'fnn'].includes(String(d.family).toLowerCase())) return { errors: [`family "${d.family}" is not part of the MLP family; only MLP uploads are supported in this version.`] };
  const isExport = typeof d.schemaVersion === 'string';
  if (isExport && !['1.0', '1.1'].includes(d.schemaVersion)) return { errors: [`schemaVersion "${d.schemaVersion}" is not supported (use 1.0 or 1.1).`] };
  // normalise to { inputDim, rows: {units, activation, weights?, biases?, initialization?, biasInit?}[] }
  let inputDim: number; let rows: any[];
  if (isExport) {
    if (d.layers[0]?.kind !== 'input') return { errors: ['layers[0] must be the input layer ({ "kind": "input", "dim": n }).'] };
    inputDim = d.layers[0].dim; rows = d.layers.slice(1).map((L: any) => ({ ...L, units: L.outputDim }));
  } else {
    inputDim = d.inputDim ?? d.input_dim ?? (Array.isArray(d.layers[0]?.weights?.[0]) ? d.layers[0].weights[0].length : undefined);
    rows = d.layers;
  }
  if (!Number.isInteger(inputDim) || inputDim < 1 || inputDim > LIMITS.maxUnits) errors.push(`inputDim: must be a whole number 1–${LIMITS.maxUnits}, got ${inputDim}`);
  if (rows.length < 1 || rows.length > LIMITS.maxDense) errors.push(`layers: an MLP here has 1–${LIMITS.maxDense} dense layers (≤ 6 layers with the input), got ${rows.length}`);
  const off = isExport ? 1 : 0;
  let prev = inputDim, withW = 0;
  const layers: DenseLayer[] = [];
  rows.forEach((r, i) => {
    const p = `layers[${i + off}]`;
    if (r?.type && REJECT.test(String(r.type))) { errors.push(`${p}: "${r.type}" is not part of the MLP family`); return; }
    const actRaw = String(r?.activation ?? 'linear').toLowerCase().replace(/\s/g, '');
    if (REJECT.test(actRaw)) { errors.push(`${p}.activation: "${r.activation}" is not part of the MLP family (no Softmax here; use Sigmoid with BCE)`); return; }
    const activation = ACT_ALIASES[actRaw];
    if (!activation) errors.push(`${p}.activation: "${r.activation}" is not supported (relu, leaky_relu, sigmoid, tanh, linear)`);
    const units = r?.units;
    if (!Number.isInteger(units) || units < 1 || units > LIMITS.maxUnits) errors.push(`${p}.units: must be a whole number 1–${LIMITS.maxUnits}, got ${units}`);
    if (isExport && r.inputDim !== prev) errors.push(`${p}.inputDim: expected ${prev}, got ${r.inputDim}`);
    const hasW = r?.weights !== undefined || r?.biases !== undefined;
    if (hasW) {
      withW++;
      if (!Array.isArray(r.weights) || r.weights.length !== units) errors.push(`${p}.weights: expected ${units} rows (units × inputs), got ${Array.isArray(r.weights) ? r.weights.length : typeof r.weights}`);
      else r.weights.forEach((row: unknown, j: number) => {
        if (!Array.isArray(row) || row.length !== prev) errors.push(`${p}.weights[${j}]: expected ${prev} values, got ${Array.isArray(row) ? row.length : typeof row}`);
        else if (!row.every(v => isNum(v) && Math.abs(v) <= LIMITS.maxAbsWeight)) errors.push(`${p}.weights[${j}]: values must be finite with |v| ≤ 10⁴`);
      });
      if (!Array.isArray(r.biases) || r.biases.length !== units) errors.push(`${p}.biases: expected ${units} values, got ${Array.isArray(r.biases) ? r.biases.length : typeof r.biases}`);
      else if (!r.biases.every((v: unknown) => isNum(v) && Math.abs(v as number) <= LIMITS.maxAbsWeight)) errors.push(`${p}.biases: values must be finite with |v| ≤ 10⁴`);
    }
    const initialization: InitType = ['auto', 'he', 'xavier', 'uniform'].includes(r?.initialization) ? r.initialization : 'auto';
    const biasInit: BiasInitType = isNum(r?.biasInit) ? r.biasInit : 'auto';
    layers.push({ id: `L${i + 1}`, name: `Layer ${i + 1}`, kind: i === rows.length - 1 ? 'output' : 'hidden', inputDim: prev, outputDim: units, activation: activation ?? 'linear', initialization, biasInit, weights: hasW ? r.weights : [], biases: hasW ? r.biases : [] });
    prev = Number.isInteger(units) ? units : prev;
  });
  if (withW && withW !== rows.length) errors.push('Either every layer has weights and biases, or none does (then they are drawn from the seed).');
  let learningRate = 0.1;
  if (d.learningRate !== undefined) { if (isNum(d.learningRate) && d.learningRate >= 0.001 && d.learningRate <= 5) learningRate = d.learningRate; else errors.push('learningRate: must be 0.001–5'); }
  let loss: LossType = 'mse';
  const lraw = String(d.lossFunction ?? d.loss ?? 'mse').toLowerCase();
  if (lraw === 'bce') { if (layers.length && layers[layers.length - 1].activation === 'sigmoid') loss = 'bce'; else notices.push('BCE needs a Sigmoid output layer, so MSE is used.'); }
  else if (lraw !== 'mse') errors.push(`loss: "${lraw}" is not supported (mse or bce)`);
  const seed = isNum(d.seed) ? (d.seed >>> 0) || 1 : 1;
  let dataset: DatasetConfig | undefined;
  if (d.dataset && !errors.length) dataset = checkDataset(d.dataset, inputDim, prev, errors, 'dataset');
  if (errors.length) return { errors };
  const final = withW ? layers : initLayers(layers, seed);
  if (!withW) notices.push(`No weights in the file: drawn from seed ${seed}.`);
  const name = String(d.name ?? d.modelName ?? fileName.replace(/\.[^.]+$/, '')).slice(0, 40) || 'model';
  return { model: { name, inputDim, layers: final, hadWeights: !!withW, learningRate, loss, seed, dataset, notices }, errors: [] };
}

// ---------------- datasets
export interface Table { headers: string[]; rows: string[][] }
export type ParsedData = { kind: 'samples'; dataset: DatasetConfig } | { kind: 'table'; table: Table };

export function detectDelimiter(firstLine: string): string {
  const cands = [',', ';', '\t'];
  let best = ',', bestN = 0;
  for (const c of cands) { const n = splitCsvLine(firstLine, c).length; if (n > bestN) { best = c; bestN = n; } }
  return best;
}
function splitCsvLine(line: string, delim: string): string[] { return parseCsv(line, delim)[0] ?? []; }
/** RFC 4180 parser: quotes, doubled quotes, delimiters and newlines inside quotes. */
export function parseCsv(text: string, delim: string): string[][] {
  const out: string[][] = []; let row: string[] = [], cell = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; }
      else cell += ch;
    } else if (ch === '"' && cell === '') q = true;
    else if (ch === delim) { row.push(cell); cell = ''; }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && text[i + 1] === '\n') i++; row.push(cell); out.push(row); row = []; cell = ''; }
    else cell += ch;
  }
  if (cell !== '' || row.length) { row.push(cell); out.push(row); }
  return out.filter(r => !(r.length === 1 && r[0].trim() === ''));
}

export function parseDataFile(text: string, fileName = ''): { data?: ParsedData; errors: string[] } {
  if (text.length > LIMITS.maxBytes) return { errors: ['The file is larger than 1 MB.'] };
  const t = text.replace(/^﻿/, '').trim();
  if (!t) return { errors: ['The file is empty.'] };
  if (t[0] === '{' || t[0] === '[') {
    let d: any;
    try { d = JSON.parse(t); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
    if (d && !Array.isArray(d) && Array.isArray(d.layers)) return { errors: ['This looks like a model file. Use the Model tab for it.'] };
    const arr = Array.isArray(d) ? d : Array.isArray(d?.samples) ? d.samples : Array.isArray(d?.dataset?.samples) ? d.dataset.samples : null;
    if (!arr || !arr.length) return { errors: ['Expected a samples array, an array of {x, y}, or an array of row objects.'] };
    if (Array.isArray(arr[0]?.x) && Array.isArray(arr[0]?.y)) {
      const inDim = arr[0].x.length, outDim = arr[0].y.length, errs: string[] = [];
      if (inDim < 1 || inDim > LIMITS.maxCols || outDim < 1 || outDim > LIMITS.maxCols) return { errors: [`x and y need 1–${LIMITS.maxCols} values each.`] };
      const ds = checkDataset({ samples: arr, name: d?.name ?? d?.dataset?.name ?? fileName, meta: d?.meta ?? d?.dataset?.meta }, inDim, outDim, errs, 'samples');
      return errs.length ? { errors: errs.slice(0, 12) } : { data: { kind: 'samples', dataset: ds! }, errors: [] };
    }
    if (typeof arr[0] === 'object' && arr[0] !== null) {
      const headers = Array.from(new Set(arr.flatMap((o: object) => Object.keys(o)))) as string[];
      return { data: { kind: 'table', table: { headers, rows: arr.map((o: Record<string, unknown>) => headers.map(h => o[h] === undefined || o[h] === null ? '' : String(o[h]))) } }, errors: [] };
    }
    return { errors: ['Unrecognised JSON layout.'] };
  }
  const firstLine = t.split(/\r?\n/, 1)[0];
  const rows = parseCsv(t, /\.tsv$/i.test(fileName) ? '\t' : detectDelimiter(firstLine));
  if (rows.length < 2) return { errors: ['A CSV needs a header row and at least one data row.'] };
  const headers = rows[0].map((h, i) => h.trim() || `column ${i + 1}`);
  return { data: { kind: 'table', table: { headers, rows: rows.slice(1).map(r => headers.map((_, i) => (r[i] ?? '').trim())) } }, errors: [] };
}

export type Role = 'input' | 'target' | 'ignore';
const numOk = (s: string) => s !== '' && Number.isFinite(Number(s));
export function columnIsNumeric(t: Table, c: number) { const vals = t.rows.map(r => r[c]).filter(v => v !== ''); return vals.length > 0 && vals.every(numOk); }
export function defaultRoles(t: Table): Role[] {
  const last = t.headers.length - 1;
  return t.headers.map((_, c) => c === last ? 'target' : columnIsNumeric(t, c) ? 'input' : 'ignore');
}
export function suggestScaleInputs(t: Table, roles: Role[]) {
  return roles.some((r, c) => r === 'input' && t.rows.some(row => numOk(row[c]) && Math.abs(Number(row[c])) > 1));
}

export interface BuildOpts { scaleInputs: boolean; scaleTargets: boolean; name: string }
export function buildDataset(t: Table, roles: Role[], o: BuildOpts): { dataset?: DatasetConfig; skipped: number; errors: string[]; classes?: string[] } {
  const errors: string[] = [];
  const inC = roles.map((r, c) => r === 'input' ? c : -1).filter(c => c >= 0);
  const tgC = roles.map((r, c) => r === 'target' ? c : -1).filter(c => c >= 0);
  if (!inC.length) errors.push('Choose at least one input column.');
  if (!tgC.length) errors.push('Choose at least one target column.');
  if (inC.length > LIMITS.maxCols) errors.push(`At most ${LIMITS.maxCols} input columns (you chose ${inC.length}).`);
  for (const c of inC) if (!columnIsNumeric(t, c)) errors.push(`Input column "${t.headers[c]}" has non-numeric values; set it to Ignore.`);
  const catT = tgC.filter(c => !columnIsNumeric(t, c));
  if (catT.length && tgC.length > 1) errors.push('A text (categorical) target must be the only target column.');
  let classes: string[] | undefined;
  if (catT.length === 1 && tgC.length === 1) {
    classes = Array.from(new Set(t.rows.map(r => r[catT[0]]).filter(v => v !== ''))).sort((a, b) => a.localeCompare(b));
    if (classes.length > LIMITS.maxClasses) errors.push(`The target "${t.headers[catT[0]]}" has ${classes.length} classes; at most ${LIMITS.maxClasses} can be one-hot encoded.`);
    if (classes.length < 2) errors.push(`The target "${t.headers[catT[0]]}" needs at least 2 classes.`);
  }
  const outDim = classes ? classes.length : tgC.length;
  if (!classes && outDim > LIMITS.maxCols) errors.push(`At most ${LIMITS.maxCols} target columns.`);
  if (errors.length) return { errors, skipped: 0 };
  let skipped = 0;
  const raw: { x: number[]; y: number[] }[] = [];
  for (const r of t.rows) {
    if (!inC.every(c => numOk(r[c]))) { skipped++; continue; }
    let y: number[];
    if (classes) { const v = r[tgC[0]]; if (v === '') { skipped++; continue; } y = classes.map(cl => (cl === v ? 1 : 0)); }
    else { if (!tgC.every(c => numOk(r[c]))) { skipped++; continue; } y = tgC.map(c => Number(r[c])); }
    raw.push({ x: inC.map(c => Number(r[c])), y });
  }
  if (!raw.length) return { errors: ['No usable rows: every row has an empty or non-numeric value in a chosen column.'], skipped };
  if (raw.length > LIMITS.maxSamples) return { errors: [`${raw.length} usable rows; the limit is ${LIMITS.maxSamples} so every sample stays inspectable. Upload a sample of your data.`], skipped };
  const range = (vals: number[][], k: number): [number, number] => { const v = vals.map(r => r[k]); return [Math.min(...v), Math.max(...v)]; };
  const sc = (v: number, [lo, hi]: [number, number]) => (hi === lo ? 0 : (v - lo) / (hi - lo));
  const inRanges = inC.map((_, k) => range(raw.map(r => r.x), k));
  const tgRanges = classes ? undefined : tgC.map((_, k) => range(raw.map(r => r.y), k));
  const round = (v: number) => Math.round(v * 1e6) / 1e6;
  const samples = raw.map(r => ({
    x: r.x.map((v, k) => round(o.scaleInputs ? sc(v, inRanges[k]) : v)),
    y: r.y.map((v, k) => round(o.scaleTargets && tgRanges ? sc(v, tgRanges[k]) : v)),
  }));
  const bad = samples.findIndex(s => [...s.x, ...s.y].some(v => v < -100 || v > 100));
  if (bad >= 0) return { errors: [`Row ${bad + 1} has a value outside [-100, 100]. Turn on scaling or rescale the data.`], skipped };
  const meta: NonNullable<DatasetConfig['meta']> = { columns: { inputs: inC.map(c => t.headers[c]), targets: classes ?? tgC.map(c => t.headers[c]) } };
  if (classes) meta.classes = classes;
  if (o.scaleInputs || (o.scaleTargets && tgRanges)) meta.scaling = { ...(o.scaleInputs ? { inputs: inRanges } : {}), ...(o.scaleTargets && tgRanges ? { targets: tgRanges } : {}) };
  return { dataset: { id: 'custom', name: o.name, samples, meta }, skipped, errors: [], classes };
}

export const SNIPPET_TORCH = `import json, torch.nn as nn

def export_mlp(model: nn.Sequential, input_dim: int, path="my_model.json", name="my_model"):
    acts = {nn.ReLU: "relu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh", nn.Identity: "linear"}
    layers = []
    for m in model:
        if isinstance(m, nn.Linear):
            layers.append({"units": m.out_features, "activation": "linear",
                           "weights": m.weight.detach().tolist(),   # units x inputs
                           "biases": m.bias.detach().tolist()})
        elif isinstance(m, nn.LeakyReLU) and abs(m.negative_slope - 0.01) < 1e-12:
            layers[-1]["activation"] = "leaky_relu"
        elif type(m) in acts:
            layers[-1]["activation"] = acts[type(m)]
        else:
            raise ValueError(f"{type(m).__name__} is not supported (Linear + ReLU/LeakyReLU/Sigmoid/Tanh only)")
    json.dump({"format": "ai-nv-mlp", "name": name, "inputDim": input_dim, "layers": layers}, open(path, "w"))

# example: export_mlp(nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid()), input_dim=2)`;

export const SNIPPET_KERAS = `import json
from tensorflow import keras

def export_mlp(model: keras.Sequential, path="my_model.json", name="my_model"):
    ok = {"relu", "sigmoid", "tanh", "linear"}
    layers = []
    for layer in model.layers:
        if not isinstance(layer, keras.layers.Dense):
            raise ValueError(f"{layer.__class__.__name__} is not supported (Dense layers only)")
        act = layer.activation.__name__
        if act not in ok:
            raise ValueError(f"activation {act} is not supported")
        kernel, bias = layer.get_weights()          # kernel is inputs x units
        layers.append({"units": int(kernel.shape[1]), "activation": act,
                       "weights": kernel.T.tolist(), "biases": bias.tolist()})
    input_dim = int(model.layers[0].get_weights()[0].shape[0])
    json.dump({"format": "ai-nv-mlp", "name": name, "inputDim": input_dim, "layers": layers}, open(path, "w"))`;
