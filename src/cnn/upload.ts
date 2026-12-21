// v3.6 §20: CNN model and image-dataset uploads. Pure functions (testable in Node).
import { cnnInit, shapes, paramCount } from './engine.ts';
import type { CnnOp, CnnSample, Map3, Padding } from './engine.ts';
import type { ActivationType } from '../engine.ts';
import { parseCsv, detectDelimiter } from '../upload.ts';

export const CNN_LIMITS = { minHW: 3, maxHW: 16, maxConv: 3, maxFilters: 8, maxDense: 2, maxUnits: 16, maxFlat: 512, minClasses: 2, maxClasses: 16, maxSamples: 64, maxFiles: 64, maxBytes: 1_000_000, maxAbs: 1e4 };

export interface ParsedCnn {
  name: string; ops: CnnOp[]; classes?: string[]; learningRate: number; seed: number; hadWeights: boolean;
  dataset?: ImageDataset;
}
export interface ImageDataset { name: string; samples: CnnSample[]; classes: string[]; notes: string[] }

const ACT: Record<string, ActivationType | 'softmax'> = { relu: 'relu', leaky_relu: 'leaky_relu', leakyrelu: 'leaky_relu', sigmoid: 'sigmoid', logistic: 'sigmoid', tanh: 'tanh', linear: 'linear', identity: 'linear', none: 'linear', softmax: 'softmax' };
const TYPE: Record<string, string> = { conv2d: 'conv2d', conv: 'conv2d', maxpool2d: 'maxpool2d', maxpooling2d: 'maxpool2d', maxpool: 'maxpool2d', avgpool2d: 'avgpool2d', averagepooling2d: 'avgpool2d', avgpool: 'avgpool2d', flatten: 'flatten', dense: 'dense', linear: 'dense' };
const REJECT = /lstm|gru|rnn|recurrent|attention|norm|dropout|embedding|transformer/i;

const shapeOf = (v: unknown): number[] => { const s: number[] = []; let t = v; while (Array.isArray(t)) { s.push(t.length); t = t[0]; } return s; };
function checkTensor(v: unknown, want: number[], path: string, errs: string[]): boolean {
  const got = shapeOf(v);
  const ok = (x: unknown, d: number): boolean => d === want.length ? typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= CNN_LIMITS.maxAbs : Array.isArray(x) && x.length === want[d] && x.every(y => ok(y, d + 1));
  if (JSON.stringify(got) !== JSON.stringify(want)) { errs.push(`${path}: expected shape [${want.join(', ')}], got [${got.join(', ')}]`); return false; }
  if (!ok(v, 0)) { errs.push(`${path}: every value must be a finite number with |v| ≤ 10⁴`); return false; }
  return true;
}
/** schema 2.0 tensor {shape, data} → nested array */
export function fromTensor(t: any): unknown {
  if (!t || !Array.isArray(t.shape) || !Array.isArray(t.data)) return t;
  const build = (off: number, dims: number[]): unknown => dims.length === 1 ? t.data.slice(off, off + dims[0]) : Array.from({ length: dims[0] }, (_, i) => build(off + i * dims.slice(1).reduce((a: number, b: number) => a * b, 1), dims.slice(1)));
  return t.shape.length ? build(0, t.shape) : t.data[0];
}

export interface Layer { type: string; filters?: number; kernel?: number; stride?: number; padding?: string; activation?: string; units?: number; weights?: unknown; biases?: unknown; name?: string; path: string }
/** Validates a normalised layer list against §12.1 / §20.1 and builds ops (missing weights → seeded init). */
export function buildOps(input: unknown, layers: Layer[], seed: number, errs: string[]): { ops?: CnnOp[]; hadWeights: boolean } {
  const inp = input as number[];
  if (!Array.isArray(inp) || inp.length !== 3 || !inp.every(Number.isInteger)) { errs.push('input: expected [channels, height, width], e.g. [1, 8, 8]'); return { hadWeights: false }; }
  if (inp[0] !== 1) errs.push(`input: ${inp[0]} channels — only 1-channel (grayscale) input is supported in Phase 3; RGB is deferred`);
  if (inp[1] < CNN_LIMITS.minHW || inp[1] > CNN_LIMITS.maxHW || inp[2] < CNN_LIMITS.minHW || inp[2] > CNN_LIMITS.maxHW) errs.push(`input: height and width must be 3–16 (got ${inp[1]} × ${inp[2]})`);
  const ops: CnnOp[] = [{ kind: 'input', id: 'in', name: 'Input', shape: [1, inp[1], inp[2]] }];
  let cur: number[] = [1, inp[1], inp[2]], convs = 0, denses = 0, missing = false;
  const nDense = Array.isArray(layers) ? layers.filter(x => TYPE[String(x.type ?? '').replace(/[^a-z0-9]/gi, '').toLowerCase()] === 'dense').length : 0;
  if (!Array.isArray(layers) || !layers.length) { errs.push('layers: expected a non-empty array'); return { hadWeights: false }; }
  layers.forEach((L, i) => {
    const p = L.path;
    const raw = String(L.type ?? '').replace(/[^a-z0-9]/gi, '').toLowerCase();
    if (REJECT.test(raw)) { errs.push(`${p}.type: "${L.type}" is not supported in the CNN family (Phase 3)`); return; }
    const t = TYPE[raw];
    if (!t) { errs.push(`${p}.type: unknown layer type "${L.type}" (use conv2d, maxpool2d, avgpool2d, flatten or dense)`); return; }
    const act = L.activation === undefined ? undefined : ACT[String(L.activation).toLowerCase()];
    if (L.activation !== undefined && !act) errs.push(`${p}.activation: unknown activation "${L.activation}"`);
    if (t === 'conv2d') {
      convs++; if (convs > CNN_LIMITS.maxConv) { errs.push(`${p}: at most ${CNN_LIMITS.maxConv} conv layers`); return; }
      if (cur.length !== 3) { errs.push(`${p}: a conv layer cannot follow flatten/dense`); return; }
      const F = L.filters, K = L.kernel ?? 3, S = L.stride ?? 1, pad = (L.padding ?? 'valid').toLowerCase();
      if (!(Number.isInteger(F) && F! >= 1 && F! <= CNN_LIMITS.maxFilters)) { errs.push(`${p}.filters: 1–8 (got ${F})`); return; }
      if (![3, 5].includes(K)) { errs.push(`${p}.kernel: 3 or 5 (got ${K})`); return; }
      if (![1, 2].includes(S)) { errs.push(`${p}.stride: 1 or 2 (got ${S})`); return; }
      if (!['valid', 'same'].includes(pad)) { errs.push(`${p}.padding: "valid" or "same" (got ${L.padding})`); return; }
      if (act === 'softmax') { errs.push(`${p}.activation: softmax is only allowed on the last dense layer`); return; }
      const op: CnnOp = { kind: 'conv2d', id: `conv${convs}`, name: `Conv ${convs}`, inC: cur[0], filters: F!, k: K, stride: S, padding: pad as Padding, activation: (act ?? 'relu') as ActivationType, W: [], b: [] };
      if (L.weights !== undefined || L.biases !== undefined) {
        if (checkTensor(L.weights, [F!, cur[0], K, K], `${p}.weights`, errs)) op.W = L.weights as number[][][][];
        if (checkTensor(L.biases, [F!], `${p}.biases`, errs)) op.b = L.biases as number[];
      } else missing = true;
      ops.push(op);
    } else if (t === 'maxpool2d' || t === 'avgpool2d') {
      if (cur.length !== 3) { errs.push(`${p}: pooling cannot follow flatten/dense`); return; }
      ops.push({ kind: t, id: `pool${i}`, name: t === 'maxpool2d' ? 'MaxPool' : 'AvgPool', size: 2, stride: 2 });
    } else if (t === 'flatten') {
      if (cur.length !== 3) { errs.push(`${p}: flatten must come after the conv/pool layers, once`); return; }
      ops.push({ kind: 'flatten', id: 'flat', name: 'Flatten' });
    } else {
      denses++; if (denses > CNN_LIMITS.maxDense) { errs.push(`${p}: at most ${CNN_LIMITS.maxDense} dense layers`); return; }
      if (cur.length !== 1) { errs.push(`${p}: add a flatten layer before the first dense layer`); return; }
      if (cur[0] > CNN_LIMITS.maxFlat) errs.push(`${p}: ${cur[0]} inputs — flatten may produce at most 512 values`);
      const U = L.units; if (!(Number.isInteger(U) && U! >= 1 && U! <= CNN_LIMITS.maxUnits)) { errs.push(`${p}.units: 1–16 (got ${U})`); return; }
      const last = i === layers.length - 1;
      if (act === 'softmax' && !last) { errs.push(`${p}.activation: softmax is only allowed on the last dense layer`); return; }
      const op: CnnOp = { kind: 'dense', id: `dense${denses}`, name: nDense > 1 ? `Dense ${denses}` : 'Dense', inputDim: cur[0], outputDim: U!, activation: last ? 'linear' : (act ?? 'relu') as ActivationType, softmax: last, W: [], b: [] };
      if (L.weights !== undefined || L.biases !== undefined) {
        if (checkTensor(L.weights, [U!, cur[0]], `${p}.weights`, errs)) op.W = L.weights as number[][];
        if (checkTensor(L.biases, [U!], `${p}.biases`, errs)) op.b = L.biases as number[];
      } else missing = true;
      ops.push(op);
    }
    const sh = shapes(ops); cur = sh[sh.length - 1];
    if (cur.some(v => !(v >= 1))) { errs.push(`${p}: the feature map shrinks below 1 × 1 here`); cur = [1, 1, 1]; }
  });
  const last = ops[ops.length - 1];
  if (!errs.length) {
    if (last.kind !== 'dense') errs.push('layers: the last layer must be dense (+ softmax), one unit per class');
    else if (last.outputDim < CNN_LIMITS.minClasses) errs.push(`layers[${layers.length - 1}].units: a classifier needs 2–16 classes`);
  }
  if (errs.length) return { hadWeights: false };
  if (!missing) return { ops, hadWeights: true };
  const fresh = cnnInit(ops, seed);
  const filled = ops.map((op, l) => {
    if (op.kind !== 'conv2d' && op.kind !== 'dense') return op;
    const f = fresh[l] as typeof op;
    return { ...op, W: op.W.length ? op.W : f.W, b: op.b.length ? op.b : f.b } as CnnOp;
  });
  return { ops: filled, hadWeights: false };
}

/** Model tab: AI-NV schema 2.0 export or the Simple CNN format. */
export function parseCnnModel(text: string, fileName = 'model'): { model?: ParsedCnn; errors: string[] } {
  if (text.length > CNN_LIMITS.maxBytes) return { errors: ['The file is larger than 1 MB.'] };
  let d: any; try { d = JSON.parse(text.replace(/^﻿/, '')); } catch (e) { return { errors: [`Not valid JSON: ${(e as Error).message}`] }; }
  if (!d || typeof d !== 'object' || Array.isArray(d)) return { errors: ['Expected a JSON object.'] };
  const errs: string[] = [];
  const base = (fileName.replace(/\.[^.]+$/, '') || 'model').slice(0, 40);
  let input: unknown, layers: Layer[] = [];
  if (d.schemaVersion === '2.0') {
    if (d.family !== 'cnn') return { errors: [`family "${d.family}" is not the CNN family.`] };
    const nodes = d.graph?.nodes;
    if (!Array.isArray(nodes) || nodes[0]?.kind !== 'input') return { errors: ['graph.nodes must start with an input node.'] };
    input = nodes[0].outputShape;
    layers = nodes.slice(1).map((n: any, i: number) => {
      const a = n.attrs ?? {};
      return { type: n.kind, filters: a.filters, kernel: a.kernel, stride: a.stride, padding: a.padding, activation: a.softmax ? 'softmax' : a.activation, units: a.units, weights: n.params?.W ? fromTensor(n.params.W) : undefined, biases: n.params?.b ? fromTensor(n.params.b) : undefined, path: `graph.nodes[${i + 1}]` };
    });
  } else if (d.format === 'ai-nv-cnn' || (Array.isArray(d.layers) && (d.input || d.inputShape))) {
    input = d.input ?? d.inputShape;
    if (!Array.isArray(d.layers)) return { errors: ['layers: expected an array'] };
    layers = d.layers.map((L: any, i: number) => ({ ...L, type: L.type ?? L.kind, filters: L.filters ?? L.out_channels, kernel: Array.isArray(L.kernel) ? L.kernel[0] : L.kernel ?? L.kernel_size, units: L.units ?? L.out_features, path: `layers[${i}]` }));
  } else if (Array.isArray(d.layers)) return { errors: ['This looks like an MLP model. Switch the Model menu to MLP to upload it, or add "format": "ai-nv-cnn" and an "input" shape.'] };
  else return { errors: ['Unrecognised model file: expected an AI-NV CNN export (schemaVersion "2.0") or { "format": "ai-nv-cnn", "input": [1, H, W], "layers": [...] }.'] };
  const seed = Number.isInteger(d.seed) && d.seed > 0 ? d.seed : 1;
  const { ops, hadWeights } = buildOps(input, layers, seed, errs);
  const eta = d.learningRate ?? 0.05;
  if (!(typeof eta === 'number' && eta >= 0.001 && eta <= 5)) errs.push('learningRate: must be 0.001–5');
  if (d.lossFunction && d.lossFunction !== 'cce') errs.push('lossFunction: CNN models use "cce" (Softmax + cross-entropy)');
  const K = ops ? (ops[ops.length - 1] as { outputDim: number }).outputDim : 0;
  let classes: string[] | undefined = Array.isArray(d.classes) ? d.classes.map(String) : undefined;
  if (classes && ops && classes.length !== K) { errs.push(`classes: ${classes.length} names for ${K} output units`); classes = undefined; }
  let dataset: ImageDataset | undefined;
  if (ops && d.dataset?.samples) {
    const r = imagesFromJson(d.dataset, 'dataset');
    if (r.errors.length) errs.push(...r.errors.map(e => `dataset: ${e}`));
    else {
      const f = finalize(r.set!, { scale: false, classes: classes ?? (Array.isArray(d.dataset.classes) ? d.dataset.classes.map(String) : undefined), numericLabels: true });
      if (f.errors.length) errs.push(...f.errors.map(e => `dataset: ${e}`)); else dataset = f.dataset;
    }
  }
  if (errs.length || !ops) return { errors: errs.slice(0, 14) };
  return { model: { name: String(d.modelName ?? d.name ?? base).slice(0, 40), ops, classes: classes ?? dataset?.classes, learningRate: eta, seed, hadWeights, dataset }, errors: [] };
}

// ---------------- datasets
export interface RawImages { name: string; images: number[][][]; labels: string[]; skipped: number; notes: string[] }

export function imagesFromJson(d: any, name: string): { set?: RawImages; errors: string[] } {
  const arr = Array.isArray(d) ? d : d?.samples ?? d?.dataset?.samples;
  if (!Array.isArray(arr) || !arr.length) return { errors: ['expected a "samples" array of { image, label }'] };
  const images: number[][][] = [], labels: string[] = [], errs: string[] = [];
  arr.forEach((s: any, i: number) => {
    let img: any = s?.image ?? s?.x;
    img = fromTensor(img);
    if (Array.isArray(img) && Array.isArray(img[0]) && Array.isArray(img[0][0])) { if (img.length !== 1) { errs.push(`samples[${i}]: ${img.length} channels — only grayscale is supported`); return; } img = img[0]; }
    if (!Array.isArray(img) || !Array.isArray(img[0]) || !img.every((r: unknown) => Array.isArray(r) && r.length === img[0].length && (r as unknown[]).every(v => typeof v === 'number' && Number.isFinite(v)))) { errs.push(`samples[${i}].image: expected an H × W array of numbers`); return; }
    const lab = s?.label ?? s?.y;
    if (lab === undefined || lab === null || lab === '') { errs.push(`samples[${i}].label: missing`); return; }
    images.push(img); labels.push(String(lab));
  });
  if (errs.length) return { errors: errs.slice(0, 10) };
  return { set: { name: d?.name ?? name, images, labels, skipped: 0, notes: [] }, errors: [] };
}

const LABEL_NAMES = ['label', 'class', 'target', 'y', 'digit'];
export interface CsvImages { headers: string[]; rows: string[][]; labelCol: number }
export function parseImageCsv(text: string, fileName = ''): { csv?: CsvImages; errors: string[] } {
  if (text.length > CNN_LIMITS.maxBytes) return { errors: ['The file is larger than 1 MB.'] };
  const t = text.replace(/^﻿/, '').trim();
  if (!t) return { errors: ['The file is empty.'] };
  const rows = parseCsv(t, /\.tsv$/i.test(fileName) ? '\t' : detectDelimiter(t.split(/\r?\n/, 1)[0]));
  if (rows.length < 2) return { errors: ['A CSV needs a header row and at least one data row.'] };
  const headers = rows[0].map((h, i) => h.trim() || `column ${i + 1}`);
  const lc = headers.findIndex(h => LABEL_NAMES.includes(h.toLowerCase()));
  return { csv: { headers, rows: rows.slice(1).map(r => headers.map((_, i) => (r[i] ?? '').trim())), labelCol: lc >= 0 ? lc : 0 }, errors: [] };
}
/** Pixel columns → images (row-major). hw: the target size if the count matches, else a square. */
export function imagesFromCsv(c: CsvImages, labelCol: number, name: string, hw?: [number, number]): { set?: RawImages; errors: string[] } {
  const n = c.headers.length - 1;
  let H: number, W: number;
  if (hw && hw[0] * hw[1] === n) [H, W] = hw;
  else { const s = Math.round(Math.sqrt(n)); if (s * s !== n) return { errors: [`${n} pixel columns is not a square image${hw ? ` and not ${hw[0]} × ${hw[1]}` : ''}; expected H × W pixel columns plus one label column`] }; H = W = s; }
  if (H < CNN_LIMITS.minHW || H > CNN_LIMITS.maxHW || W < CNN_LIMITS.minHW || W > CNN_LIMITS.maxHW) return { errors: [`${H} × ${W} images: height and width must be 3–16 (CSV images are not resized; use image files to resize)`] };
  const images: number[][][] = [], labels: string[] = []; let skipped = 0;
  for (const r of c.rows) {
    const lab = r[labelCol]; const px = r.filter((_, i) => i !== labelCol).map(v => v === '' ? NaN : Number(v));
    if (!lab || px.some(v => !Number.isFinite(v))) { skipped++; continue; }
    images.push(Array.from({ length: H }, (_, y) => px.slice(y * W, y * W + W))); labels.push(lab);
  }
  if (!images.length) return { errors: ['No usable rows (every row had a missing label or a non-numeric pixel).'] };
  return { set: { name, images, labels, skipped, notes: skipped ? [`${skipped} row(s) skipped (missing label or non-numeric pixel)`] : [] }, errors: [] };
}

/** Class order: numeric if every label is an integer, else alphabetical (unless given). */
export function classOrder(labels: string[], given?: string[]): string[] {
  if (given) return given;
  const u = Array.from(new Set(labels));
  return u.every(l => /^-?\d+$/.test(l)) ? u.sort((a, b) => +a - +b) : u.sort((a, b) => a.localeCompare(b));
}
export function stratifiedSubset(set: RawImages, n: number, seed = 1): RawImages {
  const by = new Map<string, number[]>();
  set.labels.forEach((l, i) => by.set(l, [...(by.get(l) ?? []), i]));
  let s = seed >>> 0; const rnd = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (const arr of by.values()) for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; }
  const keys = classOrder(Array.from(by.keys())); const pick: number[] = []; let r = 0;
  while (pick.length < n) { let any = false; for (const k of keys) { const a = by.get(k)!; if (a[r] !== undefined && pick.length < n) { pick.push(a[r]); any = true; } } if (!any) break; r++; }
  pick.sort((a, b) => a - b);
  return { ...set, images: pick.map(i => set.images[i]), labels: pick.map(i => set.labels[i]), notes: [...set.notes, `stratified ${pick.length}-image subset of ${set.images.length} (seed ${seed})`], name: `${set.name} (subset ${pick.length}/${set.images.length})` };
}
export interface FinalizeOpts { scale: boolean; classes?: string[]; numericLabels?: boolean }
/** Validate counts, map labels → indices, scale pixels. */
export function finalize(set: RawImages, o: FinalizeOpts): { dataset?: ImageDataset; errors: string[]; max: number } {
  const errs: string[] = [];
  const H = set.images[0].length, W = set.images[0][0].length;
  if (set.images.some(im => im.length !== H || im.some(r => r.length !== W))) errs.push(`every image must be the same size (the first is ${H} × ${W})`);
  if (H < CNN_LIMITS.minHW || H > CNN_LIMITS.maxHW || W < CNN_LIMITS.minHW || W > CNN_LIMITS.maxHW) errs.push(`${H} × ${W} images: height and width must be 3–16`);
  if (set.images.length > CNN_LIMITS.maxSamples) errs.push(`${set.images.length} images: at most ${CNN_LIMITS.maxSamples} (§15.3). You can take a stratified subset.`);
  if (set.images.length < 2) errs.push('at least 2 images are needed');
  const max = Math.max(...set.images.flat(2).map(Math.abs));
  // labels that are class indices into a given class list (schema 2.0 exports store y as an index)
  let classes: string[];
  let idx: number[];
  if (o.numericLabels && o.classes && set.labels.every(l => /^\d+$/.test(l) && +l < o.classes!.length)) { classes = o.classes; idx = set.labels.map(Number); }
  else if (o.numericLabels && !o.classes && set.labels.every(l => /^\d+$/.test(l))) { const K = Math.max(...set.labels.map(Number)) + 1; classes = Array.from({ length: K }, (_, k) => String(k)); idx = set.labels.map(Number); }
  else { classes = classOrder(set.labels, o.classes); const unknown = set.labels.find(l => !classes.includes(l)); if (unknown !== undefined) errs.push(`label "${unknown}" is not one of the classes ${classes.join(', ')}`); idx = set.labels.map(l => classes.indexOf(l)); }
  if (classes.length < CNN_LIMITS.minClasses || classes.length > CNN_LIMITS.maxClasses) errs.push(`${classes.length} classes: a classifier needs 2–16`);
  const div = o.scale && max > 1 ? max : 1;
  if (!o.scale && max > 100) errs.push(`pixel values up to ${max} are outside [−100, 100]: turn on “Scale pixels to [0, 1]”`);
  if (errs.length) return { errors: errs, max };
  const notes = [...set.notes, ...(div !== 1 ? [`pixels divided by ${div} to lie in [0, 1]`] : [])];
  return { dataset: { name: set.name, classes, notes, samples: set.images.map((im, i) => ({ x: [im.map(r => r.map(v => v / div))], y: idx[i] })) }, errors: [], max };
}

// ---------------- image files (pixel math; decoding happens in the browser)
export const labelFromFileName = (f: string) => (f.split(/[\\/]/).pop() ?? f).split(/[_\-\s.]/)[0];
/** RGBA bytes → grayscale [0,1]; transparent pixels read as background 0. */
export function toGray(rgba: ArrayLike<number>, w: number, h: number): number[][] {
  return Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => { const i = (y * w + x) * 4; const a = rgba[i + 3] / 255; return a * (0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255; }));
}
/** Dark ink on a light background → invert, when most border pixels are bright. */
export function shouldInvert(g: number[][]): boolean {
  const h = g.length, w = g[0].length, border: number[] = [];
  for (let x = 0; x < w; x++) border.push(g[0][x], g[h - 1][x]);
  for (let y = 1; y < h - 1; y++) border.push(g[y][0], g[y][w - 1]);
  return border.filter(v => v > 0.5).length > border.length / 2;
}
/** Area-average resize (exact for integer factors, fractional overlap otherwise). */
export function areaResize(g: number[][], H: number, W: number): number[][] {
  const h = g.length, w = g[0].length; if (h === H && w === W) return g.map(r => r.slice());
  const sy = h / H, sx = w / W;
  return Array.from({ length: H }, (_, Y) => Array.from({ length: W }, (_, X) => {
    let s = 0, a = 0;
    for (let y = Math.floor(Y * sy); y < Math.min(h, Math.ceil((Y + 1) * sy)); y++) {
      const oy = Math.min(y + 1, (Y + 1) * sy) - Math.max(y, Y * sy);
      for (let x = Math.floor(X * sx); x < Math.min(w, Math.ceil((X + 1) * sx)); x++) { const ox = Math.min(x + 1, (X + 1) * sx) - Math.max(x, X * sx); s += g[y][x] * oy * ox; a += oy * ox; }
    }
    return a ? s / a : 0;
  }));
}

/** §20.4: Input → Conv(4, 3×3, valid, ReLU) → [MaxPool] → Flatten → Dense(K) + Softmax, seed 1. */
export function starterOps(H: number, W: number, K: number, seed = 1): { ops?: CnnOp[]; errors: string[] } {
  const errs: string[] = [];
  const layers: Layer[] = [{ type: 'conv2d', filters: 4, kernel: 3, stride: 1, padding: 'valid', activation: 'relu', path: 'starter.conv' }];
  if (H - 2 >= 2 && W - 2 >= 2) layers.push({ type: 'maxpool2d', path: 'starter.pool' });
  layers.push({ type: 'flatten', path: 'starter.flatten' }, { type: 'dense', units: K, activation: 'softmax', path: 'starter.dense' });
  const r = buildOps([1, H, W], layers, seed, errs);
  return { ops: r.ops, errors: errs };
}
export const describeOps = (ops: CnnOp[]) => `${ops.map(op => op.kind === 'input' ? `Input ${op.shape.join('×')}` : op.kind === 'conv2d' ? `Conv(${op.filters}, ${op.k}×${op.k}, ${op.padding}${op.stride > 1 ? `, stride ${op.stride}` : ''})` : op.kind === 'flatten' ? 'Flatten' : op.kind === 'dense' ? `Dense(${op.outputDim})${op.softmax ? ' + Softmax' : ''}` : op.kind === 'maxpool2d' ? 'MaxPool 2×2' : 'AvgPool 2×2').join(' → ')} · ${paramCount(ops)} parameters`;
export const inputHW = (ops: CnnOp[]): [number, number] => { const i = ops[0]; return i.kind === 'input' ? [i.shape[1], i.shape[2]] : [0, 0]; };
export const classCount = (ops: CnnOp[]) => { const l = ops[ops.length - 1]; return l.kind === 'dense' ? l.outputDim : 0; };
export type { Map3 };

export const CNN_SNIPPET_TORCH = `import json, torch, torch.nn as nn

def export_cnn(model: nn.Sequential, input_shape=(1, 8, 8), classes=None, path="my_cnn.json", name="my_cnn"):
    acts = {nn.ReLU: "relu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh", nn.Identity: "linear"}
    layers, mods = [], list(model)
    for i, m in enumerate(mods):
        nxt = mods[i + 1] if i + 1 < len(mods) else None
        act = acts.get(type(nxt)) or ("leaky_relu" if isinstance(nxt, nn.LeakyReLU) else None)
        if isinstance(m, nn.Conv2d):
            assert m.kernel_size[0] in (3, 5) and m.groups == 1 and m.dilation == (1, 1) and m.bias is not None
            pad = "same" if m.padding in ("same", (m.kernel_size[0] // 2,) * 2) else "valid"
            layers.append({"type": "conv2d", "filters": m.out_channels, "kernel": m.kernel_size[0], "stride": m.stride[0],
                           "padding": pad, "activation": act or "linear",
                           "weights": m.weight.tolist(), "biases": m.bias.tolist()})
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
            layers.append({"type": "maxpool2d" if isinstance(m, nn.MaxPool2d) else "avgpool2d"})
        elif isinstance(m, nn.Flatten):
            layers.append({"type": "flatten"})
        elif isinstance(m, nn.Linear):
            last = all(isinstance(x, (nn.Softmax, nn.Identity)) for x in mods[i + 1:])
            layers.append({"type": "dense", "units": m.out_features, "activation": "softmax" if last else (act or "linear"),
                           "weights": m.weight.tolist(), "biases": m.bias.tolist()})
        elif not isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh, nn.Identity, nn.Softmax)):
            raise ValueError(f"{type(m).__name__} is not supported in the CNN family")
    out = {"format": "ai-nv-cnn", "name": name, "input": list(input_shape), "layers": layers, "learningRate": 0.05}
    if classes: out["classes"] = list(map(str, classes))
    json.dump(out, open(path, "w"))

# export_cnn(nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 10)), (1, 8, 8))`;

export const CNN_SNIPPET_KERAS = `import json, numpy as np

def export_cnn(model, classes=None, path="my_cnn.json", name="my_cnn"):
    _, H, W, C = model.input_shape          # Keras is channels-last
    layers, shape = [], (H, W, C)
    for l in model.layers:
        t = type(l).__name__; cfg = l.get_config()
        if t == "Conv2D":
            k, b = l.get_weights()           # k: (K, K, C, F)
            if cfg["padding"] == "same" and cfg["strides"][0] > 1:
                raise ValueError("Keras pads 'same' unevenly when stride > 1; use stride 1 or padding='valid'")
            layers.append({"type": "conv2d", "filters": cfg["filters"], "kernel": cfg["kernel_size"][0], "stride": cfg["strides"][0],
                           "padding": cfg["padding"], "activation": cfg["activation"],
                           "weights": np.transpose(k, (3, 2, 0, 1)).tolist(), "biases": b.tolist()})
        elif t in ("MaxPooling2D", "AveragePooling2D"):
            layers.append({"type": t})
        elif t == "Flatten":
            shape = l.input.shape[1:]       # (h, w, c) just before flattening
            layers.append({"type": "flatten"})
        elif t == "Dense":
            k, b = l.get_weights()           # k: (inputs, units)
            if shape is not None and len(shape) == 3:   # Keras flattens (h, w, c); this tool flattens (c, h, w)
                h, w, c = shape
                k = k.reshape(h, w, c, -1).transpose(2, 0, 1, 3).reshape(h * w * c, -1)
                shape = None
            layers.append({"type": "dense", "units": cfg["units"], "activation": cfg["activation"],
                           "weights": k.T.tolist(), "biases": b.tolist()})
        elif t not in ("InputLayer", "Activation"):
            raise ValueError(f"{t} is not supported in the CNN family")
    out = {"format": "ai-nv-cnn", "name": name, "input": [C, H, W], "layers": layers, "learningRate": 0.05}
    if classes: out["classes"] = list(map(str, classes))
    json.dump(out, open(path, "w"))`;
