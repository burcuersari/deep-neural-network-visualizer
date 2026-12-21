// CNN debugger (§4 state machine, §12, §15.3). Framework-free; mirrors the MLP Sim's public surface.
import { cnnForward, cnnBackward, cnnApplyUpdate, cnnEvaluate, cnnInit, cceFromLogits, shapes, paramCount, is3 } from './engine.ts';
import type { CnnOp, CnnCache, CnnGrads, CnnSample, Map3, Val } from './engine.ts';
import { CNN_PRESETS, benchmarkPreset } from './presets.ts';
import type { CnnPreset, CnnPresetId } from './presets.ts';
import { parseCnnModel, classCount } from './upload.ts';
import type { ParsedCnn, ImageDataset } from './upload.ts';
import type { DebuggerState, PlaySpeed, LossPoint, ChartEvent } from '../sim.ts';
import { isFiniteDeep } from '../engine.ts';

const RING = 100_000;
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
export interface CnnLastUpdate { stepCount: number; epoch: number; sampleIndex: number; learningRate: number; prevW: unknown; prevB: number[]; dW: unknown; db: number[] }

export const LIMITS = { maxInput: 16, maxConv: 3, maxFilters: 8, maxDense: 2, maxDenseOut: 16, maxFlat: 512, maxSamples: 64 };

export class CnnSim {
  readonly family = 'cnn' as const;
  presetId: CnnPresetId | 'cnn_benchmark' | 'custom' = 'stripes_cnn';
  customPreset: (CnnPreset & { hadWeights: boolean; modelName: string }) | null = null;
  classNames: string[] = [];
  presetObj: CnnPreset = CNN_PRESETS.stripes_cnn;
  ops: CnnOp[] = [];
  samples: CnnSample[] = [];
  datasetName = '';
  customData = false;
  drawn: Map3 | null = null; // digits_cnn: the learner's own drawing (inference only)
  learningRate = 0.05;
  seed = 1;
  state: DebuggerState = 'IDLE';
  playSpeed: PlaySpeed = '10x';
  pauseOnFirstDeadNeuron = false;
  backwardOverlayEnabled = true;
  lastEventNote: string | null = null;
  activeSampleIndex = 0;
  samplesUpdatedInEpoch: number[] = [];
  stepCount = 0;
  epoch = 0;
  sampleLoss: number | null = null;
  datasetLoss = 0;
  datasetCorrect = 0;
  datasetDead: boolean[][] = [];
  datasetGradRms: number[] = [];
  datasetLossHistory: LossPoint[] = [];
  sampleLossHistory: LossPoint[] = [];
  sampleEma: number | null = null;
  events: ChartEvent[] = [];
  cache: CnnCache | null = null;
  cacheStale = false;
  grads: CnnGrads | null = null;
  lastUpdate: (CnnLastUpdate | undefined)[] = [];
  deadEvent: { op: number; filter: number } | null = null;
  toast: string | null = null;
  pristine = true;
  matchesPreset = true;
  readonly lossFunction = 'cce' as const;
  version = 0;
  private subs = new Set<() => void>();

  constructor(id: CnnPresetId = 'stripes_cnn') { this.loadPreset(id); }
  subscribe = (f: () => void) => { this.subs.add(f); return () => { this.subs.delete(f); }; };
  emit() { this.version++; this.subs.forEach(f => f()); }

  get preset() { return this.presetObj; }
  get trainable() { return this.presetObj.trainable; }
  get N() { return this.samples.length; }
  get sample(): CnnSample { return this.drawn ? { x: this.drawn, y: -1 } : this.samples[this.activeSampleIndex]; }
  get convergenceLoss() { return this.presetObj.convergenceLoss; }
  get paramCount() { return paramCount(this.ops); }
  get playing() { return this.state === 'PLAYING'; }
  get shapes() { return shapes(this.ops); }
  get classes() { return this.classNames; }
  /** evalSet (§15.3): the full dataset when N ≤ 16, otherwise a deterministic stratified 16-sample probe. */
  get evalSet(): CnnSample[] {
    if (this.N <= 16) return this.samples;
    const byClass = new Map<number, CnnSample[]>();
    this.samples.forEach(s => byClass.set(s.y, [...(byClass.get(s.y) ?? []), s]));
    const out: CnnSample[] = []; let i = 0;
    while (out.length < 16) { for (const arr of byClass.values()) if (arr[i] && out.length < 16) out.push(arr[i]); i++; }
    return out;
  }

  private clearTransient() {
    this.cache = null; this.grads = null; this.cacheStale = false; this.lastUpdate = this.ops.map(() => undefined);
    this.lastEventNote = null; this.deadEvent = null; this.epoch = 0; this.stepCount = 0; this.samplesUpdatedInEpoch = [];
    this.datasetLossHistory = []; this.sampleLossHistory = []; this.sampleEma = null; this.events = []; this.sampleLoss = null;
  }
  private baseline() {
    this.refreshMetrics();
    this.datasetLossHistory = this.trainable && Number.isFinite(this.datasetLoss) ? [{ epoch: 0, loss: this.datasetLoss }] : [];
    this.sampleLossHistory = [];
  }
  loadPreset(id: CnnPresetId | 'cnn_benchmark' | 'custom') {
    if (id === 'custom' && !this.customPreset) id = 'stripes_cnn';
    const p = id === 'cnn_benchmark' ? benchmarkPreset() : id === 'custom' ? this.customPreset! : CNN_PRESETS[id];
    this.classNames = [...p.classes];
    this.presetId = id; this.presetObj = p;
    this.ops = id === 'cnn_benchmark' ? cnnInit(p.ops, p.seed) : clone(p.ops);
    this.samples = clone(p.samples); this.datasetName = p.datasetName; this.customData = false; this.drawn = null;
    this.learningRate = p.learningRate; this.seed = p.seed; this.pauseOnFirstDeadNeuron = p.pauseOnFirstDead;
    this.activeSampleIndex = 0; this.clearTransient(); this.baseline();
    this.state = 'IDLE'; this.pristine = true; this.matchesPreset = true; this.toast = null;
    if (!p.trainable) { this.doForward(false); } // inference-only presets show their prediction immediately
    this.emit();
  }
  switchPreset(id: CnnPresetId | 'custom') { if (!this.playing) this.loadPreset(id); }
  restorePreset() { if (!this.playing) this.loadPreset(this.presetId); }
  resetWeights() {
    if (!this.trainable || this.playing) return;
    this.ops = this.presetId === 'cnn_benchmark' || (this.presetId === 'custom' && !this.customPreset?.hadWeights && !this.matchesPreset) ? cnnInit(this.ops, this.seed) : this.matchesPreset ? clone(this.presetObj.ops) : cnnInit(this.ops, this.seed);
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }
  private markDirty() {
    const p = this.presetObj;
    this.pristine = this.state === 'IDLE' && this.stepCount === 0 && !this.customData && !this.drawn && JSON.stringify(this.ops) === JSON.stringify(p.ops) && this.learningRate === p.learningRate && this.pauseOnFirstDeadNeuron === p.pauseOnFirstDead;
  }
  refreshMetrics() {
    const e = cnnEvaluate(this.ops, this.evalSet);
    this.datasetLoss = e.loss; this.datasetDead = e.dead; this.datasetGradRms = e.gradRms; this.datasetCorrect = e.correct;
    return e;
  }
  private diverge() {
    this.state = 'DIVERGED';
    const last = this.datasetLossHistory[this.datasetLossHistory.length - 1];
    if (last) this.events.push({ epoch: last.epoch, kind: 'diverged', note: 'Training diverged (NaN / Infinity detected)', loss: last.loss });
    return false;
  }
  private nextSample() {
    for (let k = 1; k <= this.N; k++) { const i = (this.activeSampleIndex + k) % this.N; if (!this.samplesUpdatedInEpoch.includes(i)) return i; }
    return (this.activeSampleIndex + 1) % this.N;
  }

  // ---------- debugger actions
  doForward(advance = true): boolean {
    if (advance && this.cacheStale && !this.drawn) this.activeSampleIndex = this.nextSample();
    this.cache = cnnForward(this.ops, this.sample.x); this.cacheStale = false; this.grads = null; this.sampleLoss = null;
    if (!isFiniteDeep(this.cache.a) || !isFiniteDeep(this.cache.p)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'FORWARDED';
    return true;
  }
  /** logits z(L) of the last forward pass */
  get logits(): number[] | null { return this.cache ? this.cache.a[this.cache.a.length - 1] as number[] : null; }
  doLoss(): boolean {
    if (!this.cache || this.sample.y < 0) return false;
    this.sampleLoss = cceFromLogits(this.logits!, this.sample.y);
    if (!Number.isFinite(this.sampleLoss)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'LOSS_COMPUTED';
    return true;
  }
  doBackward(): boolean {
    if (!this.cache) return false;
    this.grads = cnnBackward(this.ops, this.cache, this.sample.y);
    if (!isFiniteDeep(this.grads.dW) || !isFiniteDeep(this.grads.da)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'BACKWARDED';
    return true;
  }
  doUpdate(): boolean {
    if (!this.grads) return false;
    const eta = this.learningRate, prev = this.ops, g = this.grads;
    const next = cnnApplyUpdate(prev, g, eta);
    if (!isFiniteDeep(next.map(op => 'W' in op ? [op.W, op.b] : 0))) return this.diverge();
    this.lastUpdate = prev.map((op, l) => (op.kind === 'conv2d' || op.kind === 'dense') ? { stepCount: this.stepCount + 1, epoch: this.epoch, sampleIndex: this.activeSampleIndex, learningRate: eta, prevW: op.W, prevB: op.b, dW: g.dW[l], db: g.db[l]! } : undefined);
    const wasDead = this.datasetDead;
    this.ops = next; this.grads = null; this.cacheStale = true; this.stepCount++;
    if (!this.samplesUpdatedInEpoch.includes(this.activeSampleIndex)) this.samplesUpdatedInEpoch.push(this.activeSampleIndex);
    if (this.sampleLoss !== null && Number.isFinite(this.sampleLoss)) {
      this.sampleEma = this.sampleEma === null ? this.sampleLoss : 0.9 * this.sampleEma + 0.1 * this.sampleLoss;
      this.pushRing(this.sampleLossHistory, { epoch: this.stepCount / this.N, loss: this.sampleEma });
    }
    const epochEnd = this.samplesUpdatedInEpoch.length >= this.N;
    let died: { l: number; f: number } | null = null;
    if (!this.playing || epochEnd || this.pauseOnFirstDeadNeuron) {
      const ev = this.refreshMetrics();
      if (!Number.isFinite(ev.loss)) return this.diverge();
      if (this.playing && this.pauseOnFirstDeadNeuron) {
        outer: for (let l = 0; l < this.ops.length; l++) for (let f = 0; f < (this.datasetDead[l]?.length ?? 0); f++)
          if (this.datasetDead[l][f] && !(wasDead[l] && wasDead[l][f])) { died = { l, f }; break outer; }
      }
    }
    if (epochEnd) { this.epoch++; this.samplesUpdatedInEpoch = []; this.pushRing(this.datasetLossHistory, { epoch: this.epoch, loss: this.datasetLoss }); }
    if (died) {
      const op = this.ops[died.l];
      this.deadEvent = { op: died.l, filter: died.f };
      this.lastEventNote = `${op.name}, ${op.kind === 'conv2d' ? 'filter' : 'neuron'} ${died.f + 1} died at update #${this.stepCount}`;
      this.events.push({ epoch: this.stepCount / this.N, kind: 'dead', note: this.lastEventNote, loss: this.datasetLoss });
      this.state = 'UPDATED'; this.markDirty(); return false;
    }
    if (!this.playing) this.state = 'UPDATED';
    this.markDirty();
    return true;
  }
  private pushRing(arr: LossPoint[], p: LossPoint) { arr.push(p); if (arr.length > RING) arr.splice(0, arr.length - RING); }

  playStep(): boolean { return this.doForward(true) && this.doLoss() && this.doBackward() && this.doUpdate(); }
  play() {
    if (this.state === 'DIVERGED' || !this.trainable) return;
    if (this.drawn) this.drawn = null;
    this.toast = null; this.state = 'PLAYING'; this.lastEventNote = null; this.deadEvent = null; this.emit();
  }
  tick(budgetMs: number, maxSteps: number) {
    if (!this.playing) return;
    const t0 = performance.now(); let n = 0;
    while (n < maxSteps && this.playing) { const ok = this.playStep(); n++; if (!ok) break; if (performance.now() - t0 > budgetMs) break; }
    this.markDirty(); this.emit();
  }
  pause() {
    if (!this.playing) return;
    this.state = 'UPDATED'; this.doForward(true); this.refreshMetrics(); this.markDirty(); this.emit();
  }
  forwardBtn() { if (['IDLE', 'UPDATED', 'FORWARDED'].includes(this.state)) { this.doForward(); this.emit(); } }
  lossBtn() { if (this.state === 'FORWARDED' && this.trainable) { this.doLoss(); this.emit(); } }
  backwardBtn() { if (this.state === 'LOSS_COMPUTED') { this.doBackward(); this.emit(); } }
  updateBtn() { if (this.state === 'BACKWARDED') { this.doUpdate(); this.emit(); } }

  // ---------- inputs
  switchSample(i: number) {
    if (this.playing || this.state === 'DIVERGED') return;
    this.drawn = null;
    this.activeSampleIndex = ((i % this.N) + this.N) % this.N;
    if (this.state === 'IDLE' && this.trainable) { this.cache = null; this.grads = null; this.sampleLoss = null; this.emit(); return; }
    this.state = 'FORWARDED'; this.doForward(false); this.markDirty(); this.emit();
  }
  /** Edit one pixel of the active training image → custom dataset (§4 edit rule). */
  editPixel(r: number, c: number, v: number) {
    if (this.playing || this.state === 'DIVERGED' || !Number.isFinite(v) || v < -100 || v > 100) return;
    if (this.drawn) { this.drawn = clone(this.drawn); this.drawn[0][r][c] = v; this.state = 'FORWARDED'; this.doForward(false); this.markDirty(); this.emit(); return; }
    this.samples = clone(this.samples); this.samples[this.activeSampleIndex].x[0][r][c] = v;
    this.toCustom('a⁽⁰⁾ edited');
  }
  setLabel(y: number) {
    if (this.playing || this.drawn || this.state === 'DIVERGED') return;
    this.samples = clone(this.samples); this.samples[this.activeSampleIndex].y = y; this.toCustom('label edited');
  }
  private toCustom(what: string) {
    this.customData = true; this.datasetName = 'Custom (edited)';
    this.toast = `Switched to a custom dataset (${what}) — click Restore Preset to revert`;
    this.clearTransient(); this.baseline(); this.doForward(false); this.state = 'FORWARDED'; this.markDirty(); this.emit();
  }
  /** digits_cnn: run the network on the learner's drawing (already preprocessed to 1×H×W in [0,1]). */
  setDrawing(img: Map3 | null) {
    if (this.playing) return;
    this.drawn = img; this.grads = null; this.sampleLoss = null;
    this.state = 'FORWARDED'; this.doForward(false); this.markDirty(); this.emit();
  }
  setLearningRate(v: number) { if (!Number.isFinite(v) || v <= 0) return; this.learningRate = v; this.markDirty(); this.emit(); }
  setSpeed(s: PlaySpeed) { this.playSpeed = s; this.emit(); }
  togglePauseDead() { this.pauseOnFirstDeadNeuron = !this.pauseOnFirstDeadNeuron; this.markDirty(); this.emit(); }
  toggleOverlay() { this.backwardOverlayEnabled = !this.backwardOverlayEnabled; this.emit(); }
  dismissToast() { this.toast = null; this.emit(); }
  setLoss() { /* cce only for CNN */ }

  // ---------- Export / Import v2 (§15.1, §15.6)
  exportJSON() {
    const sh = this.shapes;
    const tensor = (v: Val | number[][][][] | number[][]) => { const shape: number[] = []; let t: unknown = v; while (Array.isArray(t)) { shape.push(t.length); t = t[0]; } return { shape, data: (v as unknown[]).flat(4) as number[] }; };
    const nodes = this.ops.map((op, l) => {
      const base = { id: op.id, name: op.name, kind: op.kind, inputs: l ? [this.ops[l - 1].id] : [], outputShape: sh[l] };
      if (op.kind === 'conv2d') return { ...base, attrs: { filters: op.filters, kernel: op.k, stride: op.stride, padding: op.padding, activation: op.activation }, params: { W: tensor(op.W), b: tensor(op.b) } };
      if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') return { ...base, attrs: { size: op.size, stride: op.stride } };
      if (op.kind === 'dense') return { ...base, attrs: { units: op.outputDim, activation: op.activation, softmax: op.softmax }, params: { W: tensor(op.W), b: tensor(op.b) } };
      return { ...base, attrs: {} };
    });
    return JSON.stringify({
      schemaVersion: '2.0', family: 'cnn', activePresetId: this.presetId, ...(this.presetId === 'custom' ? { modelName: this.customPreset?.modelName } : {}), classes: this.classNames,
      graph: { family: 'cnn', nodes, outputNodeId: this.ops[this.ops.length - 1].id },
      ...(this.trainable ? { dataset: { name: this.datasetName, samples: this.samples.map(s => ({ x: tensor(s.x), y: s.y })) } } : {}),
      lossFunction: 'cce', learningRate: this.learningRate, seed: this.seed,
    }, null, 1);
  }
  importJSON(text: string): string | null {
    if (this.playing) return 'Pause first.';
    let d: any; try { d = JSON.parse(text); } catch { return 'Not valid JSON.'; }
    if (d.schemaVersion !== '2.0') return 'CNN files use schemaVersion "2.0".';
    if (d.family !== 'cnn') return `family "${d.family}" is not the CNN family.`;
    if (d.activePresetId === 'custom' || !(d.activePresetId in CNN_PRESETS)) {
      const r = parseCnnModel(text, d.modelName ?? 'imported');
      if (!r.model) return r.errors.join(' ');
      if (!r.model.dataset) return 'A custom CNN export must include its dataset.';
      this.loadCustom(r.model, r.model.dataset); return null;
    }
    const nodes = d.graph?.nodes;
    if (!Array.isArray(nodes) || !nodes.length || nodes[0].kind !== 'input') return 'graph.nodes must start with an input node.';
    const unflat = (t: any, shape: number[]): any => {
      if (!t || !Array.isArray(t.shape) || !Array.isArray(t.data) || JSON.stringify(t.shape) !== JSON.stringify(shape) || t.data.length !== shape.reduce((a, b) => a * b, 1) || !t.data.every(Number.isFinite)) throw new Error(`tensor shape must be [${shape}]`);
      const build = (off: number, dims: number[]): any => dims.length === 1 ? t.data.slice(off, off + dims[0]) : Array.from({ length: dims[0] }, (_, i) => build(off + i * dims.slice(1).reduce((a, b) => a * b, 1), dims.slice(1)));
      return build(0, shape);
    };
    const ops: CnnOp[] = [];
    let cur: number[] = nodes[0].outputShape;
    try {
      if (!Array.isArray(cur) || cur.length !== 3 || cur[0] !== 1 || !(cur[1] >= 3 && cur[1] <= LIMITS.maxInput && cur[2] >= 3 && cur[2] <= LIMITS.maxInput)) throw new Error('input must be 1×H×W with H, W ≤ 16 (one channel; RGB is deferred)');
      ops.push({ kind: 'input', id: nodes[0].id ?? 'in', name: nodes[0].name ?? 'Input', shape: [1, cur[1], cur[2]] });
      let convs = 0, denses = 0;
      for (const [i, n] of nodes.slice(1).entries()) {
        const where = `node ${i + 1} (${n.kind})`; const a = n.attrs ?? {};
        if (n.kind === 'conv2d') {
          if (++convs > LIMITS.maxConv) throw new Error('at most 3 conv layers');
          const F = a.filters, K = a.kernel, S = a.stride ?? 1, pad = a.padding ?? 'valid';
          if (!(F >= 1 && F <= LIMITS.maxFilters) || ![3, 5].includes(K) || ![1, 2].includes(S) || !['valid', 'same'].includes(pad)) throw new Error(`${where}: filters 1–8, kernel 3 or 5, stride 1 or 2, padding valid|same`);
          if (!['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear'].includes(a.activation)) throw new Error(`${where}: unknown activation`);
          ops.push({ kind: 'conv2d', id: n.id, name: n.name ?? `Conv ${convs}`, inC: cur[0], filters: F, k: K, stride: S, padding: pad, activation: a.activation, W: unflat(n.params?.W, [F, cur[0], K, K]), b: unflat(n.params?.b, [F]) });
        } else if (n.kind === 'maxpool2d' || n.kind === 'avgpool2d') ops.push({ kind: n.kind, id: n.id, name: n.name ?? (n.kind === 'maxpool2d' ? 'MaxPool' : 'AvgPool'), size: 2, stride: 2 });
        else if (n.kind === 'flatten') ops.push({ kind: 'flatten', id: n.id, name: n.name ?? 'Flatten' });
        else if (n.kind === 'dense') {
          if (++denses > LIMITS.maxDense) throw new Error('at most 2 dense layers in the head');
          const units = a.units; if (!(units >= 1 && units <= LIMITS.maxDenseOut)) throw new Error(`${where}: units 1–16`);
          if (cur.length !== 1 || cur[0] > LIMITS.maxFlat) throw new Error(`${where}: needs a Flatten before it, with ≤ 512 inputs`);
          ops.push({ kind: 'dense', id: n.id, name: n.name ?? `Dense ${denses}`, inputDim: cur[0], outputDim: units, activation: a.softmax ? 'linear' : a.activation, softmax: !!a.softmax, W: unflat(n.params?.W, [units, cur[0]]), b: unflat(n.params?.b, [units]) });
        } else throw new Error(`${where}: unsupported op for the CNN family`);
        cur = shapes(ops)[ops.length - 1];
        if (cur.some(v => !(v >= 1))) throw new Error(`${where}: the feature map shrinks below 1×1`);
      }
      const last = ops[ops.length - 1];
      if (last.kind !== 'dense' || !last.softmax) throw new Error('the output must be Dense + Softmax');
      if (ops.some((op, l) => op.kind === 'dense' && op.softmax && l !== ops.length - 1)) throw new Error('only the last Dense layer may use Softmax');
    } catch (e) { return (e as Error).message; }
    const K = (ops[ops.length - 1] as { outputDim: number }).outputDim;
    let samples: CnnSample[] = [];
    if (d.dataset?.samples) {
      try {
        if (d.dataset.samples.length > LIMITS.maxSamples) throw new Error('at most 64 samples');
        samples = d.dataset.samples.map((s: any) => ({ x: unflat(s.x, ops[0].kind === 'input' ? [...ops[0].shape] : []), y: s.y }));
        if (samples.some(s => !Number.isInteger(s.y) || s.y < 0 || s.y >= K)) throw new Error(`labels must be class indices 0–${K - 1}`);
      } catch (e) { return `dataset: ${(e as Error).message}`; }
    }
    const known = d.activePresetId in CNN_PRESETS ? CNN_PRESETS[d.activePresetId as CnnPresetId] : null;
    if (!samples.length && !known) return 'A CNN export needs its dataset.';
    const eta = d.learningRate ?? 0.05; if (!(eta >= 0.001 && eta <= 5)) return 'learningRate must be 0.001–5.';
    const base = known ?? CNN_PRESETS.stripes_cnn;
    this.presetObj = { ...base, id: known ? base.id : 'stripes_cnn', name: known ? base.name : 'Imported CNN', ops: clone(ops), samples: samples.length ? samples : base.samples, classes: known && known.classes.length === K ? known.classes : Array.from({ length: K }, (_, k) => `class ${k}`), trainable: known ? base.trainable : true, learningRate: eta, datasetName: d.dataset?.name ?? base.datasetName };
    this.presetId = this.presetObj.id as CnnPresetId;
    this.ops = clone(ops); this.samples = clone(this.presetObj.samples); this.datasetName = this.presetObj.datasetName; this.customData = false; this.drawn = null;
    this.learningRate = eta; this.seed = (d.seed >>> 0) || 1; this.activeSampleIndex = 0;
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty();
    if (!this.trainable) this.doForward(false);
    this.emit();
    return null;
  }

  // ---------- v3.6 §20: uploads
  loadCustom(m: ParsedCnn, ds: ImageDataset) {
    if (this.playing) return;
    const classes = ds.classes.length === classCount(m.ops) ? ds.classes : m.classes ?? ds.classes;
    this.customPreset = {
      id: 'stripes_cnn', name: `Custom: ${m.name}`, modelName: m.name, hadWeights: m.hadWeights, trainable: true,
      whatToTry: 'Your uploaded CNN. Press Forward, or Play to train it, then click a layer to inspect it.',
      learningRate: m.learningRate, seed: m.seed, convergenceLoss: 0.05, pauseOnFirstDead: false,
      classes, ops: clone(m.ops), samples: clone(ds.samples), datasetName: ds.name,
      scale: { weight: 2, activation: 3, logit: 5, gradient: 0.5 },
      note: ds.notes.length ? ds.notes.join('; ') : undefined,
    };
    this.loadPreset('custom');
    if (ds.notes.length) { this.toast = `Loaded "${m.name}" with ${ds.samples.length} images: ${ds.notes.join('; ')}`; this.emit(); }
  }
  /** v3.6 §20.8: the CNN Architecture editor. New layers, fresh weights from the seed, same dataset and classes. */
  applyArchitecture(ops: CnnOp[], seed: number) {
    if (this.playing) return;
    const base = this.presetId === 'custom' && this.customPreset ? this.customPreset : { ...this.presetObj, hadWeights: true, modelName: this.presetObj.name.replace(/ \(pretrained\)$/, '') };
    const modelName = `${base.modelName.replace(/ \(edited\)$/, '')} (edited)`;
    this.customPreset = { ...base, id: 'stripes_cnn', name: `Custom: ${modelName}`, modelName, hadWeights: false, trainable: true, seed,
      ops: clone(ops), samples: clone(this.samples), classes: [...this.classNames], datasetName: this.datasetName,
      whatToTry: 'Your edited architecture, with fresh weights from the seed. Press Play to train it, then open a layer to see what it learned.' };
    this.loadPreset('custom');
    this.toast = `New architecture applied: ${paramCount(ops)} parameters, weights drawn from seed ${seed}, Epoch 0. Restore Preset keeps this architecture.`;
    this.emit();
  }
  /** fits = same image size and class count as the current network */
  datasetFits(ds: ImageDataset) {
    const inp = this.ops[0]; const x = ds.samples[0].x;
    return inp.kind === 'input' && x[0].length === inp.shape[1] && x[0][0].length === inp.shape[2] && ds.classes.length === classCount(this.ops);
  }
  sizeFits(ds: ImageDataset) { const inp = this.ops[0]; const x = ds.samples[0].x; return inp.kind === 'input' && x[0].length === inp.shape[1] && x[0][0].length === inp.shape[2]; }
  /** Train the current network on an uploaded dataset; when only the class count differs, re-initialise the last Dense layer (§20.4). */
  applyDataset(ds: ImageDataset) {
    if (this.playing || !this.sizeFits(ds)) return;
    const K = ds.classes.length, n = this.ops.length, last = this.ops[n - 1];
    let ops = clone(this.ops);
    if (last.kind === 'dense' && last.outputDim !== K) {
      const fresh = cnnInit([...ops.slice(0, n - 1), { ...last, outputDim: K, W: [], b: [] }], this.seed);
      ops = [...ops.slice(0, n - 1), fresh[n - 1]];
    }
    const base = this.presetId === 'custom' && this.customPreset ? this.customPreset : { ...this.presetObj, hadWeights: true, modelName: this.presetObj.name };
    this.customPreset = { ...base, name: `Custom: ${base.modelName}`, id: 'stripes_cnn', trainable: true, ops, samples: clone(ds.samples), classes: ds.classes, datasetName: ds.name,
      hadWeights: base.hadWeights && last.kind === 'dense' && last.outputDim === K, whatToTry: 'Your uploaded dataset. Press Play to train, then open Conv 1 to see what the filters learned.' };
    this.loadPreset('custom');
    this.toast = `Switched to the uploaded dataset "${ds.name}" (${ds.samples.length} images, ${K} classes)${last.kind === 'dense' && last.outputDim !== K ? `; the last Dense layer was re-initialised for ${K} classes` : ''}${ds.notes.length ? `; ${ds.notes.join('; ')}` : ''} — Restore Preset keeps this upload`;
    this.emit();
  }
}
export { is3 };
