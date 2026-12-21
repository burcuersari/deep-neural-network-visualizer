// Debugger state machine (§4) — framework-free so it can be tested in Node.
import { forward, backward, applyUpdate, evaluate, initLayers, isFiniteDeep, loss as lossOf } from './engine.ts';
import type { Cache, DenseLayer, Grads, LossType, ActivationType, InitType, BiasInitType, DataSample } from './engine.ts';
import { PRESETS } from './presets.ts';
import type { PresetId, DatasetConfig, PresetDefinition } from './presets.ts';
import { parseModel } from './upload.ts';
import type { ParsedModel } from './upload.ts';

export type DebuggerState = 'IDLE' | 'FORWARDED' | 'LOSS_COMPUTED' | 'BACKWARDED' | 'UPDATED' | 'PLAYING' | 'DIVERGED';
export type PlaySpeed = '1x' | '10x' | 'fast' | 'layer';
export interface LossPoint { epoch: number; loss: number }
export interface LastUpdateRecord { stepCount: number; epoch: number; sampleIndex: number; learningRate: number; prevW: number[][]; prevB: number[]; deltaW: number[][]; deltaB: number[] }
export interface ChartEvent { epoch: number; kind: 'dead' | 'diverged'; note: string; loss: number }
export interface Warning { layer: number; kind: 'vanishing' | 'exploding'; text: string }

const RING = 100_000;
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));

export class Sim {
  presetId: PresetId = 'xor_convergence';
  layers: DenseLayer[] = [];
  inputDim = 2;
  dataset!: DatasetConfig;
  lossFunction: LossType = 'mse';
  learningRate = 0.5;
  seed = 1;
  state: DebuggerState = 'IDLE';
  prePlayState: DebuggerState = 'IDLE';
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
  datasetDead: boolean[][] = [];
  datasetSaturated: boolean[][] = [];
  datasetGradRms: number[] = [];
  datasetLossHistory: LossPoint[] = [];
  sampleLossHistory: LossPoint[] = [];
  sampleEma: number | null = null;
  events: ChartEvent[] = [];
  cache: Cache | null = null;
  cacheStale = false;
  grads: Grads | null = null;
  lastUpdate: (LastUpdateRecord | undefined)[] = [];
  deadEvent: { layer: number; neuron: number; zBefore: number[]; zAfter: number[] } | null = null;
  warnings: Warning[] = [];
  toast: string | null = null;
  pristine = true;
  matchesPreset = true;
  version = 0;
  private subs = new Set<() => void>();

  constructor(id: PresetId = 'xor_convergence') { this.loadPreset(id); }

  subscribe = (f: () => void) => { this.subs.add(f); return () => { this.subs.delete(f); }; };
  emit() { this.version++; this.subs.forEach(f => f()); }
  customPreset: PresetDefinition | null = null;
  presetDef(id: PresetId): PresetDefinition { return id === 'custom' ? this.customPreset! : PRESETS[id]; }
  get preset() { return this.presetDef(this.presetId); }
  get N() { return this.dataset.samples.length; }
  get sample(): DataSample { return this.dataset.samples[this.activeSampleIndex]; }
  get convergenceLoss() { return this.preset.convergenceLoss; }
  get paramCount() { return this.layers.reduce((s, L) => s + L.inputDim * L.outputDim + L.outputDim, 0); }
  get playing() { return this.state === 'PLAYING'; }

  // ---------- baseline / reset rules (§4)
  private clearTransient() {
    this.cache = null; this.grads = null; this.cacheStale = false; this.lastUpdate = this.layers.map(() => undefined);
    this.lastEventNote = null; this.deadEvent = null; this.epoch = 0; this.stepCount = 0; this.samplesUpdatedInEpoch = [];
    this.datasetLossHistory = []; this.sampleLossHistory = []; this.sampleEma = null; this.events = []; this.sampleLoss = null; this.warnings = [];
  }
  private baseline() {
    this.refreshMetrics();
    this.datasetLossHistory = Number.isFinite(this.datasetLoss) ? [{ epoch: 0, loss: this.datasetLoss }] : [];
    this.sampleLossHistory = [];
  }
  loadPreset(id: PresetId) {
    const p = this.presetDef(id);
    this.presetId = id; this.inputDim = p.inputDim;
    this.layers = clone(p.initialLayers); this.dataset = clone(p.dataset);
    this.learningRate = p.defaultLearningRate; this.lossFunction = p.defaultLossFunction;
    this.pauseOnFirstDeadNeuron = p.defaultPauseOnFirstDead; this.seed = p.defaultSeed;
    this.activeSampleIndex = 0; this.clearTransient(); this.baseline();
    this.state = 'IDLE'; this.pristine = true; this.matchesPreset = true; this.emit();
  }
  restorePreset() { if (!this.playing) this.loadPreset(this.presetId); }
  switchPreset(id: PresetId) { if (!this.playing) this.loadPreset(id); }
  resetWeights() {
    if (this.matchesPreset) {
      const lit = this.presetDef(this.presetId).initialLayers;
      this.layers = this.layers.map((L, l) => ({ ...L, weights: clone(lit[l].weights), biases: clone(lit[l].biases) }));
    } else this.layers = initLayers(this.layers, this.seed);
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }
  private markDirty() {
    const p = this.presetDef(this.presetId);
    this.pristine = this.state === 'IDLE' && this.stepCount === 0 && this.matchesPreset && JSON.stringify(this.layers) === JSON.stringify(p.initialLayers)
      && JSON.stringify(this.dataset) === JSON.stringify(p.dataset) && this.learningRate === p.defaultLearningRate && this.lossFunction === p.defaultLossFunction
      && this.pauseOnFirstDeadNeuron === p.defaultPauseOnFirstDead && this.seed === p.defaultSeed;
  }

  refreshMetrics() {
    const e = evaluate(this.layers, this.dataset.samples, this.lossFunction);
    this.datasetLoss = e.loss; this.datasetDead = e.dead; this.datasetSaturated = e.saturated; this.datasetGradRms = e.gradRms;
    this.computeWarnings();
    return e;
  }
  private computeWarnings() {
    const w: Warning[] = []; const n = this.layers.length;
    if (this.datasetLoss >= this.convergenceLoss) {
      this.datasetGradRms.forEach((r, l) => {
        if (l < n - 1 && r < 1e-4) w.push({ layer: l + 1, kind: 'vanishing', text: `Vanishing gradient: RMS(δ⁽${l + 1}⁾) = ${r.toExponential(1)} < 1e-4 while the loss is still ${this.datasetLoss.toFixed(4)}.` });
      });
      if (this.datasetGradRms[n - 1] < 1e-3) w.push({ layer: n, kind: 'vanishing', text: `Vanishing gradient at the output: RMS(δ⁽${n}⁾) = ${this.datasetGradRms[n - 1].toExponential(1)} < 1e-3.` });
    }
    if (this.grads) this.grads.dz.forEach((d, l) => {
      const r = Math.sqrt(d.reduce((s, v) => s + v * v, 0) / d.length);
      if (r > 100) w.push({ layer: l + 1, kind: 'exploding', text: `Exploding gradient: RMS(δ⁽${l + 1}⁾) = ${r.toFixed(1)} > 100 on this step.` });
    });
    this.warnings = w;
  }

  // ---------- divergence
  private diverge() {
    this.state = 'DIVERGED';
    const last = this.datasetLossHistory[this.datasetLossHistory.length - 1];
    if (last) this.events.push({ epoch: last.epoch, kind: 'diverged', note: 'Training diverged (NaN / Infinity detected)', loss: last.loss });
    return false;
  }

  // ---------- debugger actions (each commits synchronously)
  doForward(advance = true): boolean {
    if (advance && this.cacheStale) this.activeSampleIndex = this.nextSample();
    this.cache = forward(this.layers, this.sample.x); this.cacheStale = false;
    this.grads = null; this.sampleLoss = null;
    if (!isFiniteDeep(this.cache.a)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'FORWARDED';
    return true;
  }
  private nextSample() {
    for (let k = 1; k <= this.N; k++) {
      const i = (this.activeSampleIndex + k) % this.N;
      if (!this.samplesUpdatedInEpoch.includes(i)) return i;
    }
    return (this.activeSampleIndex + 1) % this.N;
  }
  doLoss(): boolean {
    if (!this.cache) return false;
    this.sampleLoss = lossOf(this.lossFunction, this.cache.a[this.layers.length - 1], this.sample.y);
    if (!Number.isFinite(this.sampleLoss)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'LOSS_COMPUTED';
    return true;
  }
  doBackward(): boolean {
    if (!this.cache) return false;
    this.grads = backward(this.layers, this.cache, this.sample.y, this.lossFunction);
    if (!isFiniteDeep(this.grads.dW) || !isFiniteDeep(this.grads.dz)) return this.diverge();
    if (this.state !== 'PLAYING') { this.state = 'BACKWARDED'; this.computeWarnings(); }
    return true;
  }
  doUpdate(): boolean {
    if (!this.grads) return false;
    const eta = this.learningRate, prev = this.layers, g = this.grads;
    const next = applyUpdate(prev, g, eta);
    if (!isFiniteDeep(next.map(L => [L.weights, L.biases]))) return this.diverge();
    this.lastUpdate = prev.map((L, l) => ({
      stepCount: this.stepCount + 1, epoch: this.epoch, sampleIndex: this.activeSampleIndex, learningRate: eta,
      prevW: L.weights, prevB: L.biases, deltaW: g.dW[l].map(r => r.map(v => -eta * v)), deltaB: g.db[l].map(v => -eta * v),
    }));
    const wasDead = this.datasetDead;
    this.layers = next; this.grads = null; this.cacheStale = true; this.stepCount++;
    if (!this.samplesUpdatedInEpoch.includes(this.activeSampleIndex)) this.samplesUpdatedInEpoch.push(this.activeSampleIndex);
    // sample loss EMA history (§6.1.1)
    if (this.sampleLoss !== null && Number.isFinite(this.sampleLoss)) {
      this.sampleEma = this.sampleEma === null ? this.sampleLoss : 0.9 * this.sampleEma + 0.1 * this.sampleLoss;
      this.pushRing(this.sampleLossHistory, { epoch: this.stepCount / this.N, loss: this.sampleEma });
    }
    const epochEnd = this.samplesUpdatedInEpoch.length >= this.N;
    let died: { l: number; i: number } | null = null;
    let ev: ReturnType<typeof evaluate> | null = null;
    if (!this.playing || epochEnd || this.pauseOnFirstDeadNeuron) {
      ev = this.refreshMetrics();
      if (!Number.isFinite(ev.loss)) return this.diverge();
      if (this.playing && this.pauseOnFirstDeadNeuron) {
        outer: for (let l = 0; l < this.layers.length; l++) for (let i = 0; i < this.datasetDead[l].length; i++)
          if (this.datasetDead[l][i] && !(wasDead[l] && wasDead[l][i])) { died = { l, i }; break outer; }
      }
    }
    if (epochEnd) {
      this.epoch++; this.samplesUpdatedInEpoch = [];
      this.pushRing(this.datasetLossHistory, { epoch: this.epoch, loss: this.datasetLoss });
    }
    if (died && ev) {
      const before = evaluate(prev, this.dataset.samples, this.lossFunction).zAll[died.l].map(z => z[died!.i]);
      this.deadEvent = { layer: died.l + 1, neuron: died.i + 1, zBefore: before, zAfter: ev.zAll[died.l].map(z => z[died!.i]) };
      this.lastEventNote = `Layer ${died.l + 1}, Neuron ${died.i + 1} died at update #${this.stepCount} (Epoch ${Math.max(1, Math.ceil(this.stepCount / this.N))})`;
      this.events.push({ epoch: this.stepCount / this.N, kind: 'dead', note: this.lastEventNote, loss: this.datasetLoss });
      this.state = 'UPDATED'; this.markDirty();
      return false; // stop the play loop; activeSampleIndex stays on the killing sample
    }
    if (!this.playing) this.state = 'UPDATED';
    this.markDirty();
    return true;
  }
  private pushRing(arr: LossPoint[], p: LossPoint) { arr.push(p); if (arr.length > RING) arr.splice(0, arr.length - RING); }

  /** One full training step while PLAYING. Returns false when play must stop. */
  playStep(): boolean {
    if (!this.doForward(true)) return false;
    if (!this.doLoss()) return false;
    if (!this.doBackward()) return false;
    return this.doUpdate();
  }
  // In PLAYING, forward from UPDATED-equivalent: always advance after the first step
  play() {
    if (this.state === 'DIVERGED') return;
    this.toast = null;
    // sample advance logic: treat as if we came from UPDATED when a step was already taken on this sample
    this.state = 'PLAYING';
    this.lastEventNote = null; this.deadEvent = null;
    this.emit();
  }
  /** Run a frame of play. */
  tick(budgetMs: number, maxSteps: number) {
    if (!this.playing) return;
    const t0 = performance.now();
    let n = 0;
    while (n < maxSteps && this.playing) {
      const ok = this.playStep(); n++;
      if (!ok) break;
      if (performance.now() - t0 > budgetMs) break;
    }
    this.markDirty();
    this.emit();
  }
  pause() {
    if (!this.playing) return;
    this.state = 'UPDATED';
    this.doForward(true); // Pause → FORWARDED
    this.refreshMetrics(); this.markDirty(); this.emit();
  }

  // ---------- manual buttons
  forwardBtn() { if (['IDLE', 'UPDATED', 'FORWARDED'].includes(this.state)) { this.doForward(); this.emit(); } }
  lossBtn() { if (this.state === 'FORWARDED') { this.doLoss(); this.emit(); } }
  backwardBtn() { if (this.state === 'LOSS_COMPUTED') { this.doBackward(); this.emit(); } }
  updateBtn() { if (this.state === 'BACKWARDED') { this.doUpdate(); this.emit(); } }

  // ---------- edits
  private toCustomDataset() {
    this.dataset = { ...this.dataset, id: 'custom' };
    this.toast = 'Switched to custom dataset (a⁽⁰⁾ / y edited) — click Restore Preset to revert';
    this.clearTransient(); this.baseline();
    this.doForward(false); this.state = 'FORWARDED'; this.markDirty(); this.emit();
  }
  editInput(j: number, v: number) {
    if (this.playing || this.state === 'DIVERGED' || !Number.isFinite(v) || v < -100 || v > 100) return false;
    this.dataset = clone(this.dataset); this.dataset.samples[this.activeSampleIndex].x[j] = v; this.toCustomDataset(); return true;
  }
  editTarget(k: number, v: number) {
    if (this.playing || this.state === 'DIVERGED' || !Number.isFinite(v) || v < -100 || v > 100) return false;
    this.dataset = clone(this.dataset); this.dataset.samples[this.activeSampleIndex].y[k] = v; this.toCustomDataset(); return true;
  }
  switchSample(i: number) {
    if (this.playing || this.state === 'DIVERGED') return;
    this.activeSampleIndex = ((i % this.N) + this.N) % this.N;
    if (this.state === 'IDLE') { this.cache = null; this.grads = null; this.sampleLoss = null; this.emit(); return; }
    this.state = 'FORWARDED'; this.doForward(false); this.emit();
  }
  setLearningRate(v: number) {
    if (!Number.isFinite(v) || v <= 0) return; this.learningRate = v; this.markDirty(); this.emit();
  }
  setLoss(t: LossType) {
    if (this.playing) return;
    if (t === 'bce' && this.layers[this.layers.length - 1].activation !== 'sigmoid') { this.toast = 'BCE needs a Sigmoid output layer.'; this.emit(); return; }
    this.lossFunction = t; this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }
  setSpeed(s: PlaySpeed) { this.playSpeed = s; this.emit(); }
  togglePauseDead() { this.pauseOnFirstDeadNeuron = !this.pauseOnFirstDeadNeuron; this.markDirty(); this.emit(); }
  toggleOverlay() { this.backwardOverlayEnabled = !this.backwardOverlayEnabled; this.emit(); }
  dismissToast() { this.toast = null; this.emit(); }

  // ---------- Phase 2: architecture editor, activation switching, init
  checkPresetMatch() {
    const p = this.presetDef(this.presetId).initialLayers;
    this.matchesPreset = p.length === this.layers.length && this.layers.every((L, l) =>
      L.inputDim === p[l].inputDim && L.outputDim === p[l].outputDim && L.activation === p[l].activation && L.initialization === p[l].initialization && L.biasInit === p[l].biasInit);
  }
  setActivation(l: number, f: ActivationType) {
    if (this.playing) return;
    this.layers = this.layers.map((L, i) => i === l ? { ...L, activation: f } : L);
    if (this.lossFunction === 'bce' && this.layers[this.layers.length - 1].activation !== 'sigmoid') this.lossFunction = 'mse';
    this.checkPresetMatch(); this.clearTransient(); this.baseline(); this.doForward(false); this.state = 'FORWARDED'; this.markDirty(); this.emit();
  }
  applyArchitecture(spec: { hidden: { dim: number; activation: ActivationType; initialization: InitType; biasInit: BiasInitType }[]; output: { activation: ActivationType; initialization: InitType; biasInit: BiasInitType }; seed: number }) {
    if (this.playing) return;
    const outDim = this.dataset.samples[0].y.length;
    const dims = [this.inputDim, ...spec.hidden.map(h => h.dim), outDim];
    const all = [...spec.hidden.map(h => ({ ...h, kind: 'hidden' as const })), { ...spec.output, dim: outDim, kind: 'output' as const }];
    const layers: DenseLayer[] = all.map((h, i) => ({ id: `L${i + 1}`, name: `Layer ${i + 1}`, kind: h.kind, inputDim: dims[i], outputDim: dims[i + 1], activation: h.activation, initialization: h.initialization, biasInit: h.biasInit, weights: [], biases: [] }));
    this.seed = spec.seed;
    this.layers = layers; this.checkPresetMatch();
    this.layers = this.matchesPreset && spec.seed === this.presetDef(this.presetId).defaultSeed ? clone(this.presetDef(this.presetId).initialLayers).map((L, l) => ({ ...L, ...layers[l], weights: this.presetDef(this.presetId).initialLayers[l].weights, biases: this.presetDef(this.presetId).initialLayers[l].biases })) : initLayers(layers, spec.seed);
    if (this.lossFunction === 'bce' && this.layers[this.layers.length - 1].activation !== 'sigmoid') this.lossFunction = 'mse';
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }

  // ---------- JSON export / import (§6.3, schemaVersion 1.0)
  exportJSON() {
    return JSON.stringify({
      schemaVersion: '1.1', family: 'mlp', ...(this.presetId === 'custom' ? { modelName: this.preset.modelName } : {}), activePresetId: this.presetId,
      layers: [{ id: 'L0', name: 'Layer 0', kind: 'input', dim: this.inputDim }, ...this.layers],
      dataset: this.dataset, lossFunction: this.lossFunction, learningRate: this.learningRate, seed: this.seed,
    }, null, 2);
  }
  importJSON(text: string): string | null {
    if (this.playing) return 'Pause first.';
    let d: any;
    try { d = JSON.parse(text); } catch { return 'Not valid JSON.'; }
    if (d.schemaVersion !== '1.0' && d.schemaVersion !== '1.1') return 'schemaVersion must be "1.0" or "1.1".';
    if (d.family && !['mlp', 'fnn'].includes(d.family)) return `family "${d.family}" is not part of the MLP family.`;
    if (d.activePresetId === 'custom' || !(d.activePresetId in PRESETS)) {
      const r = parseModel(text, d.modelName ?? 'imported');
      if (!r.model) return r.errors.join(' ');
      if (!r.model.dataset) return 'A custom model export must include its dataset.';
      this.loadCustom(r.model, r.model.dataset);
      return null;
    }
    if (!Array.isArray(d.layers) || d.layers[0]?.kind !== 'input') return 'layers[0] must be the input layer.';
    const dense = d.layers.slice(1) as DenseLayer[];
    if (dense.length < 1 || d.layers.length > 6) return 'Between 1 and 5 dense layers (max 6 layers).';
    let prevDim = d.layers[0].dim;
    if (!(prevDim >= 1 && prevDim <= 16)) return 'Input dim must be 1–16.';
    for (const [i, L] of dense.entries()) {
      if (L.inputDim !== prevDim) return `Layer ${i + 1}: inputDim ${L.inputDim} ≠ ${prevDim}.`;
      if (!(L.outputDim >= 1 && L.outputDim <= 16)) return `Layer ${i + 1}: outputDim must be 1–16.`;
      if (!['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear'].includes(L.activation)) return `Layer ${i + 1}: unknown activation.`;
      if (!Array.isArray(L.weights) || L.weights.length !== L.outputDim || L.weights.some(r => !Array.isArray(r) || r.length !== L.inputDim)) return `Layer ${i + 1}: weights shape must be ${L.outputDim}×${L.inputDim}.`;
      if (!Array.isArray(L.biases) || L.biases.length !== L.outputDim) return `Layer ${i + 1}: biases length must be ${L.outputDim}.`;
      if (!isFiniteDeep(L.weights) || !isFiniteDeep(L.biases)) return `Layer ${i + 1}: non-finite values.`;
      prevDim = L.outputDim;
    }
    const s = d.dataset?.samples;
    if (!Array.isArray(s) || !s.length) return 'dataset.samples missing.';
    for (const x of s) if (!Array.isArray(x.x) || x.x.length !== d.layers[0].dim || !Array.isArray(x.y) || x.y.length !== prevDim || [...x.x, ...x.y].some((v: number) => !Number.isFinite(v) || v < -100 || v > 100)) return 'Every sample needs finite x/y in [-100, 100] matching the input/output dims.';
    if (!['mse', 'bce'].includes(d.lossFunction)) return 'lossFunction must be mse or bce.';
    if (!(d.learningRate >= 0.001 && d.learningRate <= 5)) return 'learningRate must be 0.001–5.';
    this.presetId = d.activePresetId; this.inputDim = d.layers[0].dim;
    this.layers = dense.map((L, i) => ({ id: `L${i + 1}`, name: `Layer ${i + 1}`, kind: i === dense.length - 1 ? 'output' : 'hidden', inputDim: L.inputDim, outputDim: L.outputDim, activation: L.activation, initialization: L.initialization ?? 'auto', biasInit: L.biasInit ?? 'auto', weights: L.weights, biases: L.biases }));
    this.dataset = { id: d.dataset.id ?? 'custom', name: d.dataset.name ?? 'Imported', samples: s.map((x: DataSample) => ({ x: x.x, y: x.y })) };
    this.lossFunction = d.lossFunction; this.learningRate = d.learningRate; this.seed = (d.seed >>> 0) || 1;
    this.activeSampleIndex = 0; this.checkPresetMatch(); this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
    return null;
  }

  // ---------- v3.5 §19: uploads
  loadCustom(m: ParsedModel, ds: DatasetConfig) {
    if (this.playing) return;
    this.customPreset = {
      id: 'custom', name: `Custom: ${m.name}`, modelName: m.name, phase: 2,
      whatToTry: 'Your uploaded model. Press Forward, or Play to train it, then click a layer to inspect it.',
      defaultLearningRate: m.learningRate, defaultLossFunction: m.loss, defaultPauseOnFirstDead: false, defaultSeed: m.seed, convergenceLoss: 0.01,
      dataset: clone({ ...ds, id: 'custom' }), inputDim: m.inputDim, initialLayers: clone(m.layers),
    };
    this.loadPreset('custom');
  }
  datasetFits(ds: DatasetConfig) {
    return ds.samples[0].x.length === this.inputDim && ds.samples[0].y.length === this.layers[this.layers.length - 1].outputDim;
  }
  applyDataset(ds: DatasetConfig) {
    if (this.playing) return;
    const inD = ds.samples[0].x.length, outD = ds.samples[0].y.length;
    if (!this.datasetFits(ds)) {
      // adapt: Layer 1 input width and output width change; only those layers are re-drawn from the seed
      const n = this.layers.length;
      const adapted = this.layers.map((L, l) => ({ ...L, inputDim: l === 0 ? inD : L.inputDim, outputDim: l === n - 1 ? outD : L.outputDim }));
      const fresh = initLayers(adapted, this.seed);
      this.layers = adapted.map((L, l) => (l === 0 || l === n - 1) ? fresh[l] : L);
      this.inputDim = inD; this.checkPresetMatch();
      if (this.lossFunction === 'bce' && this.layers[n - 1].activation !== 'sigmoid') this.lossFunction = 'mse';
    }
    this.dataset = clone({ ...ds, id: 'custom' }); this.activeSampleIndex = 0;
    this.toast = `Switched to the uploaded dataset "${ds.name}" (${ds.samples.length} samples) — Restore Preset reverts`;
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }

  loadBenchmark() {
    const spec = { hidden: Array.from({ length: 4 }, () => ({ dim: 16, activation: 'relu' as ActivationType, initialization: 'auto' as InitType, biasInit: 'auto' as BiasInitType })), output: { activation: 'sigmoid' as ActivationType, initialization: 'auto' as InitType, biasInit: 'auto' as BiasInitType }, seed: 1 };
    this.inputDim = 16;
    this.dataset = { id: 'custom', name: 'Benchmark 6×16', samples: Array.from({ length: 4 }, (_, k) => ({ x: Array.from({ length: 16 }, (_, j) => ((j + k) % 3) / 2), y: [k % 2] })) };
    this.applyArchitecture(spec);
    this.layers[this.layers.length - 1] = { ...this.layers[this.layers.length - 1] };
    this.toast = 'Dev benchmark: synthetic 6 × 16 network (~1,280 edges).'; this.emit();
  }
}
