// Transformer debugger (§4 state machine, §14.5). Framework-free; mirrors the MLP / CNN / RNN Sim public surface.
import { tfForward, tfBackward, tfApplyUpdate, tfEvaluate, tfInit, tfOps, seqLoss, paramCount, paramTensors, probs } from './engine.ts';
import type { TfModel, TfCache, TfGrads, SeqSample, TfOp } from './engine.ts';
import { TF_PRESETS, tfBenchmarkPreset } from './presets.ts';
import type { TfPreset, TfPresetId } from './presets.ts';
import type { DebuggerState, PlaySpeed, LossPoint, ChartEvent } from '../sim.ts';
import { isFiniteDeep, mulberry32 } from '../engine.ts';
import { parseTfModel } from './upload.ts';

const RING = 100_000;
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
export const TF_LIMITS = { maxVocab: 12, maxT: 12, maxD: 32, maxHeads: 4, maxBlocks: 2, maxSamples: 64 };
export interface TfLastUpdate { stepCount: number; epoch: number; sampleIndex: number; learningRate: number; prev: TfModel; grads: TfGrads }
export type TfCustom = TfPreset & { hadWeights: boolean; modelName: string };
export interface Sampling { temperature: number; greedy: boolean; mode: 'topk' | 'topp'; k: number; p: number; seed: number }
export type TfWarning = { kind: 'vanishing' | 'exploding'; text: string };

/** p = softmax(z / τ), then Top-k or Top-p filtering and renormalisation (ties break by ascending token id) (§14.4). */
export function samplingDist(logits: number[], s: Sampling): { base: number[]; temp: number[]; kept: boolean[]; final: number[] } {
  const sm = (z: number[]) => { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const t = e.reduce((a, b) => a + b, 0); return e.map(v => v / t); };
  const base = sm(logits), temp = sm(logits.map(v => v / Math.max(1e-6, s.temperature)));
  const order = temp.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]).map(([, i]) => i);
  const kept = new Array(logits.length).fill(false);
  if (s.greedy) kept[order[0]] = true;
  else if (s.mode === 'topk') order.slice(0, Math.max(1, Math.min(s.k, order.length))).forEach(i => { kept[i] = true; });
  else { let c = 0; for (const i of order) { kept[i] = true; c += temp[i]; if (c >= s.p) break; } }
  const z = temp.reduce((a, p, i) => a + (kept[i] ? p : 0), 0);
  return { base, temp, kept, final: temp.map((p, i) => kept[i] ? p / z : 0) };
}

export class TfSim {
  readonly family = 'transformer' as const;
  presetId: TfPresetId | 'tf_benchmark' | 'custom' = 'tiny_lm_cycle';
  customPreset: TfCustom | null = null;
  presetObj: TfPreset = TF_PRESETS.tiny_lm_cycle;
  model: TfModel = TF_PRESETS.tiny_lm_cycle.model;
  samples: SeqSample[] = [];
  vocab: string[] = [];
  datasetName = '';
  customData = false;
  learningRate = 0.1;
  seed = 1;
  state: DebuggerState = 'IDLE';
  playSpeed: PlaySpeed = '10x';
  readonly pauseOnFirstDeadNeuron = false; // hidden for Transformer presets (§14.5)
  backwardOverlayEnabled = true;
  /** view-only: the focused token (position) and attention head */
  focusT = 0;
  head = 0;
  sampling: Sampling = { temperature: 0.8, greedy: false, mode: 'topk', k: 5, p: 0.9, seed: 42 };
  sampled: { t: number; tok: number; draw: number } | null = null;
  lastEventNote: string | null = null;
  activeSampleIndex = 0;
  samplesUpdatedInEpoch: number[] = [];
  stepCount = 0;
  epoch = 0;
  sampleLoss: number | null = null;
  datasetLoss = 0;
  datasetCorrect = 0;
  datasetScored = 0;
  datasetLastCorrect = 0;
  datasetGradRms: number[] = [];
  datasetDead: number[][] = [];
  warnings: TfWarning[] = [];
  datasetLossHistory: LossPoint[] = [];
  sampleLossHistory: LossPoint[] = [];
  sampleEma: number | null = null;
  events: ChartEvent[] = [];
  cache: TfCache | null = null;
  cacheStale = false;
  grads: TfGrads | null = null;
  lastUpdate: TfLastUpdate | undefined;
  deadEvent = null;
  toast: string | null = null;
  pristine = true;
  matchesPreset = true;
  readonly lossFunction = 'cce' as const;
  version = 0;
  private subs = new Set<() => void>();

  constructor(id: TfPresetId = 'tiny_lm_cycle') { this.loadPreset(id); }
  subscribe = (f: () => void) => { this.subs.add(f); return () => { this.subs.delete(f); }; };
  emit() { this.version++; this.subs.forEach(f => f()); }

  get preset() { return this.presetObj; }
  get trainable() { return true; }
  get N() { return this.samples.length; }
  get sample(): SeqSample { return this.samples[this.activeSampleIndex]; }
  get T() { return this.sample.x.length; }
  get ops(): TfOp[] { return tfOps(this.model); }
  get classes() { return this.vocab; }
  get convergenceLoss() { return this.presetObj.convergenceLoss; }
  get paramCount() { return paramCount(this.model); }
  get playing() { return this.state === 'PLAYING'; }
  get evalSet(): SeqSample[] { if (this.N <= 16) return this.samples; const k = this.N / 16; return Array.from({ length: 16 }, (_, i) => this.samples[Math.floor(i * k)]); }

  private clearTransient() {
    this.cache = null; this.grads = null; this.cacheStale = false; this.lastUpdate = undefined; this.lastEventNote = null;
    this.epoch = 0; this.stepCount = 0; this.samplesUpdatedInEpoch = []; this.datasetLossHistory = []; this.sampleLossHistory = [];
    this.sampleEma = null; this.events = []; this.sampleLoss = null; this.sampled = null;
    if (this.focusT >= this.T) this.focusT = this.T - 1;
    if (this.head >= this.model.heads) this.head = 0;
  }
  private baseline() {
    this.refreshMetrics();
    this.datasetLossHistory = Number.isFinite(this.datasetLoss) ? [{ epoch: 0, loss: this.datasetLoss }] : [];
    this.sampleLossHistory = [];
  }
  loadPreset(id: TfPresetId | 'tf_benchmark' | 'custom') {
    if (id === 'custom' && !this.customPreset) id = 'tiny_lm_cycle';
    const p = id === 'tf_benchmark' ? tfBenchmarkPreset() : id === 'custom' ? this.customPreset! : TF_PRESETS[id];
    this.presetId = id; this.presetObj = p;
    this.model = clone(p.model); this.samples = clone(p.samples); this.vocab = [...p.vocab];
    this.datasetName = p.datasetName; this.customData = false;
    this.learningRate = p.learningRate; this.seed = p.seed;
    this.activeSampleIndex = 0; this.focusT = Math.min(this.focusT, this.T - 1); this.clearTransient(); this.baseline();
    this.state = 'IDLE'; this.pristine = true; this.matchesPreset = true; this.toast = null;
    this.emit();
  }
  switchPreset(id: TfPresetId | 'custom') { if (!this.playing) this.loadPreset(id); }
  restorePreset() { if (!this.playing) this.loadPreset(this.presetId); }
  resetWeights() {
    if (this.playing) return;
    const m = this.model;
    this.model = this.presetId === 'custom' && !this.customPreset?.hadWeights ? tfInit({ V: m.V, d: m.d, heads: m.heads, dff: m.dff, Tmax: m.Tmax, nBlocks: m.blocks.length }, this.seed) : clone(this.presetObj.model);
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }
  private markDirty() {
    const p = this.presetObj;
    this.pristine = this.state === 'IDLE' && this.stepCount === 0 && !this.customData && JSON.stringify(this.model) === JSON.stringify(p.model) && this.learningRate === p.learningRate;
  }
  refreshMetrics() {
    const e = tfEvaluate(this.model, this.evalSet);
    this.datasetLoss = e.loss; this.datasetCorrect = e.correct; this.datasetScored = e.scored; this.datasetLastCorrect = e.lastCorrect;
    this.datasetGradRms = e.gradRms; this.datasetDead = e.dead;
    // gradient warnings (§14.5): RMS over samples × tokens × features, thresholds 10⁻⁴ / 10²
    const w: TfWarning[] = [], g = e.gradRms, ops = this.ops;
    const lo = g.findIndex((v, k) => k < ops.length - 1 && v > 0 && v < 1e-4);
    if (e.loss >= this.convergenceLoss && lo >= 0) w.push({ kind: 'vanishing', text: `Vanishing gradient: RMS(∂L/∂ ${ops[lo].name}) = ${g[lo].toExponential(1)} < 10⁻⁴ while the loss is still ${e.loss.toFixed(4)}.` });
    const hi = g.findIndex(v => v > 100);
    if (hi >= 0) w.push({ kind: 'exploding', text: `Exploding gradient: RMS(∂L/∂ ${ops[hi].name}) = ${g[hi].toExponential(1)} > 10². Try a smaller η.` });
    this.warnings = w;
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
    if (advance && this.cacheStale) this.activeSampleIndex = this.nextSample();
    this.cache = tfForward(this.model, this.sample.x); this.cacheStale = false; this.grads = null; this.sampleLoss = null; this.sampled = null;
    if (this.focusT >= this.T) this.focusT = this.T - 1;
    if (!isFiniteDeep(this.cache.ops.map(o => o.out))) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'FORWARDED';
    return true;
  }
  doLoss(): boolean {
    if (!this.cache) return false;
    this.sampleLoss = seqLoss(this.cache, this.sample);
    if (!Number.isFinite(this.sampleLoss)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'LOSS_COMPUTED';
    return true;
  }
  doBackward(): boolean {
    if (!this.cache) return false;
    this.grads = tfBackward(this.model, this.cache, this.sample, this.sample.x);
    if (!isFiniteDeep(paramTensors(this.grads.params))) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'BACKWARDED';
    return true;
  }
  doUpdate(): boolean {
    if (!this.grads) return false;
    const eta = this.learningRate, prev = this.model, g = this.grads;
    const next = tfApplyUpdate(prev, g.params, eta);
    if (!isFiniteDeep(paramTensors(next))) return this.diverge();
    this.lastUpdate = { stepCount: this.stepCount + 1, epoch: this.epoch, sampleIndex: this.activeSampleIndex, learningRate: eta, prev, grads: g };
    this.model = next; this.grads = null; this.cacheStale = true; this.stepCount++;
    if (!this.samplesUpdatedInEpoch.includes(this.activeSampleIndex)) this.samplesUpdatedInEpoch.push(this.activeSampleIndex);
    if (this.sampleLoss !== null && Number.isFinite(this.sampleLoss)) {
      this.sampleEma = this.sampleEma === null ? this.sampleLoss : 0.9 * this.sampleEma + 0.1 * this.sampleLoss;
      this.pushRing(this.sampleLossHistory, { epoch: this.stepCount / this.N, loss: this.sampleEma });
    }
    const epochEnd = this.samplesUpdatedInEpoch.length >= this.N;
    if (!this.playing || epochEnd) { const ev = this.refreshMetrics(); if (!Number.isFinite(ev.loss)) return this.diverge(); }
    if (epochEnd) { this.epoch++; this.samplesUpdatedInEpoch = []; this.pushRing(this.datasetLossHistory, { epoch: this.epoch, loss: this.datasetLoss }); }
    if (!this.playing) this.state = 'UPDATED';
    this.markDirty();
    return true;
  }
  private pushRing(arr: LossPoint[], p: LossPoint) { arr.push(p); if (arr.length > RING) arr.splice(0, arr.length - RING); }

  playStep(): boolean { return this.doForward(true) && this.doLoss() && this.doBackward() && this.doUpdate(); }
  play() { if (this.state === 'DIVERGED') return; this.toast = null; this.state = 'PLAYING'; this.lastEventNote = null; this.emit(); }
  tick(budgetMs: number, maxSteps: number) {
    if (!this.playing) return;
    const t0 = performance.now(); let n = 0;
    while (n < maxSteps && this.playing) { const ok = this.playStep(); n++; if (!ok) break; if (performance.now() - t0 > budgetMs) break; }
    this.markDirty(); this.emit();
  }
  pause() { if (!this.playing) return; this.state = 'UPDATED'; this.doForward(true); this.refreshMetrics(); this.markDirty(); this.emit(); }
  forwardBtn() { if (['IDLE', 'UPDATED', 'FORWARDED'].includes(this.state)) { this.doForward(); this.emit(); } }
  lossBtn() { if (this.state === 'FORWARDED') { this.doLoss(); this.emit(); } }
  backwardBtn() { if (this.state === 'LOSS_COMPUTED') { this.doBackward(); this.emit(); } }
  updateBtn() { if (this.state === 'BACKWARDED') { this.doUpdate(); this.emit(); } }

  // ---------- view-only focus
  setFocus(t: number) { this.focusT = Math.max(0, Math.min(this.T - 1, Math.round(t))); this.emit(); }
  setHead(h: number) { this.head = Math.max(0, Math.min(this.model.heads - 1, h)); this.emit(); }
  setSampling(s: Partial<Sampling>) { this.sampling = { ...this.sampling, ...s }; this.sampled = null; this.emit(); }
  /** Draw a next token after position t with the sampling settings (seeded, mulberry32). Does not append. */
  sampleNext(t: number) {
    const c = this.cache; if (!c) return;
    const d = samplingDist(c.ops[c.ops.length - 1].out[t], this.sampling);
    const draw = this.sampled ? this.sampled.draw + 1 : 0;
    const r = mulberry32((this.sampling.seed + 7919 * draw) >>> 0)();
    let acc = 0, tok = d.final.findIndex(p => p > 0);
    for (let i = 0; i < d.final.length; i++) { acc += d.final[i]; if (r < acc) { tok = i; break; } }
    this.sampled = { t, tok, draw }; this.emit();
  }

  // ---------- inputs
  switchSample(i: number) {
    if (this.playing || this.state === 'DIVERGED') return;
    this.activeSampleIndex = ((i % this.N) + this.N) % this.N;
    if (this.focusT >= this.T) this.focusT = this.T - 1;
    this.sampled = null;
    if (this.state === 'IDLE') { this.cache = null; this.grads = null; this.sampleLoss = null; this.emit(); return; }
    this.state = 'FORWARDED'; this.doForward(false); this.markDirty(); this.emit();
  }
  /** Change token x_t of the active sequence → custom dataset (§4 edit rule). The targets follow the inputs (next-token task). */
  editToken(t: number, tok: number) {
    if (this.playing || this.state === 'DIVERGED' || !(tok >= 0 && tok < this.model.V)) return;
    this.samples = clone(this.samples);
    const s = this.samples[this.activeSampleIndex]; s.x[t] = tok;
    if (t > 0) s.y[t - 1] = tok;
    this.customData = true; this.datasetName = 'Custom (edited)';
    this.toast = 'Switched to a custom dataset (a token was edited). Click Restore Preset to revert';
    this.clearTransient(); this.baseline(); this.doForward(false); this.state = 'FORWARDED'; this.markDirty(); this.emit();
  }
  setLearningRate(v: number) { if (!Number.isFinite(v) || v <= 0) return; this.learningRate = v; this.markDirty(); this.emit(); }
  setSpeed(s: PlaySpeed) { this.playSpeed = s; this.emit(); }
  togglePauseDead() { /* hidden for Transformer presets (§14.5) */ }
  toggleOverlay() { this.backwardOverlayEnabled = !this.backwardOverlayEnabled; this.emit(); }
  dismissToast() { this.toast = null; this.emit(); }

  // ---------- Export / Import v2 (§15.6)
  exportJSON() {
    const m = this.model;
    return JSON.stringify({
      schemaVersion: '2.0', family: 'transformer', activePresetId: this.presetId, ...(this.presetId === 'custom' ? { modelName: this.customPreset?.modelName } : {}),
      vocab: this.vocab, task: 'next_token',
      model: { vocabSize: m.V, dModel: m.d, heads: m.heads, dff: m.dff, context: m.Tmax, nBlocks: m.blocks.length, E: m.E, P: m.P, blocks: m.blocks, lnf: m.lnf },
      dataset: { name: this.datasetName, samples: this.samples },
      lossFunction: 'cce', learningRate: this.learningRate, seed: this.seed,
    }, null, 1);
  }
  importJSON(text: string): string | null {
    if (this.playing) return 'Pause first.';
    const r = parseTfModel(text, 'imported');
    if (!r.model) return r.errors.join(' ');
    let c = r.model;
    if (!c.samples.length) {
      if (c.model.V !== this.model.V) return `This model expects ${c.model.V} tokens but has no sequences of its own; the current dataset has ${this.model.V}. Use Upload… to add matching sequences.`;
      if (Math.max(...this.samples.map(s => s.x.length)) > c.model.Tmax) return `This model has ${c.model.Tmax} positions, shorter than the current sequences. Use Upload… to add matching sequences.`;
      c = { ...c, vocab: [...this.vocab], samples: clone(this.samples), datasetName: this.datasetName };
    }
    this.customPreset = c; this.loadPreset('custom'); return null;
  }
  loadCustom(c: TfCustom) { if (this.playing) return; this.customPreset = c; this.loadPreset('custom'); }
  asCustomBase(): TfCustom { return this.presetId === 'custom' && this.customPreset ? this.customPreset : { ...this.presetObj, hadWeights: true, modelName: this.presetObj.name }; }
  /** p for every position, or null */
  get probs() { return this.cache?.ops[this.cache.ops.length - 1] ? probs(this.cache) : null; }
}
