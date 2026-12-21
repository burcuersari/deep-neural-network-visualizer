// RNN debugger (§4 state machine, §13, §15.3). Framework-free; mirrors the MLP / CNN Sim public surface.
import { rnnForward, rnnBackward, rnnApplyUpdate, rnnEvaluate, rnnInit, seqLoss, paramCount, paramTensors } from './engine.ts';
import type { RnnModel, RnnCache, RnnGrads, SeqSample, CellType } from './engine.ts';
import { RNN_PRESETS, benchmarkPreset } from './presets.ts';
import type { RnnPreset, RnnPresetId } from './presets.ts';
import type { DebuggerState, PlaySpeed, LossPoint, ChartEvent } from '../sim.ts';
import { isFiniteDeep } from '../engine.ts';

const RING = 100_000;
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
export const RNN_LIMITS = { maxVocab: 8, maxHidden: 16, maxT: 12, maxClasses: 8, minClasses: 2, maxSamples: 64, clipDefault: 5 };
export interface RnnLastUpdate { stepCount: number; epoch: number; sampleIndex: number; learningRate: number; prev: RnnModel; grads: RnnGrads }
export type RnnWarning = { kind: 'vanishing' | 'exploding'; text: string };
export type RnnCustom = RnnPreset & { hadWeights: boolean; modelName: string };

export class RnnSim {
  readonly family = 'rnn' as const;
  presetId: RnnPresetId | 'rnn_benchmark' | 'custom' = 'rnn_cycle';
  customPreset: RnnCustom | null = null;
  presetObj: RnnPreset = RNN_PRESETS.rnn_cycle;
  model: RnnModel = RNN_PRESETS.rnn_cycle.model;
  samples: SeqSample[] = [];
  vocab: string[] = [];
  classNames: string[] = [];
  datasetName = '';
  customData = false;
  learningRate = 0.2;
  seed = 1;
  /** Optional global-norm gradient clipping (§13.1): null = off. */
  gradClip: number | null = null;
  state: DebuggerState = 'IDLE';
  playSpeed: PlaySpeed = '10x';
  readonly pauseOnFirstDeadNeuron = false; // hidden for RNN presets (§13.6)
  backwardOverlayEnabled = true;
  /** view-only time scrubber (0-based timestep) */
  scrubT = 0;
  lastEventNote: string | null = null;
  activeSampleIndex = 0;
  samplesUpdatedInEpoch: number[] = [];
  stepCount = 0;
  epoch = 0;
  sampleLoss: number | null = null;
  datasetLoss = 0;
  datasetCorrect = 0;
  datasetScored = 0;
  datasetGradRms: number[] = [];
  datasetSaturated: boolean[] = [];
  warnings: RnnWarning[] = [];
  datasetLossHistory: LossPoint[] = [];
  sampleLossHistory: LossPoint[] = [];
  sampleEma: number | null = null;
  events: ChartEvent[] = [];
  cache: RnnCache | null = null;
  cacheStale = false;
  grads: RnnGrads | null = null;
  lastUpdate: RnnLastUpdate | undefined;
  deadEvent = null;
  toast: string | null = null;
  pristine = true;
  matchesPreset = true;
  readonly lossFunction = 'cce' as const;
  version = 0;
  private subs = new Set<() => void>();

  constructor(id: RnnPresetId = 'rnn_cycle') { this.loadPreset(id); }
  subscribe = (f: () => void) => { this.subs.add(f); return () => { this.subs.delete(f); }; };
  emit() { this.version++; this.subs.forEach(f => f()); }

  get preset() { return this.presetObj; }
  get trainable() { return true; }
  get N() { return this.samples.length; }
  get sample(): SeqSample { return this.samples[this.activeSampleIndex]; }
  get T() { return this.sample.x.length; }
  get cell(): CellType { return this.model.cell; }
  get convergenceLoss() { return this.presetObj.convergenceLoss; }
  get paramCount() { return paramCount(this.model); }
  get playing() { return this.state === 'PLAYING'; }
  get classes() { return this.classNames; }
  /** evalSet (§15.3): the full dataset when N ≤ 16, otherwise a deterministic 16-sample probe (every k-th sequence). */
  get evalSet(): SeqSample[] { if (this.N <= 16) return this.samples; const k = this.N / 16; return Array.from({ length: 16 }, (_, i) => this.samples[Math.floor(i * k)]); }

  private clearTransient() {
    this.cache = null; this.grads = null; this.cacheStale = false; this.lastUpdate = undefined; this.lastEventNote = null;
    this.epoch = 0; this.stepCount = 0; this.samplesUpdatedInEpoch = []; this.datasetLossHistory = []; this.sampleLossHistory = [];
    this.sampleEma = null; this.events = []; this.sampleLoss = null; this.scrubT = 0;
  }
  private baseline() {
    this.refreshMetrics();
    this.datasetLossHistory = Number.isFinite(this.datasetLoss) ? [{ epoch: 0, loss: this.datasetLoss }] : [];
    this.sampleLossHistory = [];
  }
  loadPreset(id: RnnPresetId | 'rnn_benchmark' | 'custom') {
    if (id === 'custom' && !this.customPreset) id = 'rnn_cycle';
    const p = id === 'rnn_benchmark' ? benchmarkPreset() : id === 'custom' ? this.customPreset! : RNN_PRESETS[id];
    this.presetId = id; this.presetObj = p;
    this.model = clone(p.model); this.samples = clone(p.samples); this.vocab = [...p.vocab]; this.classNames = [...p.classes];
    this.datasetName = p.datasetName; this.customData = false;
    this.learningRate = p.learningRate; this.seed = p.seed; this.gradClip = null;
    this.activeSampleIndex = 0; this.clearTransient(); this.baseline();
    this.state = 'IDLE'; this.pristine = true; this.matchesPreset = true; this.toast = null;
    this.emit();
  }
  switchPreset(id: RnnPresetId | 'custom') { if (!this.playing) this.loadPreset(id); }
  restorePreset() { if (!this.playing) this.loadPreset(this.presetId); }
  resetWeights() {
    if (this.playing) return;
    this.model = this.presetId === 'custom' && !this.customPreset?.hadWeights ? rnnInit(this.model, this.seed) : clone(this.presetObj.model);
    this.clearTransient(); this.baseline(); this.state = 'IDLE'; this.markDirty(); this.emit();
  }
  private markDirty() {
    const p = this.presetObj;
    this.pristine = this.state === 'IDLE' && this.stepCount === 0 && !this.customData && this.gradClip === null && JSON.stringify(this.model) === JSON.stringify(p.model) && this.learningRate === p.learningRate;
  }
  refreshMetrics() {
    const e = rnnEvaluate(this.model, this.evalSet);
    this.datasetLoss = e.loss; this.datasetCorrect = e.correct; this.datasetScored = e.scored; this.datasetGradRms = e.gradRms; this.datasetSaturated = e.saturated;
    const w: RnnWarning[] = [], g = e.gradRms, mx = Math.max(...g);
    if (e.loss >= this.convergenceLoss && mx > 0 && g[0] / mx < 1e-3) w.push({ kind: 'vanishing', text: `Vanishing gradient through time: RMS(δ₁) / max RMS(δₜ) = ${(g[0] / mx).toExponential(1)} < 10⁻³ while the loss is still ${e.loss.toFixed(4)}. The first timestep gets almost no learning signal.` });
    const big = g.findIndex(v => v > 100);
    if (big >= 0) w.push({ kind: 'exploding', text: `Exploding gradient: RMS(δ at t = ${big + 1}) = ${g[big].toExponential(1)} > 10². Try a smaller η or turn on gradient clipping.` });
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
    this.cache = rnnForward(this.model, this.sample.x); this.cacheStale = false; this.grads = null; this.sampleLoss = null;
    if (this.scrubT >= this.T) this.scrubT = this.T - 1;
    if (!isFiniteDeep(this.cache.steps.map(s => [s.h, s.logits]))) return this.diverge();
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
    this.grads = rnnBackward(this.model, this.cache, this.sample, this.sample.x, this.gradClip);
    if (!isFiniteDeep(paramTensors(this.grads)) || !isFiniteDeep(this.grads.dh)) return this.diverge();
    if (this.state !== 'PLAYING') this.state = 'BACKWARDED';
    return true;
  }
  doUpdate(): boolean {
    if (!this.grads) return false;
    const eta = this.learningRate, prev = this.model, g = this.grads;
    const next = rnnApplyUpdate(prev, g, eta);
    if (!isFiniteDeep(paramTensors({ dWhy: next.Why, dby: next.by, rnn: next.rnn, lstm: next.lstm }))) return this.diverge();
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

  // ---------- view-only time scrubber (§13.3)
  setScrub(t: number) { const T = this.T; this.scrubT = Math.max(0, Math.min(T - 1, Math.round(t))); this.emit(); }

  // ---------- inputs
  switchSample(i: number) {
    if (this.playing || this.state === 'DIVERGED') return;
    this.activeSampleIndex = ((i % this.N) + this.N) % this.N;
    if (this.scrubT >= this.T) this.scrubT = this.T - 1;
    if (this.state === 'IDLE') { this.cache = null; this.grads = null; this.sampleLoss = null; this.emit(); return; }
    this.state = 'FORWARDED'; this.doForward(false); this.markDirty(); this.emit();
  }
  /** Change token x_t of the active sequence → custom dataset (§4 edit rule). For next-token tasks the targets follow the inputs. */
  editToken(t: number, tok: number) {
    if (this.playing || this.state === 'DIVERGED' || !(tok >= 0 && tok < this.model.V)) return;
    this.samples = clone(this.samples);
    const s = this.samples[this.activeSampleIndex]; s.x[t] = tok;
    if (this.presetObj.task === 'next_token' && t > 0 && tok < this.model.K) s.y[t - 1] = tok;
    this.customData = true; this.datasetName = 'Custom (edited)';
    this.toast = 'Switched to a custom dataset (x_t edited). Click Restore Preset to revert';
    this.clearTransient(); this.baseline(); this.doForward(false); this.state = 'FORWARDED'; this.markDirty(); this.emit();
  }
  setLearningRate(v: number) { if (!Number.isFinite(v) || v <= 0) return; this.learningRate = v; this.markDirty(); this.emit(); }
  setSpeed(s: PlaySpeed) { this.playSpeed = s; this.emit(); }
  toggleClip() { if (this.playing) return; this.gradClip = this.gradClip === null ? RNN_LIMITS.clipDefault : null; this.markDirty(); this.emit(); }
  togglePauseDead() { /* hidden for RNN presets (§13.6) */ }
  toggleOverlay() { this.backwardOverlayEnabled = !this.backwardOverlayEnabled; this.emit(); }
  dismissToast() { this.toast = null; this.emit(); }

  // ---------- Export / Import v2 (§15.6)
  exportJSON() {
    const m = this.model;
    return JSON.stringify({
      schemaVersion: '2.0', family: 'rnn', activePresetId: this.presetId, ...(this.presetId === 'custom' ? { modelName: this.customPreset?.modelName } : {}),
      vocab: this.vocab, classes: this.classNames, task: this.presetObj.task,
      model: { cell: m.cell, vocabSize: m.V, hidden: m.H, classes: m.K, ...(m.rnn ? { rnn: m.rnn } : {}), ...(m.lstm ? { lstm: m.lstm } : {}), Why: m.Why, by: m.by },
      dataset: { name: this.datasetName, samples: this.samples },
      lossFunction: 'cce', learningRate: this.learningRate, seed: this.seed, gradClipping: this.gradClip,
    }, null, 1);
  }
  importJSON(text: string, parse: (t: string, name: string) => { model?: RnnCustom; errors: string[] }): string | null {
    if (this.playing) return 'Pause first.';
    const r = parse(text, 'imported');
    if (!r.model) return r.errors.join(' ');
    let c = r.model;
    if (!c.samples.length) {
      // a model file without sequences keeps the current dataset when it fits
      if (c.model.V !== this.model.V || c.model.K !== this.model.K) return `This model expects ${c.model.V} tokens and ${c.model.K} classes but has no sequences of its own; the current dataset has ${this.model.V} and ${this.model.K}. Use Upload… to add matching sequences.`;
      c = { ...c, vocab: [...this.vocab], classes: [...this.classNames], samples: clone(this.samples), datasetName: this.datasetName, task: this.presetObj.task };
    }
    this.customPreset = c; this.loadPreset('custom'); return null;
  }
  /** v3.8: load an uploaded / edited RNN as the Custom preset. */
  loadCustom(c: RnnCustom) { if (this.playing) return; this.customPreset = c; this.loadPreset('custom'); }
  /** The current preset as the base for a Custom one. */
  asCustomBase(): RnnCustom { return this.presetId === 'custom' && this.customPreset ? this.customPreset : { ...this.presetObj, hadWeights: true, modelName: this.presetObj.name }; }
}
