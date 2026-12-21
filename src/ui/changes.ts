// v3.9.1: right after Update Weights, the main canvas shows which weights changed and by how much.
// Every number here is Δ = −η · gradient from the last update (the sim's lastUpdate record).
import type { AnySim } from './common.tsx';
import { Sim } from '../sim.ts';
import { CnnSim } from '../cnn/sim.ts';
import { RnnSim } from '../rnn/sim.ts';
import { TfSim } from '../tf/sim.ts';
import { paramTensors as rnnTensors } from '../rnn/engine.ts';

export interface Change { max: number; rms: number; n: number }
const flat = (v: unknown): number[] => Array.isArray(v) ? v.flatMap(flat) : typeof v === 'number' ? [v] : [];
const stats = (vals: number[]): Change => { let m = 0, s = 0; vals.forEach(v => { const a = Math.abs(v); if (a > m) m = a; s += v * v; }); return { max: m, rms: Math.sqrt(s / Math.max(1, vals.length)), n: vals.length }; };

/** True while the canvas should show the changes: the last action was an update and nothing has run since. */
export function justUpdated(s: AnySim): boolean {
  if (s.playing || s.state !== 'UPDATED') return false;
  const lu = s.lastUpdate as unknown;
  if (Array.isArray(lu)) return lu.some(r => r && (r as { stepCount: number }).stepCount === s.stepCount);
  return !!lu && (lu as { stepCount: number }).stepCount === s.stepCount;
}

/** MLP: Δw for every edge of dense layer l (rows = neurons of layer l+1, columns = inputs). */
export function mlpDelta(s: Sim, l: number): { dW: number[][]; prevW: number[][] } | null {
  const r = s.lastUpdate[l];
  return r && r.stepCount === s.stepCount ? { dW: r.deltaW, prevW: r.prevW } : null;
}
/** The largest |Δw| anywhere in the MLP (for scaling the highlight). */
export function mlpMaxDelta(s: Sim) { let m = 0; s.layers.forEach((_, l) => mlpDelta(s, l)?.dW.forEach(r => r.forEach(v => { m = Math.max(m, Math.abs(v)); }))); return m; }

/** Per canvas unit (view index → change of the weights that unit owns), for CNN, RNN and Transformer. */
export function unitChanges(s: AnySim): Map<number, Change> {
  const out = new Map<number, Change>();
  if (!justUpdated(s)) return out;
  if (s instanceof CnnSim) {
    s.lastUpdate.forEach((r, l) => { if (r && r.stepCount === s.stepCount) out.set(l, stats([...flat(r.dW), ...r.db].map(v => -r.learningRate * v))); });
  } else if (s instanceof RnnSim) {
    const r = s.lastUpdate!; out.set(-1, stats(rnnTensors(r.grads).flatMap(flat).map(v => -r.learningRate * v)));
  } else if (s instanceof TfSim) {
    const r = s.lastUpdate!, G = r.grads.params, eta = r.learningRate;
    const d = (...t: unknown[]) => stats(t.flatMap(flat).map(v => -eta * v));
    s.ops.forEach((op, k) => {
      const B = op.block >= 0 ? G.blocks[op.block] : null;
      const c = op.kind === 'embed' ? d(G.E, G.P) : op.kind === 'ln1' ? d(B!.ln1) : op.kind === 'ln2' ? d(B!.ln2) : op.kind === 'lnf' ? d(G.lnf)
        : op.kind === 'attn' ? d(B!.Wq, B!.bq, B!.Wk, B!.bk, B!.Wv, B!.bv, B!.Wo, B!.bo) : op.kind === 'mlp' ? d(B!.W1, B!.b1, B!.W2, B!.b2) : null;
      if (c) out.set(k, c);
    });
  }
  return out;
}
export const fmtD = (v: number) => v === 0 ? '0' : Math.abs(v) >= 0.001 ? v.toFixed(3) : v.toExponential(1);
