// v3.8 §22.8: train layer by layer. Next runs the forward pass one layer at a time (each Next computes the next
// layer and opens it), then the loss, then the backward pass one layer at a time from the last layer back to the
// first, then the weight update. Back undoes the last of these moves. RNNs walk timesteps instead of layers.
// The engines compute a whole pass at once; the walk keeps the full result and shows the sim a copy in which the
// layers that have not been reached yet are missing, so every view shows them as not computed.
import type { AnySim } from './common.tsx';
import { Sim } from '../sim.ts';
import { CnnSim } from '../cnn/sim.ts';
import { RnnSim } from '../rnn/sim.ts';
import { TfSim } from '../tf/sim.ts';

type Phase = 'fwd' | 'bwd';
interface Walk { phase: Phase; k: number; full: unknown; masked: unknown }
const walks = new WeakMap<object, Walk>();

// ---------- family adapters: units are MLP dense layers, CNN ops 1…n−1, RNN timesteps
const sparse = <T,>(src: T[], keep: (i: number) => boolean): T[] => { const out = new Array<T>(src.length); src.forEach((v, i) => { if (keep(i)) out[i] = v; }); return out; };
function units(s: AnySim): { first: number; last: number } {
  if (s instanceof CnnSim) return { first: 1, last: s.ops.length - 1 };
  if (s instanceof RnnSim) return { first: 0, last: s.T - 1 };
  if (s instanceof TfSim) return { first: 1, last: s.ops.length - 1 };
  return { first: 0, last: (s as Sim).layers.length - 1 };
}
export function unitName(s: AnySim, u: number): string {
  if (s instanceof CnnSim) return s.ops[u]?.name ?? `layer ${u}`;
  if (s instanceof RnnSim) return `t = ${u + 1}`;
  if (s instanceof TfSim) return s.ops[u]?.name ?? `op ${u}`;
  return u === (s as Sim).layers.length - 1 ? `Layer ${u + 1} (output)` : `Layer ${u + 1}`;
}
/** the index the App opens for unit u (MLP views count the input as Layer 0) */
export const viewOf = (s: AnySim, u: number) => s instanceof Sim ? u + 1 : u;
const unitOfView = (s: AnySim, k: number) => s instanceof Sim ? k - 1 : k;
function maskFwd(s: AnySim, full: any, k: number): any {
  if (s instanceof CnnSim) return { ...full, a: sparse(full.a, i => i <= k), z: sparse(full.z, i => i <= k), arg: sparse(full.arg, i => i <= k), p: k >= s.ops.length - 1 ? full.p : undefined };
  if (s instanceof RnnSim) return { ...full, steps: sparse(full.steps, i => i <= k) };
  if (s instanceof TfSim) return { ...full, ops: sparse(full.ops, i => i <= k) };
  return { aPrev: sparse(full.aPrev, i => i <= k), z: sparse(full.z, i => i <= k), a: sparse(full.a, i => i <= k) };
}
function maskBwd(s: AnySim, full: any, k: number): any {
  const keep = (i: number) => i >= k;
  if (s instanceof CnnSim) return { ...full, da: sparse(full.da, keep), delta: sparse(full.delta, keep), dW: sparse(full.dW, keep), db: sparse(full.db, keep) };
  if (s instanceof TfSim) return { ...full, dOut: sparse(full.dOut, keep) };
  if (s instanceof RnnSim) { const g = { ...full }; for (const f of ['dy', 'dh', 'dz', 'dc', 'dzg']) if (Array.isArray(full[f])) g[f] = sparse(full[f], keep); return g; }
  const g = { ...full }; for (const f of ['da', 'dz', 'dW', 'db', 'daPrev']) g[f] = sparse(full[f], keep); return g;
}

// ---------- walk state
function active(s: AnySim): Walk | null {
  const w = walks.get(s);
  if (!w) return null;
  const cur = w.phase === 'fwd' ? s.cache : s.grads;
  if (cur !== w.masked) { walks.delete(s); return null; }
  return w;
}
export function walkInfo(s: AnySim) { const w = active(s); return w ? { phase: w.phase, k: w.k } : null; }
/** For views: is the forward value of view index k computed yet? (Always true outside a walk.) */
export function fwdShown(s: AnySim, k: number) { const w = active(s); return !w || w.phase !== 'fwd' || unitOfView(s, k) <= w.k; }
export function bwdShown(s: AnySim, k: number) { const w = active(s); return !w || w.phase !== 'bwd' || unitOfView(s, k) >= w.k; }
/** cache / grads as a view of layer k may use them during a walk */
export const vc = <S extends AnySim>(s: S, k: number): S['cache'] => fwdShown(s, k) ? s.cache : null;
export const vg = <S extends AnySim>(s: S, k: number): S['grads'] => bwdShown(s, k) ? s.grads : null;
function setMask(s: AnySim, w: Walk) {
  const { first, last } = units(s);
  const done = w.phase === 'fwd' ? w.k >= last : w.k <= first;
  const m = done ? w.full : w.phase === 'fwd' ? maskFwd(s, w.full, w.k) : maskBwd(s, w.full, w.k);
  if (w.phase === 'fwd') (s as any).cache = m; else (s as any).grads = m;
  if (done) walks.delete(s); else { w.masked = m; walks.set(s, w); }
}
/** Show the whole pass at once (before Play, the step buttons, or anything that needs the full result). */
export function finishWalk(s: AnySim) {
  const w = active(s); if (!w) return;
  if (w.phase === 'fwd') (s as any).cache = w.full; else (s as any).grads = w.full;
  walks.delete(s);
}

// ---------- Back history (a snapshot before every move; any other change to the network clears it)
type Snap = { data: Record<string, unknown>; walk: Walk | null; after: string };
const MAX = 60;
const hist = new WeakMap<object, Snap[]>();
const SKIP = new Set(['subs', 'version', 'playSpeed', 'backwardOverlayEnabled', 'scrubT', 'focusT', 'head', 'sampling', 'sampled']);
const sig = (o: Record<string, unknown>, w: Walk | null) => JSON.stringify([o.presetId, o.state, o.stepCount, o.epoch, o.activeSampleIndex, o.learningRate, o.sampleLoss, o.customPreset ? 1 : 0, w ? [w.phase, w.k] : null]);
const live = (s: AnySim) => s as unknown as Record<string, unknown>;
function capture(s: AnySim): Snap {
  const data: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(s)) if (!SKIP.has(k) && typeof v !== 'function') data[k] = v;
  const w = active(s);
  const c = structuredClone({ data, walk: w });
  return { data: c.data, walk: c.walk, after: '' };
}
function record(s: AnySim, before: Snap) {
  let h = hist.get(s) ?? [];
  if (h.length && h[h.length - 1].after !== sig(before.data, before.walk)) h = [];
  before.after = sig(live(s), active(s));
  h.push(before); if (h.length > MAX) h.shift();
  hist.set(s, h);
}
export function canBack(s: AnySim) { const h = hist.get(s); return !s.playing && !!h?.length && h[h.length - 1].after === sig(live(s), active(s)); }
/** Undo the last move; returns the view index to show (or null for the full network). */
export function back(s: AnySim): number | null | undefined {
  if (!canBack(s)) return undefined;
  const snap = hist.get(s)!.pop()!;
  const { data, walk } = structuredClone({ data: snap.data, walk: snap.walk });
  Object.assign(s, data);
  walks.delete(s);
  if (walk) { walk.masked = walk.phase === 'fwd' ? s.cache : s.grads; walks.set(s, walk); }
  s.emit();
  return walk ? viewOf(s, walk.k) : undefined;
}

// ---------- Next: move the current layer one layer forward (computing it); at the output, train on the sample and start the next one
export type Move = { kind: 'layer' | 'forward' | 'sample'; label: string } | null;
export function nextMove(s: AnySim): Move {
  if (s.playing || s.state === 'DIVERGED') return null;
  const w = active(s), { first } = units(s);
  if (w && w.phase === 'fwd') return { kind: 'layer', label: unitName(s, w.k + 1) };
  if (s.state === 'IDLE' || s.state === 'UPDATED') return { kind: 'forward', label: unitName(s, first) };
  if ((s as { trainable?: boolean }).trainable === false) return null;
  return { kind: 'sample', label: 'next sample' };
}
/** Make the next move. The view never changes: the main canvas frames the current layer. */
export function next(s: AnySim) {
  const mv = nextMove(s); if (!mv) return;
  const before = capture(s), { first, last } = units(s);
  const w = active(s);
  if (mv.kind === 'layer' && w) { w.k += 1; setMask(s, w); s.emit(); }
  else if (mv.kind === 'forward') {
    s.forwardBtn();
    if (s.cache && s.state !== 'DIVERGED') { if (last > first) setMask(s, { phase: 'fwd', k: first, full: s.cache, masked: null }); s.emit(); }
  } else {
    // the output layer is done: score it, backpropagate and update, then the next sample starts at the input
    finishWalk(s);
    if (s.state === 'FORWARDED') s.lossBtn();
    if (s.state === 'LOSS_COMPUTED') s.backwardBtn();
    if (s.state === 'BACKWARDED') s.updateBtn();
  }
  record(s, before);
}
/** The four step buttons: finish any walk, run the whole phase, and remember it for Back. */
export function stepPhase(s: AnySim, phase: 'forward' | 'loss' | 'backward' | 'update') {
  finishWalk(s);
  const before = capture(s);
  if (phase === 'forward') s.forwardBtn(); else if (phase === 'loss') s.lossBtn(); else if (phase === 'backward') s.backwardBtn(); else s.updateBtn();
  record(s, before);
}

export const ROLE_COLOR = { input: '#56B4E9', hidden: '#E69F00', output: '#CC79A7' } as const;
/** The current layer (view index) in By layer mode, for the frame on the main canvas. */
export function stage(s: AnySim): { view: number; color: string; text: string } | null {
  if (s.playing || s.playSpeed !== 'layer') return null;
  const w = active(s), { first, last } = units(s);
  const rnn = s instanceof RnnSim;
  const role = (u: number) => u < first ? 'input' : u >= last && !rnn ? 'output' : 'hidden';
  const mk = (u: number) => { const r = role(u); return { view: viewOf(s, u), color: ROLE_COLOR[r], text: r === 'input' ? 'Current layer: input · press Next to calculate the next layer' : `Current ${rnn ? 'timestep' : r === 'output' ? 'layer: output' : 'layer'} · click it to see the calculation` }; };
  if (w && w.phase === 'fwd') return mk(w.k);
  if (s.state === 'IDLE' || s.state === 'UPDATED') return rnn ? null : mk(first - 1);
  return mk(last);
}
