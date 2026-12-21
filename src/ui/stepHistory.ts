// Back / Next through training one phase at a time (Forward → Loss → Backward → Update Weights).
// Next runs the next phase; Back restores the state from before the last phase taken with Next or the step buttons.
import type { AnySim } from './common.tsx';

type Snap = { data: Record<string, unknown>; after: string };
const MAX = 40;
const hist = new WeakMap<object, Snap[]>();
const SKIP = new Set(['subs', 'version', 'playSpeed', 'backwardOverlayEnabled', 'scrubT']);
// own fields only (no getters), so a captured snapshot and the live sim give the same signature
const sig = (s: AnySim) => { const o = s as unknown as Record<string, unknown>; return JSON.stringify([o.presetId, o.state, o.stepCount, o.epoch, o.activeSampleIndex, o.learningRate, o.sampleLoss, o.customPreset ? 1 : 0]); };
function capture(s: AnySim) {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(s)) if (!SKIP.has(k) && typeof v !== 'function') out[k] = v;
  return structuredClone(out);
}
export const PHASE: Record<string, string> = { IDLE: 'Forward', UPDATED: 'Forward', FORWARDED: 'Loss', LOSS_COMPUTED: 'Backward', BACKWARDED: 'Update Weights' };
const PREV: Record<string, string> = { FORWARDED: 'Forward', LOSS_COMPUTED: 'Loss', BACKWARDED: 'Backward', UPDATED: 'Update Weights' };
/** Run one phase (any of the four step buttons goes through here so Back can undo it). */
export function step(s: AnySim, phase: 'forward' | 'loss' | 'backward' | 'update') {
  const before = capture(s), st = s.state, n = s.stepCount;
  if (phase === 'forward') s.forwardBtn(); else if (phase === 'loss') s.lossBtn(); else if (phase === 'backward') s.backwardBtn(); else s.updateBtn();
  if (s.state === st && s.stepCount === n && phase !== 'forward') return;
  let h = hist.get(s) ?? [];
  // something else changed the network since the last recorded step (preset, reset, upload, play…): start a fresh history
  if (h.length && h[h.length - 1].after !== sigOf(before)) h = [];
  h.push({ data: before, after: sig(s) }); if (h.length > MAX) h.shift();
  hist.set(s, h);
}
const sigOf = (d: Record<string, unknown>) => sig(d as unknown as AnySim);
export function nextPhase(s: AnySim): 'forward' | 'loss' | 'backward' | 'update' | null {
  if (s.playing || s.state === 'DIVERGED') return null;
  if (s.state === 'IDLE' || s.state === 'UPDATED') return 'forward';
  if (s.state === 'FORWARDED') return (s as { trainable?: boolean }).trainable === false ? null : 'loss';
  if (s.state === 'LOSS_COMPUTED') return 'backward';
  if (s.state === 'BACKWARDED') return 'update';
  return null;
}
export function canBack(s: AnySim) { const h = hist.get(s); return !s.playing && !!h?.length && h[h.length - 1].after === sig(s); }
export const backLabel = (s: AnySim) => PREV[s.state] ?? '';
export function back(s: AnySim) {
  if (!canBack(s)) return;
  const h = hist.get(s)!, snap = h.pop()!;
  Object.assign(s, structuredClone(snap.data));
  s.emit();
}
