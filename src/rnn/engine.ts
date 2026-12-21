// RNN family engine (Phase 4, §13): vanilla RNN (tanh) and LSTM, one recurrent layer, one-hot token input,
// Dense + Softmax head per timestep, cce over the lossMask positions, full BPTT. Framework-free; float64.
import { mulberry32, gaussian } from '../engine.ts';

export type CellType = 'rnn' | 'lstm';
export const GATES = ['f', 'i', 'g', 'o'] as const;
export type Gate = typeof GATES[number];
/** One affine map over [x_t; h_{t-1}]: Wx [H][V] (one column per token), Wh [H][H], b [H]. */
export interface Affine { Wx: number[][]; Wh: number[][]; b: number[] }
export interface RnnModel {
  cell: CellType; V: number; H: number; K: number;
  /** vanilla: the single affine map; LSTM: one per gate */
  rnn?: Affine; lstm?: Record<Gate, Affine>;
  Why: number[][]; by: number[];
}
/** A sample is one sequence: token ids x_t, targets y_t (class ids) and which targets are scored. */
export interface SeqSample { x: number[]; y: number[]; mask: boolean[] }

export interface StepCache {
  z: number[];            // vanilla pre-activation (LSTM: candidate pre-activation z_g)
  h: number[];            // h_t
  c?: number[];           // LSTM cell state c_t
  gates?: Record<Gate, number[]>;  // LSTM post-activation gates
  zg?: Record<Gate, number[]>;     // LSTM pre-activations
  logits: number[]; p: number[];
}
export interface RnnCache { T: number; h0: number[]; c0: number[]; steps: StepCache[] }
export interface RnnGrads {
  dWhy: number[][]; dby: number[];
  rnn?: Affine; lstm?: Record<Gate, Affine>;
  dy: number[][];     // δ^y_t = (p_t − 1_y)/|mask| (0 when not scored)
  dh: number[][];     // δ^h_t = ∂L/∂h_t (total, incl. the path from t+1)
  dz: number[][];     // vanilla δ^z_t; LSTM: candidate-gate δ^z_{g,t}
  dc?: number[][];    // LSTM δ^c_t
  dzg?: Record<Gate, number[]>[]; // LSTM per-step gate pre-activation deltas
  clipScale: number;  // 1 when no clipping was applied
}

const zeros = (n: number) => new Array(n).fill(0);
const zeros2 = (r: number, c: number) => Array.from({ length: r }, () => zeros(c));
export const sigmoid = (v: number) => v >= 0 ? 1 / (1 + Math.exp(-v)) : Math.exp(v) / (1 + Math.exp(v));
export function softmax(z: number[]) { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
export const cceFromLogits = (z: number[], y: number) => { const m = Math.max(...z); return -(z[y] - m) + Math.log(z.reduce((s, v) => s + Math.exp(v - m), 0)); };
/** W x + b where x is one-hot token k: column k of W plus b, then + Wh h. */
const affine = (A: Affine, tok: number, h: number[]) => A.b.map((b, j) => b + A.Wx[j][tok] + A.Wh[j].reduce((s, w, m) => s + w * h[m], 0));

export function paramCount(m: Pick<RnnModel, 'cell' | 'V' | 'H' | 'K'>) {
  const cell = m.H * (m.V + m.H + 1);
  return (m.cell === 'lstm' ? 4 * cell : cell) + m.K * (m.H + 1);
}
export const scoredCount = (s: SeqSample) => s.mask.filter(Boolean).length;

export function rnnForward(m: RnnModel, x: number[]): RnnCache {
  const H = m.H, h0 = zeros(H), c0 = zeros(H);
  let h = h0, c = c0;
  const steps: StepCache[] = [];
  for (const tok of x) {
    let st: StepCache;
    if (m.cell === 'rnn') {
      const z = affine(m.rnn!, tok, h); const hn = z.map(Math.tanh);
      st = { z, h: hn, logits: [], p: [] }; h = hn;
    } else {
      const L = m.lstm!;
      const zg = { f: affine(L.f, tok, h), i: affine(L.i, tok, h), g: affine(L.g, tok, h), o: affine(L.o, tok, h) };
      const gates = { f: zg.f.map(sigmoid), i: zg.i.map(sigmoid), g: zg.g.map(Math.tanh), o: zg.o.map(sigmoid) };
      const cn = gates.f.map((f, j) => f * c[j] + gates.i[j] * gates.g[j]);
      const hn = cn.map((v, j) => gates.o[j] * Math.tanh(v));
      st = { z: zg.g, h: hn, c: cn, gates, zg, logits: [], p: [] }; h = hn; c = cn;
    }
    st.logits = m.by.map((b, k) => b + m.Why[k].reduce((s, w, j) => s + w * h[j], 0));
    st.p = softmax(st.logits);
    steps.push(st);
  }
  return { T: x.length, h0, c0, steps };
}

/** Mean cce over the scored positions (§15.2). */
export function seqLoss(cache: RnnCache, s: SeqSample) {
  const n = scoredCount(s); if (!n) return 0;
  let L = 0; cache.steps.forEach((st, t) => { if (s.mask[t]) L += cceFromLogits(st.logits, s.y[t]); });
  return L / n;
}

const emptyAffine = (H: number, V: number): Affine => ({ Wx: zeros2(H, V), Wh: zeros2(H, H), b: zeros(H) });
/** Full BPTT (no truncation). Optional global-norm clipping (threshold, default off) is applied to the parameter gradients. */
export function rnnBackward(m: RnnModel, cache: RnnCache, s: SeqSample, x: number[], clip: number | null = null): RnnGrads {
  const { H, V, K } = m, T = cache.T, n = Math.max(1, scoredCount(s));
  const g: RnnGrads = { dWhy: zeros2(K, H), dby: zeros(K), dy: [], dh: [], dz: [], clipScale: 1 };
  if (m.cell === 'rnn') g.rnn = emptyAffine(H, V); else { g.lstm = { f: emptyAffine(H, V), i: emptyAffine(H, V), g: emptyAffine(H, V), o: emptyAffine(H, V) }; g.dc = []; g.dzg = []; }
  const hPrev = (t: number) => t === 0 ? cache.h0 : cache.steps[t - 1].h;
  const cPrev = (t: number) => t === 0 ? cache.c0 : cache.steps[t - 1].c!;
  let dhNext = zeros(H), dcNext = zeros(H);
  const acc = (A: Affine, dz: number[], tok: number, hp: number[]) => {
    for (let j = 0; j < H; j++) { A.Wx[j][tok] += dz[j]; A.b[j] += dz[j]; for (let q = 0; q < H; q++) A.Wh[j][q] += dz[j] * hp[q]; }
  };
  const back = (A: Affine, dz: number[]) => Array.from({ length: H }, (_, q) => dz.reduce((sum, d, j) => sum + A.Wh[j][q] * d, 0));
  for (let t = T - 1; t >= 0; t--) {
    const st = cache.steps[t], tok = x[t];
    const dy = s.mask[t] ? st.p.map((p, k) => (p - (k === s.y[t] ? 1 : 0)) / n) : zeros(K);
    g.dy[t] = dy;
    for (let k = 0; k < K; k++) { g.dby[k] += dy[k]; for (let j = 0; j < H; j++) g.dWhy[k][j] += dy[k] * st.h[j]; }
    const dh = Array.from({ length: H }, (_, j) => m.Why.reduce((sum, row, k) => sum + row[j] * dy[k], 0) + dhNext[j]);
    g.dh[t] = dh;
    if (m.cell === 'rnn') {
      const dz = dh.map((d, j) => d * (1 - st.h[j] * st.h[j]));
      g.dz[t] = dz; acc(g.rnn!, dz, tok, hPrev(t)); dhNext = back(m.rnn!, dz);
    } else {
      const G = st.gates!, c = st.c!, cp = cPrev(t);
      const tc = c.map(Math.tanh);
      const dc = dh.map((d, j) => d * G.o[j] * (1 - tc[j] * tc[j]) + dcNext[j]);
      const dzg: Record<Gate, number[]> = {
        f: dc.map((d, j) => d * cp[j] * G.f[j] * (1 - G.f[j])),
        i: dc.map((d, j) => d * G.g[j] * G.i[j] * (1 - G.i[j])),
        g: dc.map((d, j) => d * G.i[j] * (1 - G.g[j] * G.g[j])),
        o: dh.map((d, j) => d * tc[j] * G.o[j] * (1 - G.o[j])),
      };
      g.dc![t] = dc; g.dzg![t] = dzg; g.dz[t] = dzg.g;
      const hp = hPrev(t);
      for (const q of GATES) acc(g.lstm![q], dzg[q], tok, hp);
      const parts = GATES.map(q => back(m.lstm![q], dzg[q]));
      dhNext = Array.from({ length: H }, (_, j) => parts.reduce((sum, p) => sum + p[j], 0));
      dcNext = dc.map((d, j) => d * G.f[j]);
    }
  }
  if (clip !== null && clip > 0) {
    const norm = Math.sqrt(paramTensors(g).reduce((s2, t) => s2 + t.flat().reduce((a, v) => a + v * v, 0), 0));
    if (norm > clip) { g.clipScale = clip / norm; scaleGrads(g, g.clipScale); }
  }
  return g;
}
/** Every parameter-gradient tensor of g (for norms / finiteness). */
export function paramTensors(g: Pick<RnnGrads, 'dWhy' | 'dby' | 'rnn' | 'lstm'>): number[][][] {
  const aff = (A: Affine) => [A.Wx, A.Wh, [A.b]];
  return [g.dWhy, [g.dby], ...(g.rnn ? aff(g.rnn) : []), ...(g.lstm ? GATES.flatMap(q => aff(g.lstm![q])) : [])];
}
function scaleGrads(g: RnnGrads, s: number) {
  const sc = (M: number[][]) => M.forEach(r => r.forEach((_, j) => { r[j] *= s; }));
  paramTensors(g).forEach(sc);
}

const step = (W: number[][], dW: number[][], eta: number) => W.map((r, i) => r.map((w, j) => w - eta * dW[i][j]));
const stepAff = (A: Affine, d: Affine, eta: number): Affine => ({ Wx: step(A.Wx, d.Wx, eta), Wh: step(A.Wh, d.Wh, eta), b: A.b.map((b, j) => b - eta * d.b[j]) });
export function rnnApplyUpdate(m: RnnModel, g: RnnGrads, eta: number): RnnModel {
  return {
    ...m, Why: step(m.Why, g.dWhy, eta), by: m.by.map((b, k) => b - eta * g.dby[k]),
    ...(m.rnn ? { rnn: stepAff(m.rnn, g.rnn!, eta) } : {}),
    ...(m.lstm ? { lstm: Object.fromEntries(GATES.map(q => [q, stepAff(m.lstm![q], g.lstm![q], eta)])) as Record<Gate, Affine> } : {}),
  };
}

export interface RnnEval { loss: number; correct: number; scored: number; gradRms: number[]; saturated: boolean[] }
/** Full-dataset metrics on the evalSet (§13.4, §15.3): loss, accuracy over scored positions, RMS(δ^h_t) per t, saturated units. */
export function rnnEvaluate(m: RnnModel, samples: SeqSample[]): RnnEval {
  let L = 0, correct = 0, scored = 0;
  const Tm = Math.max(...samples.map(s => s.x.length));
  const ss = zeros(Tm), cnt = zeros(Tm);
  const sat = new Array(m.H).fill(true);
  for (const s of samples) {
    const c = rnnForward(m, s.x); L += seqLoss(c, s);
    c.steps.forEach((st, t) => {
      if (s.mask[t]) { scored++; if (st.p.indexOf(Math.max(...st.p)) === s.y[t]) correct++; }
      st.z.forEach((z, j) => { const th = Math.tanh(z); if (1 - th * th >= 0.01) sat[j] = false; });
    });
    const g = rnnBackward(m, c, s, s.x);
    g.dh.forEach((d, t) => { ss[t] += d.reduce((a, v) => a + v * v, 0); cnt[t] += d.length; });
  }
  return { loss: L / samples.length, correct, scored, gradRms: ss.map((v, t) => cnt[t] ? Math.sqrt(v / cnt[t]) : 0), saturated: sat };
}

/** Seeded init (§13): Xavier-uniform-like normal for every matrix, biases 0, LSTM forget-gate bias 1.0. */
export function rnnInit(spec: Pick<RnnModel, 'cell' | 'V' | 'H' | 'K'>, seed: number, recurrentScale = 1): RnnModel {
  const rng = mulberry32(seed), gs = gaussian(rng);
  const { V, H, K } = spec;
  const mat = (r: number, c: number, std: number) => Array.from({ length: r }, () => Array.from({ length: c }, () => gs() * std));
  const aff = (bias = 0): Affine => ({ Wx: mat(H, V, Math.sqrt(1 / V)), Wh: mat(H, H, recurrentScale * Math.sqrt(1 / H)), b: new Array(H).fill(bias) });
  const base = { ...spec, Why: mat(K, H, Math.sqrt(2 / (H + K))), by: zeros(K) };
  return spec.cell === 'rnn' ? { ...base, rnn: aff() } : { ...base, lstm: { f: aff(1), i: aff(), g: aff(), o: aff() } };
}
