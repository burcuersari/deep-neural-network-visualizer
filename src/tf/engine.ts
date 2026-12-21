// Transformer family engine (Phase 5a, §14): a tiny decoder-only (GPT-style) Transformer. Token + learned positional
// embeddings, N pre-LN blocks (LN → causal multi-head self-attention → (+) → LN → MLP with GELU → (+)), final LN,
// tied unembedding, softmax and the mean next-token cce over the scored positions. Full backward pass. Framework-free; float64.
import { mulberry32, gaussian } from '../engine.ts';

export interface LNParams { g: number[]; b: number[] }
/** Matrices are stored [in][out]: y = x W + b (the convention of the equations, X[T×d] · W[d×d']). */
export interface TfBlock {
  ln1: LNParams;
  Wq: number[][]; bq: number[]; Wk: number[][]; bk: number[]; Wv: number[][]; bv: number[];
  Wo: number[][]; bo: number[];
  ln2: LNParams;
  W1: number[][]; b1: number[]; W2: number[][]; b2: number[];
}
export interface TfModel {
  V: number; d: number; heads: number; dff: number; Tmax: number;
  E: number[][];   // token embedding [V][d], also the (tied) unembedding
  P: number[][];   // positional embedding [Tmax][d]
  blocks: TfBlock[];
  lnf: LNParams;
}
export interface SeqSample { x: number[]; y: number[]; mask: boolean[] }

export type OpKind = 'embed' | 'ln1' | 'attn' | 'add1' | 'ln2' | 'mlp' | 'add2' | 'lnf' | 'out';
export interface TfOp { kind: OpKind; block: number; name: string }
/** Execution order: op 0 is the embedding (the input), the last op is the output (logits → softmax). */
export function tfOps(m: Pick<TfModel, 'blocks'>): TfOp[] {
  const ops: TfOp[] = [{ kind: 'embed', block: -1, name: 'Embedding' }];
  const nb = m.blocks.length;
  m.blocks.forEach((_, b) => {
    const B = nb > 1 ? `B${b + 1} ` : '';
    ops.push({ kind: 'ln1', block: b, name: `${B}LayerNorm 1` }, { kind: 'attn', block: b, name: `${B}Attention` }, { kind: 'add1', block: b, name: `${B}Add (+)` },
      { kind: 'ln2', block: b, name: `${B}LayerNorm 2` }, { kind: 'mlp', block: b, name: `${B}MLP` }, { kind: 'add2', block: b, name: `${B}Add (+)` });
  });
  ops.push({ kind: 'lnf', block: -1, name: 'Final LayerNorm' }, { kind: 'out', block: -1, name: 'Output · Softmax' });
  return ops;
}

export interface LNCache { mu: number[]; v: number[]; xhat: number[][] }
export interface AttnCache { Q: number[][]; K: number[][]; V: number[][]; S: number[][][]; A: number[][][]; O: number[][] }
export interface MlpCache { hpre: number[][]; hact: number[][] }
/** One entry per op: out is the op's output [T][d] (the output op: logits [T][V]); extra detail per kind. */
export interface OpCache { out: number[][]; ln?: LNCache; attn?: AttnCache; mlp?: MlpCache; p?: number[][]; tok?: number[][]; pos?: number[][] }
export interface TfCache { T: number; ops: OpCache[] }

export interface TfGrads {
  /** parameter gradients, same shape as the model */
  params: TfModel;
  /** dOut[k] = ∂L/∂(output of op k) */
  dOut: number[][][];
  /** attention detail per block: dA, dS per head, dQ, dK, dV */
  attn: { dA: number[][][]; dS: number[][][]; dQ: number[][]; dK: number[][]; dV: number[][]; dO: number[][] }[];
  mlp: { dhpre: number[][]; dhact: number[][] }[];
}

export const EPS = 1e-5;
const zeros = (n: number) => new Array(n).fill(0);
const zeros2 = (r: number, c: number) => Array.from({ length: r }, () => zeros(c));
export const GELU_C = Math.sqrt(2 / Math.PI);
export const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
export const dgelu = (x: number) => { const u = GELU_C * (x + 0.044715 * x * x * x), t = Math.tanh(u); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GELU_C * (1 + 3 * 0.044715 * x * x); };
export function softmax(z: number[]) { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
export const cceFromLogits = (z: number[], y: number) => { const m = Math.max(...z); return -(z[y] - m) + Math.log(z.reduce((s, v) => s + Math.exp(v - m), 0)); };
/** X[T][n] · W[n][m] + b[m] */
export const linear = (X: number[][], W: number[][], b: number[]) => X.map(x => b.map((bb, j) => { let s = bb; for (let i = 0; i < x.length; i++) s += x[i] * W[i][j]; return s; }));
export function layerNorm(X: number[][], p: LNParams): { y: number[][]; c: LNCache } {
  const mu: number[] = [], v: number[] = [], xhat: number[][] = [];
  const y = X.map(x => {
    const m = x.reduce((a, b) => a + b, 0) / x.length;
    const va = x.reduce((a, b) => a + (b - m) * (b - m), 0) / x.length;
    const s = Math.sqrt(va + EPS), xh = x.map(q => (q - m) / s);
    mu.push(m); v.push(va); xhat.push(xh);
    return xh.map((q, j) => p.g[j] * q + p.b[j]);
  });
  return { y, c: { mu, v, xhat } };
}
const addM = (A: number[][], B: number[][]) => A.map((r, i) => r.map((v, j) => v + B[i][j]));

export function paramCount(m: Pick<TfModel, 'V' | 'd' | 'dff' | 'Tmax' | 'blocks'> | { V: number; d: number; dff: number; Tmax: number; nBlocks: number }) {
  const nb = 'blocks' in m ? m.blocks.length : m.nBlocks, d = m.d;
  const block = 2 * d + 3 * (d * d + d) + (d * d + d) + 2 * d + (d * m.dff + m.dff) + (m.dff * d + d);
  return m.V * d + m.Tmax * d + nb * block + 2 * d;
}
export const scoredCount = (s: SeqSample) => s.mask.filter(Boolean).length;

export function tfForward(m: TfModel, x: number[]): TfCache {
  const T = x.length, d = m.d, H = m.heads, dh = d / H;
  const ops: OpCache[] = [];
  const tok = x.map(k => [...m.E[k]]), pos = x.map((_, t) => [...m.P[t]]);
  let X = addM(tok, pos);
  ops.push({ out: X, tok, pos });
  for (const B of m.blocks) {
    const l1 = layerNorm(X, B.ln1); ops.push({ out: l1.y, ln: l1.c });
    const Q = linear(l1.y, B.Wq, B.bq), K = linear(l1.y, B.Wk, B.bk), Vv = linear(l1.y, B.Wv, B.bv);
    const S: number[][][] = [], A: number[][][] = [], O = zeros2(T, d);
    for (let h = 0; h < H; h++) {
      const o = h * dh;
      const Sh = Q.map((q, i) => K.map((k, j) => { if (j > i) return -Infinity; let s = 0; for (let c = 0; c < dh; c++) s += q[o + c] * k[o + c]; return s / Math.sqrt(dh); }));
      const Ah = Sh.map(row => softmax(row));
      for (let i = 0; i < T; i++) for (let c = 0; c < dh; c++) { let s = 0; for (let j = 0; j <= i; j++) s += Ah[i][j] * Vv[j][o + c]; O[i][o + c] = s; }
      S.push(Sh); A.push(Ah);
    }
    const Y = linear(O, B.Wo, B.bo);
    ops.push({ out: Y, attn: { Q, K, V: Vv, S, A, O } });
    X = addM(X, Y); ops.push({ out: X });
    const l2 = layerNorm(X, B.ln2); ops.push({ out: l2.y, ln: l2.c });
    const hpre = linear(l2.y, B.W1, B.b1), hact = hpre.map(r => r.map(gelu));
    const M = linear(hact, B.W2, B.b2);
    ops.push({ out: M, mlp: { hpre, hact } });
    X = addM(X, M); ops.push({ out: X });
  }
  const lf = layerNorm(X, m.lnf); ops.push({ out: lf.y, ln: lf.c });
  const logits = lf.y.map(f => m.E.map(e => e.reduce((s, w, j) => s + w * f[j], 0)));
  ops.push({ out: logits, p: logits.map(softmax) });
  return { T, ops };
}
export const probs = (c: TfCache) => c.ops[c.ops.length - 1].p!;

/** Mean cce over the scored positions. */
export function seqLoss(c: TfCache, s: SeqSample) {
  const n = scoredCount(s); if (!n) return 0;
  const lg = c.ops[c.ops.length - 1].out;
  let L = 0; s.mask.forEach((on, t) => { if (on) L += cceFromLogits(lg[t], s.y[t]); });
  return L / n;
}

/** Same structure as v with every number replaced by f(number, path-free). */
const mapNum = <T,>(v: T, f: (x: number) => number): T => (Array.isArray(v) ? v.map(x => mapNum(x, f)) : v !== null && typeof v === 'object' ? Object.fromEntries(Object.entries(v as object).map(([k, x]) => [k, mapNum(x, f)])) : typeof v === 'number' ? f(v) : v) as T;
const zeroLike = (m: TfModel): TfModel => { const z = mapNum(m, () => 0); return { ...z, V: m.V, d: m.d, heads: m.heads, dff: m.dff, Tmax: m.Tmax }; };
function lnBack(dy: number[][], c: LNCache, p: LNParams, dp: LNParams): number[][] {
  return dy.map((r, t) => {
    const xh = c.xhat[t], s = Math.sqrt(c.v[t] + EPS), n = r.length;
    const dxh = r.map((v, j) => { dp.g[j] += v * xh[j]; dp.b[j] += v; return v * p.g[j]; });
    const m1 = dxh.reduce((a, b) => a + b, 0) / n, m2 = dxh.reduce((a, b, j) => a + b * xh[j], 0) / n;
    return dxh.map((v, j) => (v - m1 - xh[j] * m2) / s);
  });
}
/** dY through y = x W + b: accumulates dW, db and returns dX. */
function linBack(dY: number[][], X: number[][], W: number[][], dW: number[][], db: number[]): number[][] {
  const n = W.length, mOut = W[0].length;
  return dY.map((dy, t) => {
    const x = X[t];
    for (let j = 0; j < mOut; j++) { db[j] += dy[j]; for (let i = 0; i < n; i++) dW[i][j] += x[i] * dy[j]; }
    return Array.from({ length: n }, (_, i) => { let s = 0; for (let j = 0; j < mOut; j++) s += W[i][j] * dy[j]; return s; });
  });
}

export function tfBackward(m: TfModel, c: TfCache, s: SeqSample, x: number[]): TfGrads {
  const T = c.T, d = m.d, H = m.heads, dh = d / H, nOps = c.ops.length, n = Math.max(1, scoredCount(s));
  const gp = zeroLike(m);
  const dOut: number[][][] = new Array(nOps);
  const attnG: TfGrads['attn'] = [], mlpG: TfGrads['mlp'] = [];
  // output: logits = F E^T
  const out = c.ops[nOps - 1], lf = c.ops[nOps - 2];
  const dlog = out.p!.map((p, t) => s.mask[t] ? p.map((v, k) => (v - (k === s.y[t] ? 1 : 0)) / n) : zeros(m.V));
  dOut[nOps - 1] = dlog;
  const dF = dlog.map(r => Array.from({ length: d }, (_, j) => r.reduce((a, g, k) => a + g * m.E[k][j], 0)));
  dlog.forEach((r, t) => r.forEach((g, k) => { if (g) for (let j = 0; j < d; j++) gp.E[k][j] += g * lf.out[t][j]; }));
  dOut[nOps - 2] = dF;
  // residual stream entering the final LN = output of the last add (or the embedding)
  let k = nOps - 3;
  let dX = lnBack(dF, lf.ln!, m.lnf, gp.lnf);
  for (let b = m.blocks.length - 1; b >= 0; b--) {
    const B = m.blocks[b], G = gp.blocks[b];
    // ops of block b: k-5 ln1, k-4 attn, k-3 add1, k-2 ln2, k-1 mlp, k add2
    const iLn1 = k - 5, iAttn = k - 4, iAdd1 = k - 3, iLn2 = k - 2, iMlp = k - 1, iAdd2 = k;
    dOut[iAdd2] = dX;
    // X2 = X1 + M: the gradient goes to both the skip and the MLP branch
    const dM = dX; dOut[iMlp] = dM;
    const mc = c.ops[iMlp].mlp!;
    const dhact = linBack(dM, mc.hact, B.W2, G.W2, G.b2);
    const dhpre = dhact.map((r, t) => r.map((v, j) => v * dgelu(mc.hpre[t][j])));
    mlpG[b] = { dhpre, dhact };
    const dA2 = linBack(dhpre, c.ops[iLn2].out, B.W1, G.W1, G.b1);
    dOut[iLn2] = dA2;
    const dX1 = addM(dX, lnBack(dA2, c.ops[iLn2].ln!, B.ln2, G.ln2));
    dOut[iAdd1] = dX1;
    // X1 = X + Y
    const dY = dX1; dOut[iAttn] = dY;
    const ac = c.ops[iAttn].attn!;
    const dO = linBack(dY, ac.O, B.Wo, G.Wo, G.bo);
    const dQ = zeros2(T, d), dK = zeros2(T, d), dV = zeros2(T, d);
    const dAall: number[][][] = [], dSall: number[][][] = [];
    for (let h = 0; h < H; h++) {
      const o = h * dh, A = ac.A[h];
      const dA = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => { if (j > i) return 0; let s2 = 0; for (let q = 0; q < dh; q++) s2 += dO[i][o + q] * ac.V[j][o + q]; return s2; }));
      for (let j = 0; j < T; j++) for (let q = 0; q < dh; q++) { let s2 = 0; for (let i = j; i < T; i++) s2 += A[i][j] * dO[i][o + q]; dV[j][o + q] = s2; }
      const dS = A.map((row, i) => { const rs = row.reduce((a, v, j) => a + v * dA[i][j], 0); return row.map((v, j) => j > i ? 0 : v * (dA[i][j] - rs)); });
      const sc = 1 / Math.sqrt(dh);
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) { const g = dS[i][j] * sc; if (!g) continue; for (let q = 0; q < dh; q++) { dQ[i][o + q] += g * ac.K[j][o + q]; dK[j][o + q] += g * ac.Q[i][o + q]; } }
      dAall.push(dA); dSall.push(dS);
    }
    attnG[b] = { dA: dAall, dS: dSall, dQ, dK, dV, dO };
    const A1 = c.ops[iLn1].out;
    const dA1 = addM(addM(linBack(dQ, A1, B.Wq, G.Wq, G.bq), linBack(dK, A1, B.Wk, G.Wk, G.bk)), linBack(dV, A1, B.Wv, G.Wv, G.bv));
    dOut[iLn1] = dA1;
    dX = addM(dX1, lnBack(dA1, c.ops[iLn1].ln!, B.ln1, G.ln1));
    k = iLn1 - 1;
  }
  dOut[0] = dX;
  // embeddings: sparse scatter-add, only rows of tokens present in the sequence (and positions 0..T-1)
  dX.forEach((r, t) => r.forEach((g, j) => { gp.E[x[t]][j] += g; gp.P[t][j] += g; }));
  return { params: gp, dOut, attn: attnG, mlp: mlpG };
}

/** Every parameter tensor of a model-shaped object, flattened to rows (for norms / finiteness / updates). */
export function paramTensors(m: TfModel): number[][][] {
  const ln = (p: LNParams) => [p.g, p.b];
  return [m.E, m.P, ...m.blocks.flatMap(B => [ln(B.ln1), B.Wq, [B.bq], B.Wk, [B.bk], B.Wv, [B.bv], B.Wo, [B.bo], ln(B.ln2), B.W1, [B.b1], B.W2, [B.b2]]), ln(m.lnf)];
}
export function tfApplyUpdate(m: TfModel, g: TfModel, eta: number): TfModel {
  const out: TfModel = mapNum(m, x => x);
  out.V = m.V; out.d = m.d; out.heads = m.heads; out.dff = m.dff; out.Tmax = m.Tmax;
  const A = paramTensors(out), G = paramTensors(g);
  A.forEach((M, a) => M.forEach((r, i) => { const gr = G[a][i]; for (let j = 0; j < r.length; j++) r[j] -= eta * gr[j]; }));
  return out;
}
export const gradNorm = (g: TfModel) => Math.sqrt(paramTensors(g).reduce((s, M) => s + M.reduce((a, r) => a + r.reduce((b, v) => b + v * v, 0), 0), 0));

export interface TfEval { loss: number; correct: number; scored: number; lastCorrect: number; gradRms: number[]; dead: number[][] }
/** Full-dataset metrics: loss, top-1 accuracy over scored positions and at the final position, RMS of ∂L/∂(op output), MLP units that never fire. */
export function tfEvaluate(m: TfModel, samples: SeqSample[]): TfEval {
  let L = 0, correct = 0, scored = 0, lastCorrect = 0;
  const nOps = tfOps(m).length, ss = zeros(nOps), cnt = zeros(nOps);
  const live = m.blocks.map(() => new Array(m.dff).fill(false));
  for (const s of samples) {
    const c = tfForward(m, s.x); L += seqLoss(c, s);
    const P = probs(c);
    P.forEach((p, t) => { const top = p.indexOf(Math.max(...p)); if (s.mask[t]) { scored++; if (top === s.y[t]) correct++; } if (t === P.length - 1 && top === s.y[t]) lastCorrect++; });
    let bi = 0; c.ops.forEach(o => { if (o.mlp) { const b = bi++; o.mlp.hpre.forEach(r => r.forEach((v, j) => { if (v > -3) live[b][j] = true; })); } });
    const g = tfBackward(m, c, s, s.x);
    g.dOut.forEach((M, k) => { ss[k] += M.reduce((a, r) => a + r.reduce((b, v) => b + v * v, 0), 0); cnt[k] += M.length * (M[0]?.length ?? 0); });
  }
  return { loss: L / samples.length, correct, scored, lastCorrect, gradRms: ss.map((v, k) => cnt[k] ? Math.sqrt(v / cnt[k]) : 0), dead: live.map(r => r.map((v, j) => v ? -1 : j).filter(j => j >= 0)) };
}

export interface TfSpec { V: number; d: number; heads: number; dff: number; Tmax: number; nBlocks: number }
/** Seeded init: N(0, 0.02²)-style GPT-2 init scaled up for the tiny model (std 1/√d for matrices), biases 0, LN γ = 1, β = 0. */
export function tfInit(spec: TfSpec, seed: number, std = 0, emb = 0.3): TfModel {
  const rng = mulberry32(seed), gs = gaussian(rng);
  const s0 = std || 1 / Math.sqrt(spec.d);
  const mat = (r: number, c: number, sd: number) => Array.from({ length: r }, () => Array.from({ length: c }, () => gs() * sd));
  const ln = (): LNParams => ({ g: new Array(spec.d).fill(1), b: zeros(spec.d) });
  const { d, dff } = spec;
  return {
    V: spec.V, d, heads: spec.heads, dff, Tmax: spec.Tmax,
    E: mat(spec.V, d, emb), P: mat(spec.Tmax, d, emb),
    blocks: Array.from({ length: spec.nBlocks }, () => ({
      ln1: ln(), Wq: mat(d, d, s0), bq: zeros(d), Wk: mat(d, d, s0), bk: zeros(d), Wv: mat(d, d, s0), bv: zeros(d), Wo: mat(d, d, s0 / Math.sqrt(2 * spec.nBlocks)), bo: zeros(d),
      ln2: ln(), W1: mat(d, dff, s0), b1: zeros(dff), W2: mat(dff, d, 1 / Math.sqrt(dff) / Math.sqrt(2 * spec.nBlocks)), b2: zeros(d),
    })),
    lnf: ln(),
  };
}
