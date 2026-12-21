// CNN family engine (spec §12, §15.2). Pure, float64, no DOM.
// "Convolution" is cross-correlation (no kernel flip), as in PyTorch.
import { act, dact, mulberry32, gaussian } from '../engine.ts';
import type { ActivationType } from '../engine.ts';

export type Map3 = number[][][]; // [C][H][W]
export type Padding = 'valid' | 'same';

export interface InputOp { kind: 'input'; id: string; name: string; shape: [number, number, number] }
export interface ConvOp {
  kind: 'conv2d'; id: string; name: string; inC: number; filters: number; k: number; stride: number; padding: Padding;
  activation: ActivationType; W: number[][][][] /* [F][C][K][K] */; b: number[];
}
export interface PoolOp { kind: 'maxpool2d' | 'avgpool2d'; id: string; name: string; size: number; stride: number }
export interface FlattenOp { kind: 'flatten'; id: string; name: string }
/** Dense; the last dense op is linear and is followed by Softmax (p = softmax(z)). */
export interface DenseOp { kind: 'dense'; id: string; name: string; inputDim: number; outputDim: number; activation: ActivationType; W: number[][]; b: number[]; softmax: boolean }
export type CnnOp = InputOp | ConvOp | PoolOp | FlattenOp | DenseOp;

export const padOf = (op: Pick<ConvOp, 'padding' | 'k'>) => op.padding === 'same' ? Math.floor((op.k - 1) / 2) : 0;
export const convOut = (h: number, k: number, p: number, s: number) => Math.floor((h + 2 * p - k) / s) + 1;

/** Output shapes for each op: [C,H,W] for maps, [n] for vectors. */
export function shapes(ops: CnnOp[]): number[][] {
  const out: number[][] = [];
  let cur: number[] = [];
  for (const op of ops) {
    if (op.kind === 'input') cur = [...op.shape];
    else if (op.kind === 'conv2d') { const p = padOf(op); cur = [op.filters, convOut(cur[1], op.k, p, op.stride), convOut(cur[2], op.k, p, op.stride)]; }
    else if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') cur = [cur[0], convOut(cur[1], op.size, 0, op.stride), convOut(cur[2], op.size, 0, op.stride)];
    else if (op.kind === 'flatten') cur = [cur[0] * cur[1] * cur[2]];
    else if (op.kind === 'dense') cur = [op.outputDim];
    out.push(cur);
  }
  return out;
}
export const paramCount = (ops: CnnOp[]) => ops.reduce((s, op) =>
  s + (op.kind === 'conv2d' ? op.filters * op.inC * op.k * op.k + op.filters : op.kind === 'dense' ? op.inputDim * op.outputDim + op.outputDim : 0), 0);
export const opParams = (op: CnnOp) => paramCount([op]);

export type Val = Map3 | number[];
export interface CnnCache {
  /** a[l]: output of op l (post-activation; for the softmax dense op this is z). a[0] is the image. */
  a: Val[];
  /** z[l]: pre-activation for conv / dense ops. */
  z: (Val | null)[];
  /** argmax (flat h*W+w within the input channel) for max-pool ops: [C][Ho][Wo]. */
  arg: (number[][][] | null)[];
  p: number[];
}
export interface CnnGrads {
  /** da[l] = dL/da(l) (for the softmax op: dL/dz(L)). */
  da: (Val | null)[];
  /** delta[l] = dL/dz(l) for conv and dense ops. */
  delta: (Val | null)[];
  dW: (number[][][][] | number[][] | null)[];
  db: (number[] | null)[];
}

const zeros3 = (c: number, h: number, w: number): Map3 => Array.from({ length: c }, () => Array.from({ length: h }, () => new Array(w).fill(0)));
export const is3 = (v: Val): v is Map3 => Array.isArray(v[0]);

export function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map(v => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
/** cce from logits via log-softmax (no clipping). y = class index. */
export function cceFromLogits(z: number[], y: number) {
  const m = Math.max(...z);
  const lse = m + Math.log(z.reduce((s, v) => s + Math.exp(v - m), 0));
  return lse - z[y];
}

export function convForward(op: ConvOp, x: Map3): { z: Map3; a: Map3 } {
  const P = padOf(op), S = op.stride, K = op.k, H = x[0].length, Wd = x[0][0].length;
  const Ho = convOut(H, K, P, S), Wo = convOut(Wd, K, P, S);
  const z = zeros3(op.filters, Ho, Wo), a = zeros3(op.filters, Ho, Wo);
  for (let f = 0; f < op.filters; f++) for (let r = 0; r < Ho; r++) for (let c = 0; c < Wo; c++) {
    let s = op.b[f];
    for (let k = 0; k < op.inC; k++) for (let u = 0; u < K; u++) {
      const rr = r * S + u - P; if (rr < 0 || rr >= H) continue;
      for (let v = 0; v < K; v++) { const cc = c * S + v - P; if (cc < 0 || cc >= Wd) continue; s += op.W[f][k][u][v] * x[k][rr][cc]; }
    }
    z[f][r][c] = s; a[f][r][c] = act(op.activation, s);
  }
  return { z, a };
}
export function poolForward(op: PoolOp, x: Map3): { a: Map3; arg: number[][][] | null } {
  const C = x.length, H = x[0].length, Wd = x[0][0].length, Sz = op.size, S = op.stride;
  const Ho = convOut(H, Sz, 0, S), Wo = convOut(Wd, Sz, 0, S);
  const a = zeros3(C, Ho, Wo);
  const arg = op.kind === 'maxpool2d' ? zeros3(C, Ho, Wo) : null;
  for (let k = 0; k < C; k++) for (let r = 0; r < Ho; r++) for (let c = 0; c < Wo; c++) {
    if (arg) {
      // ties resolve to the first index in row-major order (strict >)
      let best = -Infinity, bi = 0;
      for (let u = 0; u < Sz; u++) for (let v = 0; v < Sz; v++) { const val = x[k][r * S + u][c * S + v]; if (val > best) { best = val; bi = (r * S + u) * Wd + (c * S + v); } }
      a[k][r][c] = best; arg[k][r][c] = bi;
    } else {
      let s = 0; for (let u = 0; u < Sz; u++) for (let v = 0; v < Sz; v++) s += x[k][r * S + u][c * S + v];
      a[k][r][c] = s / (Sz * Sz);
    }
  }
  return { a, arg };
}
export const flatten = (x: Map3): number[] => x.flatMap(ch => ch.flatMap(row => row)); // channel-major, row-major within a channel
export const unflatten = (v: number[], C: number, H: number, W: number): Map3 => Array.from({ length: C }, (_, k) => Array.from({ length: H }, (_, r) => v.slice(k * H * W + r * W, k * H * W + r * W + W)));

export function cnnForward(ops: CnnOp[], img: Map3): CnnCache {
  const a: Val[] = [img], z: (Val | null)[] = [null], arg: (number[][][] | null)[] = [null];
  let cur: Val = img;
  for (let l = 1; l < ops.length; l++) {
    const op = ops[l];
    if (op.kind === 'conv2d') { const r = convForward(op, cur as Map3); z.push(r.z); a.push(r.a); arg.push(null); cur = r.a; }
    else if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') { const r = poolForward(op, cur as Map3); z.push(null); a.push(r.a); arg.push(r.arg); cur = r.a; }
    else if (op.kind === 'flatten') { cur = flatten(cur as Map3); z.push(null); a.push(cur); arg.push(null); }
    else if (op.kind === 'dense') {
      const x = cur as number[];
      const zz = op.W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], op.b[i]));
      const aa = op.softmax ? zz : zz.map(v => act(op.activation, v));
      z.push(zz); a.push(aa); arg.push(null); cur = aa;
    }
  }
  return { a, z, arg, p: softmax(cur as number[]) };
}

export function cnnBackward(ops: CnnOp[], c: CnnCache, y: number): CnnGrads {
  const n = ops.length;
  const da: (Val | null)[] = new Array(n).fill(null), delta: (Val | null)[] = new Array(n).fill(null);
  const dW: (number[][][][] | number[][] | null)[] = new Array(n).fill(null), db: (number[] | null)[] = new Array(n).fill(null);
  // softmax + cce (T = 1): dL/dz(L) = p - 1_y
  let g: Val = c.p.map((v, k) => v - (k === y ? 1 : 0));
  for (let l = n - 1; l >= 1; l--) {
    const op = ops[l], prev = c.a[l - 1];
    da[l] = g;
    if (op.kind === 'dense') {
      const zz = c.z[l] as number[], gv = g as number[];
      const d = op.softmax ? gv.slice() : gv.map((v, i) => v * dact(op.activation, zz[i]));
      const x = prev as number[];
      delta[l] = d; dW[l] = d.map(di => x.map(xj => di * xj)); db[l] = d.slice();
      g = x.map((_, j) => op.W.reduce((s, row, i) => s + row[j] * d[i], 0));
    } else if (op.kind === 'flatten') {
      const pm = prev as Map3; g = unflatten(g as number[], pm.length, pm[0].length, pm[0][0].length);
    } else if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') {
      const pm = prev as Map3, gm = g as Map3, C = pm.length, H = pm[0].length, Wd = pm[0][0].length;
      const out = zeros3(C, H, Wd), Sz = op.size, S = op.stride;
      for (let k = 0; k < C; k++) for (let r = 0; r < gm[k].length; r++) for (let cc = 0; cc < gm[k][0].length; cc++) {
        if (op.kind === 'maxpool2d') { const idx = c.arg[l]![k][r][cc]; out[k][Math.floor(idx / Wd)][idx % Wd] += gm[k][r][cc]; }
        else for (let u = 0; u < Sz; u++) for (let v = 0; v < Sz; v++) out[k][r * S + u][cc * S + v] += gm[k][r][cc] / (Sz * Sz);
      }
      g = out;
    } else if (op.kind === 'conv2d') {
      const zm = c.z[l] as Map3, gm = g as Map3, x = prev as Map3;
      const d = gm.map((ch, f) => ch.map((row, r) => row.map((v, cc) => v * dact(op.activation, zm[f][r][cc]))));
      const P = padOf(op), S = op.stride, K = op.k, H = x[0].length, Wd = x[0][0].length;
      const gW = op.W.map(Wf => Wf.map(ch => ch.map(row => row.map(() => 0))));
      const gb = op.b.map(() => 0);
      const gx = zeros3(op.inC, H, Wd);
      for (let f = 0; f < op.filters; f++) for (let r = 0; r < d[f].length; r++) for (let cc = 0; cc < d[f][0].length; cc++) {
        const dv = d[f][r][cc]; gb[f] += dv; if (dv === 0) continue;
        for (let k = 0; k < op.inC; k++) for (let u = 0; u < K; u++) {
          const rr = r * S + u - P; if (rr < 0 || rr >= H) continue;
          for (let v = 0; v < K; v++) {
            const c2 = cc * S + v - P; if (c2 < 0 || c2 >= Wd) continue;
            gW[f][k][u][v] += dv * x[k][rr][c2];
            gx[k][rr][c2] += dv * op.W[f][k][u][v];
          }
        }
      }
      delta[l] = d; dW[l] = gW; db[l] = gb; g = gx;
    }
  }
  da[0] = g;
  return { da, delta, dW, db };
}

export function cnnApplyUpdate(ops: CnnOp[], g: CnnGrads, eta: number): CnnOp[] {
  return ops.map((op, l) => {
    if (op.kind === 'conv2d') { const gw = g.dW[l] as number[][][][]; return { ...op, W: op.W.map((Wf, f) => Wf.map((ch, k) => ch.map((row, u) => row.map((w, v) => w - eta * gw[f][k][u][v])))), b: op.b.map((b, f) => b - eta * g.db[l]![f]) }; }
    if (op.kind === 'dense') { const gw = g.dW[l] as number[][]; return { ...op, W: op.W.map((row, i) => row.map((w, j) => w - eta * gw[i][j])), b: op.b.map((b, i) => b - eta * g.db[l]![i]) }; }
    return op;
  });
}

export interface CnnSample { x: Map3; y: number }
export interface CnnEval { loss: number; dead: boolean[][]; gradRms: number[]; correct: number }
/** Side-effect-free pass over the evalSet: loss, dead filters (§12.4), RMS(δ) per op. */
export function cnnEvaluate(ops: CnnOp[], samples: CnnSample[]): CnnEval {
  let total = 0, correct = 0;
  const dead = ops.map(op => op.kind === 'conv2d' ? op.b.map(() => op.activation === 'relu') : op.kind === 'dense' && !op.softmax ? op.b.map(() => op.activation === 'relu') : []);
  const sq = ops.map(() => 0), cnt = ops.map(() => 0);
  for (const s of samples) {
    const c = cnnForward(ops, s.x);
    const zL = c.a[c.a.length - 1] as number[];
    total += cceFromLogits(zL, s.y);
    if (c.p.indexOf(Math.max(...c.p)) === s.y) correct++;
    const g = cnnBackward(ops, c, s.y);
    ops.forEach((op, l) => {
      if (op.kind === 'conv2d') (c.a[l] as Map3).forEach((ch, f) => { if (ch.some(row => row.some(v => v > 0))) dead[l][f] = false; });
      if (op.kind === 'dense' && !op.softmax) (c.a[l] as number[]).forEach((v, i) => { if (v > 0) dead[l][i] = false; });
      const d = g.delta[l] ?? g.da[l];
      if (d) { const flat = (is3(d) ? (d as Map3).flat(2) : d as number[]); sq[l] += flat.reduce((a, v) => a + v * v, 0); cnt[l] += flat.length; }
    });
  }
  return { loss: total / samples.length, dead, gradRms: sq.map((v, l) => cnt[l] ? Math.sqrt(v / cnt[l]) : 0), correct };
}

/** Seeded He / Xavier init for conv + dense ops (used by Reset Weights off-preset and the benchmark). */
export function cnnInit(ops: CnnOp[], seed: number): CnnOp[] {
  const rng = mulberry32(seed), g = gaussian(rng);
  return ops.map(op => {
    if (op.kind === 'conv2d') {
      const fanIn = op.inC * op.k * op.k, std = Math.sqrt(2 / fanIn);
      return { ...op, W: Array.from({ length: op.filters }, () => Array.from({ length: op.inC }, () => Array.from({ length: op.k }, () => Array.from({ length: op.k }, () => g() * std)))), b: new Array(op.filters).fill(op.activation === 'relu' ? 0.1 : 0) };
    }
    if (op.kind === 'dense') {
      const std = op.softmax || op.activation !== 'relu' ? Math.sqrt(2 / (op.inputDim + op.outputDim)) : Math.sqrt(2 / op.inputDim);
      return { ...op, W: Array.from({ length: op.outputDim }, () => Array.from({ length: op.inputDim }, () => g() * std)), b: new Array(op.outputDim).fill(0) };
    }
    return op;
  });
}

/** im2col: patch matrix [Ho*Wo][C*K*K] for a conv op on x (zero padding). */
export function im2col(op: ConvOp, x: Map3): number[][] {
  const P = padOf(op), S = op.stride, K = op.k, H = x[0].length, Wd = x[0][0].length;
  const Ho = convOut(H, K, P, S), Wo = convOut(Wd, K, P, S), rows: number[][] = [];
  for (let r = 0; r < Ho; r++) for (let c = 0; c < Wo; c++) {
    const row: number[] = [];
    for (let k = 0; k < op.inC; k++) for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) {
      const rr = r * S + u - P, cc = c * S + v - P;
      row.push(rr < 0 || rr >= H || cc < 0 || cc >= Wd ? 0 : x[k][rr][cc]);
    }
    rows.push(row);
  }
  return rows;
}
