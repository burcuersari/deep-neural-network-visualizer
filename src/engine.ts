// Pure MLP engine (no DOM). Spec §5, §6, §7. float64 throughout.
export type ActivationType = 'relu' | 'leaky_relu' | 'sigmoid' | 'tanh' | 'linear';
export type LossType = 'mse' | 'bce';
export type InitType = 'auto' | 'he' | 'xavier' | 'uniform';
export type BiasInitType = 'auto' | number;

export interface DenseLayer {
  id: string;
  name: string;
  kind: 'hidden' | 'output';
  inputDim: number;
  outputDim: number;
  activation: ActivationType;
  initialization: InitType;
  biasInit: BiasInitType;
  weights: number[][];
  biases: number[];
}
export interface DataSample { x: number[]; y: number[] }

export interface Cache { aPrev: number[][]; z: number[][]; a: number[][] } // index by dense layer i (0-based) ; a[i] = output of dense i
export interface Grads { da: number[][]; dz: number[][]; dW: number[][][]; db: number[][]; daPrev: number[][] }

export const act = (f: ActivationType, z: number): number => {
  switch (f) {
    case 'relu': return z > 0 ? z : 0;
    case 'leaky_relu': return z > 0 ? z : 0.01 * z;
    case 'sigmoid': return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    case 'tanh': return Math.tanh(z);
    default: return z;
  }
};
// derivative convention: relu'(0)=0, leaky'(0)=0.01
export const dact = (f: ActivationType, z: number): number => {
  switch (f) {
    case 'relu': return z > 0 ? 1 : 0;
    case 'leaky_relu': return z > 0 ? 1 : 0.01;
    case 'sigmoid': { const s = act('sigmoid', z); return s * (1 - s); }
    case 'tanh': { const t = Math.tanh(z); return 1 - t * t; }
    default: return 1;
  }
};

export function forward(layers: DenseLayer[], x: number[]): Cache {
  const aPrev: number[][] = [], z: number[][] = [], a: number[][] = [];
  let cur = x;
  for (const L of layers) {
    aPrev.push(cur);
    const zi = L.weights.map((row, i) => row.reduce((s, w, j) => s + w * cur[j], 0) + L.biases[i]);
    const ai = zi.map(v => act(L.activation, v));
    z.push(zi); a.push(ai); cur = ai;
  }
  return { aPrev, z, a };
}

const BCE_EPS = 1e-7;
export function loss(type: LossType, out: number[], y: number[]): number {
  const K = out.length;
  if (type === 'mse') return out.reduce((s, v, k) => s + (v - y[k]) ** 2, 0) / (2 * K);
  return -out.reduce((s, v, k) => {
    const c = Math.min(Math.max(v, BCE_EPS), 1 - BCE_EPS); // log-only clipping
    return s + y[k] * Math.log(c) + (1 - y[k]) * Math.log(1 - c);
  }, 0) / K;
}
/** dL/da^(L) (analytical, unclipped). */
export function dLoss(type: LossType, out: number[], y: number[]): number[] {
  const K = out.length;
  if (type === 'mse') return out.map((v, k) => (v - y[k]) / K);
  return out.map((v, k) => (v - y[k]) / (K * v * (1 - v)));
}

export function backward(layers: DenseLayer[], c: Cache, y: number[], lossType: LossType): Grads {
  const n = layers.length;
  const da: number[][] = new Array(n), dz: number[][] = new Array(n), dW: number[][][] = new Array(n), db: number[][] = new Array(n), daPrev: number[][] = new Array(n);
  const out = c.a[n - 1];
  da[n - 1] = dLoss(lossType, out, y);
  for (let l = n - 1; l >= 0; l--) {
    const L = layers[l];
    if (l === n - 1 && lossType === 'bce' && L.activation === 'sigmoid') {
      // simplified (and numerically safe) sigmoid+BCE delta: (a - y)/K
      dz[l] = out.map((v, k) => (v - y[k]) / out.length);
    } else {
      dz[l] = da[l].map((g, i) => g * dact(L.activation, c.z[l][i]));
    }
    dW[l] = dz[l].map(d => c.aPrev[l].map(ap => d * ap));
    db[l] = dz[l].slice();
    daPrev[l] = c.aPrev[l].map((_, j) => L.weights.reduce((s, row, i) => s + row[j] * dz[l][i], 0));
    if (l > 0) da[l - 1] = daPrev[l];
  }
  return { da, dz, dW, db, daPrev };
}

export function applyUpdate(layers: DenseLayer[], g: Grads, eta: number): DenseLayer[] {
  return layers.map((L, l) => ({
    ...L,
    weights: L.weights.map((row, i) => row.map((w, j) => w - eta * g.dW[l][i][j])),
    biases: L.biases.map((b, i) => b - eta * g.db[l][i]),
  }));
}

export interface DatasetEval { loss: number; dead: boolean[][]; saturated: boolean[][]; gradRms: number[]; zAll: number[][][] }
/** Pure, side-effect-free forward+backward over all samples (§4). */
export function evaluate(layers: DenseLayer[], samples: DataSample[], lossType: LossType): DatasetEval {
  let total = 0;
  const dead = layers.map(L => L.biases.map(() => L.activation === 'relu'));
  const satCount = layers.map(L => L.biases.map(() => 0));
  const sq = layers.map(() => 0);
  const zAll = layers.map(() => [] as number[][]);
  for (const s of samples) {
    const c = forward(layers, s.x);
    total += loss(lossType, c.a[c.a.length - 1], s.y);
    const g = backward(layers, c, s.y, lossType);
    layers.forEach((L, l) => {
      zAll[l].push(c.z[l]);
      c.z[l].forEach((zv, i) => {
        if (zv > 0) dead[l][i] = false;
        if ((L.activation === 'sigmoid' || L.activation === 'tanh') && Math.abs(dact(L.activation, zv)) < 0.01) satCount[l][i]++;
      });
      sq[l] += g.dz[l].reduce((a, v) => a + v * v, 0);
    });
  }
  const N = samples.length;
  return {
    loss: total / N,
    dead,
    saturated: satCount.map(r => r.map(c => c === N)),
    gradRms: layers.map((L, l) => Math.sqrt(sq[l] / (N * L.outputDim))),
    zAll,
  };
}

// ---- deterministic PRNG & init (§6.2)
export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gaussian(rng: () => number) {
  let cached: number | null = null;
  return () => {
    if (cached !== null) { const v = cached; cached = null; return v; }
    const u1 = 1 - rng(), u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    cached = r * Math.sin(2 * Math.PI * u2);
    return r * Math.cos(2 * Math.PI * u2);
  };
}
export const resolveInit = (L: Pick<DenseLayer, 'initialization' | 'activation'>): Exclude<InitType, 'auto'> =>
  L.initialization !== 'auto' ? L.initialization : (L.activation === 'relu' || L.activation === 'leaky_relu') ? 'he' : 'xavier';
export const resolveBias = (L: Pick<DenseLayer, 'biasInit' | 'activation'>): number =>
  L.biasInit !== 'auto' ? L.biasInit : (L.activation === 'relu' || L.activation === 'leaky_relu') ? 0.1 : 0;

export function initLayers(layers: DenseLayer[], seed: number): DenseLayer[] {
  const rng = mulberry32(seed), g = gaussian(rng);
  return layers.map(L => {
    const kind = resolveInit(L);
    const nin = L.inputDim, nout = L.outputDim;
    const std = kind === 'he' ? Math.sqrt(2 / nin) : Math.sqrt(2 / (nin + nout));
    const weights = Array.from({ length: nout }, () => Array.from({ length: nin }, () => kind === 'uniform' ? rng() - 0.5 : g() * std));
    return { ...L, weights, biases: Array(nout).fill(resolveBias(L)) };
  });
}

export const isFiniteDeep = (v: unknown): boolean =>
  Array.isArray(v) ? v.every(isFiniteDeep) : typeof v === 'number' ? Number.isFinite(v) : true;

export function sanitizeSvgNum(v: number, fallback: number, min: number, max: number) {
  if (!Number.isFinite(v)) return fallback;
  return Math.min(max, Math.max(min, v));
}
