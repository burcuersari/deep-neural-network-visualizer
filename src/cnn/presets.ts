// CNN family presets (spec §12.5). Literal weights; verified by tests/cnn.ts.
import type { CnnOp, CnnSample, Map3 } from './engine.ts';
import digits from './digits_model.json' with { type: 'json' };

export type CnnPresetId = 'stripes_cnn' | 'digits_cnn';
export interface CnnPreset {
  id: CnnPresetId | 'cnn_benchmark'; name: string; whatToTry: string; trainable: boolean;
  learningRate: number; seed: number; convergenceLoss: number; pauseOnFirstDead: boolean;
  classes: string[]; ops: CnnOp[]; samples: CnnSample[]; datasetName: string;
  /** Scale registry (§11.3): fixed reference magnitudes per tensor role. */
  scale: { weight: number; activation: number; logit: number; gradient: number };
  note?: string;
}

const grid = (h: number, w: number, f: (r: number, c: number) => number): Map3 => [Array.from({ length: h }, (_, r) => Array.from({ length: w }, (_, c) => f(r, c)))];

// 16 samples: 8 horizontal bars (class 0) and 8 vertical bars (class 1) on a 6×6 canvas.
const STRIPES: CnnSample[] = [];
for (let i = 0; i < 6; i++) STRIPES.push({ x: grid(6, 6, r => r === i ? 1 : 0), y: 0 });
STRIPES.push({ x: grid(6, 6, (r, c) => r === 1 && c >= 1 && c <= 4 ? 1 : 0), y: 0 }, { x: grid(6, 6, (r, c) => r === 4 && c <= 3 ? 1 : 0), y: 0 });
for (let i = 0; i < 6; i++) STRIPES.push({ x: grid(6, 6, (_, c) => c === i ? 1 : 0), y: 1 });
STRIPES.push({ x: grid(6, 6, (r, c) => c === 1 && r >= 1 && r <= 4 ? 1 : 0), y: 1 }, { x: grid(6, 6, (r, c) => c === 4 && r <= 3 ? 1 : 0), y: 1 });

// stripes_cnn literal initial weights (seed 51, He/Xavier, rounded to 3 decimals).
// Gate (tests/cnn.ts): Full-Dataset cce < 0.05 at epoch 99 with η = 0.05 (N_max ≤ 3,000).
const STRIPES_OPS: CnnOp[] = [
  { kind: 'input', id: 'in', name: 'Input', shape: [1, 6, 6] },
  { kind: 'conv2d', id: 'conv1', name: 'Conv 1', inC: 1, filters: 2, k: 3, stride: 1, padding: 'valid', activation: 'relu',
    W: [[[[0.239, 0.117, 0.414], [0.255, -0.066, 0.364], [-0.22, 0.482, 1.03]]], [[[-0.241, 0.407, -0.053], [0.592, 0.354, 0.049], [0.186, -0.903, 0.209]]]], b: [0.1, 0.1] },
  { kind: 'maxpool2d', id: 'pool1', name: 'MaxPool', size: 2, stride: 2 },
  { kind: 'flatten', id: 'flat', name: 'Flatten' },
  { kind: 'dense', id: 'dense', name: 'Dense', inputDim: 8, outputDim: 2, activation: 'linear', softmax: true,
    W: [[0.135, -0.149, 0.545, -0.317, 0.237, 0.372, -0.587, -0.185], [0.177, -0.441, -0.075, 0.263, 0.217, -1.01, -0.049, -0.194]], b: [0, 0] },
];

// digits_cnn: trained offline (tools/train_digits_cnn.py, PyTorch float64), weights rounded to 4 decimals.
const D = digits as { conv: { W: number[][][][]; b: number[] }; dense: { W: number[][]; b: number[] }; heldOutAccuracy: number; gallery: { label: number; pixels: number[][] }[] };
export const DIGITS_GALLERY = D.gallery;
export const DIGITS_ACCURACY = D.heldOutAccuracy;
const DIGITS_OPS: CnnOp[] = [
  { kind: 'input', id: 'in', name: 'Input', shape: [1, 8, 8] },
  { kind: 'conv2d', id: 'conv1', name: 'Conv 1', inC: 1, filters: 4, k: 3, stride: 1, padding: 'valid', activation: 'relu', W: D.conv.W, b: D.conv.b },
  { kind: 'maxpool2d', id: 'pool1', name: 'MaxPool', size: 2, stride: 2 },
  { kind: 'flatten', id: 'flat', name: 'Flatten' },
  { kind: 'dense', id: 'dense', name: 'Dense', inputDim: 36, outputDim: 10, activation: 'linear', softmax: true, W: D.dense.W, b: D.dense.b },
];

export const CNN_PRESETS: Record<CnnPresetId, CnnPreset> = {
  stripes_cnn: {
    id: 'stripes_cnn', name: 'Stripes CNN', trainable: true,
    whatToTry: 'Press Play, then open Conv 1: each filter becomes a horizontal- or vertical-edge detector.',
    learningRate: 0.05, seed: 51, convergenceLoss: 0.05, pauseOnFirstDead: false,
    classes: ['horizontal bar', 'vertical bar'], ops: STRIPES_OPS, samples: STRIPES, datasetName: 'Stripes (16 images, 6×6)',
    scale: { weight: 2, activation: 3, logit: 5, gradient: 0.5 },
  },
  digits_cnn: {
    id: 'digits_cnn', name: 'Digits CNN (pretrained)', trainable: false,
    whatToTry: 'Draw a digit, then hover a feature-map pixel to see the patch that produced it.',
    learningRate: 0.05, seed: 1, convergenceLoss: 0.05, pauseOnFirstDead: false,
    classes: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'], ops: DIGITS_OPS,
    samples: D.gallery.map(g => ({ x: [g.pixels.map(r => r.map(v => v / 16))], y: g.label })), datasetName: 'Example gallery (20 held-out UCI digits)',
    scale: { weight: 1, activation: 3, logit: 10, gradient: 0.5 },
    note: `Pretrained and inference-only: weights were trained offline on the UCI handwritten digits (CC BY 4.0) and reach ${(D.heldOutAccuracy * 100).toFixed(1)} % on held-out images.`,
  },
};
export const CNN_PRESET_IDS: CnnPresetId[] = ['stripes_cnn', 'digits_cnn'];

/** ?devBenchmark=cnn16x16 — the largest CNN the Phase 3 limits allow (§12.1, §15.5). */
export function benchmarkPreset(): CnnPreset {
  const ops: CnnOp[] = [
    { kind: 'input', id: 'in', name: 'Input', shape: [1, 16, 16] },
    { kind: 'conv2d', id: 'conv1', name: 'Conv 1', inC: 1, filters: 8, k: 3, stride: 1, padding: 'same', activation: 'relu', W: [], b: [] },
    { kind: 'maxpool2d', id: 'pool1', name: 'MaxPool', size: 2, stride: 2 },
    { kind: 'conv2d', id: 'conv2', name: 'Conv 2', inC: 8, filters: 8, k: 3, stride: 1, padding: 'same', activation: 'relu', W: [], b: [] },
    { kind: 'conv2d', id: 'conv3', name: 'Conv 3', inC: 8, filters: 8, k: 3, stride: 1, padding: 'same', activation: 'relu', W: [], b: [] },
    { kind: 'flatten', id: 'flat', name: 'Flatten' },
    { kind: 'dense', id: 'dense1', name: 'Dense 1', inputDim: 512, outputDim: 16, activation: 'relu', softmax: false, W: [], b: [] },
    { kind: 'dense', id: 'dense2', name: 'Dense 2', inputDim: 16, outputDim: 2, activation: 'linear', softmax: true, W: [], b: [] },
  ];
  const samples: CnnSample[] = Array.from({ length: 16 }, (_, i) => ({ x: grid(16, 16, (r, c) => (i % 2 ? (c + i) % 4 === 0 : (r + i) % 4 === 0) ? 1 : 0), y: i % 2 }));
  return { id: 'cnn_benchmark', name: 'Dev benchmark 16×16', trainable: true, whatToTry: 'Dev benchmark: the largest CNN allowed (3 conv layers, 8 filters, 16×16 input).', learningRate: 0.01, seed: 1, convergenceLoss: 0.05, pauseOnFirstDead: false, classes: ['horizontal', 'vertical'], ops, samples, datasetName: 'Benchmark stripes 16×16', scale: { weight: 1, activation: 3, logit: 5, gradient: 0.5 } };
}
