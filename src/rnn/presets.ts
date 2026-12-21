// RNN family presets (§13.5). Literal weights from src/rnn/preset_weights.json (tools/gen_rnn_presets.ts); gates in tests/rnn.ts.
import type { RnnModel, SeqSample } from './engine.ts';
import { rnnInit } from './engine.ts';
import { cycleLm, memoryEcho } from './data.ts';
import W from './preset_weights.json' with { type: 'json' };

export type RnnPresetId = 'rnn_cycle' | 'rnn_vanishing_demo' | 'lstm_memory';
export interface RnnPreset {
  id: RnnPresetId | 'rnn_benchmark'; name: string; whatToTry: string; trainable: true;
  learningRate: number; seed: number; convergenceLoss: number;
  model: RnnModel; vocab: string[]; classes: string[]; samples: SeqSample[]; datasetName: string; task: 'next_token' | 'seq_to_one';
  /** Scale registry (§11.3) */
  scale: { weight: number; activation: number; logit: number; gradient: number };
  note?: string;
}

const cyc = cycleLm(), echo = memoryEcho();
export const RNN_PRESETS: Record<RnnPresetId, RnnPreset> = {
  rnn_cycle: {
    id: 'rnn_cycle', name: 'RNN Cycle', trainable: true, learningRate: 0.2, seed: 2, convergenceLoss: 0.05,
    whatToTry: 'Press Play, then step through timesteps with ← / → and watch the same weights get reused.',
    model: W.rnn_cycle as RnnModel, vocab: cyc.vocab, classes: cyc.classes, samples: cyc.samples, datasetName: cyc.name, task: cyc.task,
    scale: { weight: 1.5, activation: 1, logit: 5, gradient: 0.2 },
  },
  rnn_vanishing_demo: {
    id: 'rnn_vanishing_demo', name: 'RNN Vanishing Demo', trainable: true, learningRate: 0.1, seed: 1, convergenceLoss: 0.05,
    whatToTry: 'Press Forward, Loss, Backward and read the gradient-through-time chart: the first timestep gets almost no gradient. Then switch to LSTM Memory.',
    model: W.rnn_vanishing_demo as RnnModel, vocab: echo.vocab, classes: echo.classes, samples: echo.samples, datasetName: echo.name, task: echo.task,
    scale: { weight: 1.5, activation: 1, logit: 3, gradient: 0.2 },
  },
  lstm_memory: {
    id: 'lstm_memory', name: 'LSTM Memory', trainable: true, learningRate: 0.3, seed: 3, convergenceLoss: 0.05,
    whatToTry: 'Press Play and watch the forget gate stay open across the distractors, carrying the first token in the cell state.',
    model: W.lstm_memory as RnnModel, vocab: echo.vocab, classes: echo.classes, samples: echo.samples, datasetName: echo.name, task: echo.task,
    scale: { weight: 1.5, activation: 1, logit: 3, gradient: 0.2 },
  },
};

/** ?devBenchmark=lstm16x12 (§15.5): the largest RNN (LSTM, hidden 16, T = 12, vocab 8). */
export function benchmarkPreset(): RnnPreset {
  const V = 8, T = 12;
  const samples: SeqSample[] = Array.from({ length: 16 }, (_, n) => { const toks = Array.from({ length: T + 1 }, (_, t) => (n + t * 3) % V); return { x: toks.slice(0, T), y: toks.slice(1), mask: toks.slice(1).map(() => true) }; });
  const vocab = 'ABCDEFGH'.split('');
  return { ...RNN_PRESETS.lstm_memory, id: 'rnn_benchmark', name: 'Benchmark LSTM 16 × 12', model: rnnInit({ cell: 'lstm', V, H: 16, K: V }, 9), vocab, classes: vocab, samples, datasetName: 'benchmark', task: 'next_token', whatToTry: 'Dev benchmark: hidden 16, T = 12.' };
}
