// Transformer family presets (§14.1). Literal weights from src/tf/preset_weights.json (tools/gen_tf_presets.ts); gate in tests/tf.ts.
import type { TfModel, SeqSample } from './engine.ts';
import { tfInit } from './engine.ts';
import { cycleLm } from '../rnn/data.ts';
import W from './preset_weights.json' with { type: 'json' };

export type TfPresetId = 'tiny_lm_cycle';
export interface TfPreset {
  id: TfPresetId | 'tf_benchmark'; name: string; whatToTry: string; trainable: true;
  learningRate: number; seed: number; convergenceLoss: number;
  model: TfModel; vocab: string[]; samples: SeqSample[]; datasetName: string;
  /** Scale registry (§11.3) */
  scale: { weight: number; activation: number; logit: number; gradient: number };
}

const cyc = cycleLm();
export const TF_PRESETS: Record<TfPresetId, TfPreset> = {
  tiny_lm_cycle: {
    id: 'tiny_lm_cycle', name: 'Tiny LM Cycle', trainable: true, learningRate: 0.1, seed: 2, convergenceLoss: 0.05,
    whatToTry: 'Press Play, then open Attention and pick Head 1: the causal mask hides future tokens.',
    model: W.tiny_lm_cycle as TfModel, vocab: cyc.vocab, samples: cyc.samples, datasetName: cyc.name,
    scale: { weight: 1, activation: 2, logit: 5, gradient: 0.05 },
  },
};

/** ?devBenchmark=tf2x12 (§15.5): the largest Transformer (2 blocks, d = 32, 4 heads, T = 12, vocab 8). */
export function tfBenchmarkPreset(): TfPreset {
  const V = 8, T = 12;
  const samples: SeqSample[] = Array.from({ length: 16 }, (_, n) => { const toks = Array.from({ length: T + 1 }, (_, t) => (n + t * 3) % V); return { x: toks.slice(0, T), y: toks.slice(1), mask: toks.slice(1).map(() => true) }; });
  return { ...TF_PRESETS.tiny_lm_cycle, id: 'tf_benchmark', name: 'Benchmark 2 blocks × T 12', model: tfInit({ V, d: 32, heads: 4, dff: 128, Tmax: T, nBlocks: 2 }, 9), vocab: 'ABCDEFGH'.split(''), samples, datasetName: 'benchmark', whatToTry: 'Dev benchmark: 2 blocks, d = 32, 4 heads, T = 12.' };
}
