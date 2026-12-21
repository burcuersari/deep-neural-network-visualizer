// RNN datasets (§13.5). Deterministic; tokens are ids into the vocabulary.
import { mulberry32 } from '../engine.ts';
import type { SeqSample } from './engine.ts';

export interface SeqDataset { id: string; name: string; vocab: string[]; classes: string[]; samples: SeqSample[]; task: 'next_token' | 'seq_to_one' }

/** cycle_lm: period-3 motifs over A–F, 8 sequences, T = 8 inputs; target y_t = x_{t+1}; scored from target index 3 (t ≥ 2). */
export function cycleLm(): SeqDataset {
  const vocab = ['A', 'B', 'C', 'D', 'E', 'F'];
  const motifs = ['ABC', 'DEF', 'ACE', 'BDF', 'CFA', 'EDB', 'FBC', 'DAE'];
  const samples = motifs.map(m => {
    const toks = Array.from({ length: 9 }, (_, i) => vocab.indexOf(m[i % 3]));
    return { x: toks.slice(0, 8), y: toks.slice(1, 9), mask: toks.slice(1, 9).map((_, t) => t >= 2) };
  });
  return { id: 'cycle_lm', name: 'cycle_lm', vocab, classes: vocab, samples, task: 'next_token' };
}

/** memory_echo: first token ∈ {A, B}, then nine distractors ∈ {X, Y} (T = 10); only the last step is scored: target = the first token. */
export function memoryEcho(T = 10, seed = 7): SeqDataset {
  const vocab = ['A', 'B', 'X', 'Y'];
  const rng = mulberry32(seed);
  // Four distractor patterns, each used once after A and once after B: the distractors carry no information
  // about the answer, so the only way to solve the task is to remember the first token.
  const pats = Array.from({ length: 4 }, () => Array.from({ length: T - 1 }, () => (rng() < 0.5 ? 2 : 3)));
  const samples = Array.from({ length: 8 }, (_, n) => {
    const first = n % 2;
    const x = [first, ...pats[n >> 1]];
    return { x, y: x.map((_, t) => t === T - 1 ? first : 0), mask: x.map((_, t) => t === T - 1) };
  });
  return { id: 'memory_echo', name: 'memory_echo', vocab, classes: ['A', 'B'], samples, task: 'seq_to_one' };
}
