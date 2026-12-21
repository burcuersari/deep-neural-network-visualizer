// Pins the literal preset weights (§13.5, §15.7): seeded init, rounded to 3 decimals, written once and committed.
// Run: node --experimental-strip-types tools/gen_rnn_presets.ts
import { writeFileSync } from 'node:fs';
import { rnnInit } from '../src/rnn/engine.ts';
const round = (m: unknown) => JSON.parse(JSON.stringify(m, (_k, v) => typeof v === 'number' ? Math.round(v * 1000) / 1000 : v));
const out = {
  rnn_cycle: round(rnnInit({ cell: 'rnn', V: 6, H: 8, K: 6 }, 2)),
  rnn_vanishing_demo: round(rnnInit({ cell: 'rnn', V: 4, H: 8, K: 2 }, 1, 0.3)),
  lstm_memory: round(rnnInit({ cell: 'lstm', V: 4, H: 8, K: 2 }, 3)),
};
writeFileSync('src/rnn/preset_weights.json', JSON.stringify(out));
console.log('ok');
