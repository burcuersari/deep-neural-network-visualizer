// Writes src/tf/preset_weights.json: the literal initial weights of the Transformer presets (rounded to 6 decimals).
import { writeFileSync } from 'node:fs';
import { tfInit } from '../src/tf/engine.ts';
const r6 = (_k: string, v: unknown) => typeof v === 'number' ? Math.round(v * 1e6) / 1e6 : v;
const out = { tiny_lm_cycle: tfInit({ V: 6, d: 16, heads: 2, dff: 64, Tmax: 8, nBlocks: 1 }, 2) };
writeFileSync(new URL('../src/tf/preset_weights.json', import.meta.url), JSON.stringify(out, r6));
console.log('wrote preset_weights.json');
