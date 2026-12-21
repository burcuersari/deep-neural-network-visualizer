// Writes fixtures/tf_numpy_model.json (a 2-block model export) and fixtures/tf_numpy_in.json for tools/tf_numpy_parity.py.
import { mkdirSync, writeFileSync } from 'node:fs';
import { TfSim } from '../src/tf/sim.ts';
import { tfInit, tfForward, probs } from '../src/tf/engine.ts';
const sim = new TfSim();
sim.model = tfInit({ V: 6, d: 16, heads: 4, dff: 32, Tmax: 8, nBlocks: 2 }, 11);
sim.model.blocks.forEach((B, b) => { B.ln1.g = B.ln1.g.map((_, j) => 1 + 0.03 * j * (b + 1)); B.ln2.b = B.ln2.b.map((_, j) => 0.01 * j); B.bq = B.bq.map((_, j) => 0.02 * j); });
mkdirSync('/tmp/tf_np', { recursive: true });
writeFileSync('fixtures/tf_numpy_model.json', sim.exportJSON());
const x = sim.sample.x;
writeFileSync('fixtures/tf_numpy_in.json', JSON.stringify({ x, p: probs(tfForward(sim.model, x)) }));
console.log('ok');
