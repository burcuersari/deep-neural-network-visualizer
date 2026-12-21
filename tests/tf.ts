// Tiny Transformer gates (§14.8): tiny_lm_cycle reaches mean cce < 0.05 and 100% top-1 on the final position of all 8 sequences
// within N_max epochs from its literal weights; sim state machine checks.
import { TF_PRESETS } from '../src/tf/presets.ts';
import { tfEvaluate, tfForward, tfBackward, tfApplyUpdate, paramCount, probs } from '../src/tf/engine.ts';
import { TfSim } from '../src/tf/sim.ts';
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? 'PASS' : 'FAIL'} ${msg}`); if (!ok) fails++; };
const p = TF_PRESETS.tiny_lm_cycle;
let m = p.model, hit = -1;
const NMAX = 200;
for (let ep = 0; ep < NMAX; ep++) {
  for (const s of p.samples) m = tfApplyUpdate(m, tfBackward(m, tfForward(m, s.x), s, s.x).params, p.learningRate);
  const e = tfEvaluate(m, p.samples);
  if (e.loss < 0.05 && e.lastCorrect === 8) { hit = ep + 1; break; }
}
check(hit > 0, `tiny_lm_cycle converges (cce < 0.05, 8/8 final position) in ${hit} epochs (N_max ${NMAX})`);
check(paramCount(p.model) === 6 * 16 + 8 * 16 + 3280 + 32, `parameter count ${paramCount(p.model)} = token 96 + positional 128 + block 3280 + final LN 32`);
// causal mask: changing a later token never changes earlier outputs
const s0 = p.samples[0], c1 = tfForward(p.model, s0.x), x2 = [...s0.x]; x2[5] = (x2[5] + 1) % 6;
const c2 = tfForward(p.model, x2);
check(probs(c1).slice(0, 5).every((r, t) => r.every((v, k) => Math.abs(v - probs(c2)[t][k]) < 1e-12)), 'causal mask: a future token does not change earlier predictions');
check(c1.ops[2].attn!.A.every(A => A.every((row, i) => Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-12 && row.every((v, j) => j <= i || v === 0))), 'attention rows sum to 1 and masked entries are exactly 0');
// sim
const sim = new TfSim();
check(sim.state === 'IDLE' && sim.ops.length === 9, `sim starts IDLE with ${sim.ops.length} ops`);
sim.forwardBtn(); sim.lossBtn(); sim.backwardBtn(); sim.updateBtn();
check(sim.state === 'UPDATED' && sim.stepCount === 1, 'Forward → Loss → Backward → Update');
sim.play(); for (let i = 0; i < 40; i++) sim.tick(1e9, 10); sim.pause();
check(sim.datasetLoss < 0.05 && sim.epoch >= 1, `Play trains the sim: loss ${sim.datasetLoss.toFixed(4)} after ${sim.epoch} epochs`);
const ex = sim.exportJSON(); const sim2 = new TfSim(); const err = sim2.importJSON(ex);
check(err === null && Math.abs(sim2.datasetLoss - sim.datasetLoss) < 1e-9, 'export → import round trip keeps the model');
if (fails) process.exit(1);
