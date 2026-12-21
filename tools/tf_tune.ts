import { tfInit, tfForward, tfBackward, tfApplyUpdate, tfEvaluate } from '../src/tf/engine.ts';
import { cycleLm } from '../src/rnn/data.ts';
const ds = cycleLm();
const [lrs, seeds, std] = [process.argv[2].split(',').map(Number), process.argv[3].split(',').map(Number), +(process.argv[4] ?? 0)];
for (const lr of lrs) for (const seed of seeds) {
  let m = tfInit({ V: 6, d: 16, heads: 2, dff: 64, Tmax: 8, nBlocks: 1 }, seed, std);
  let ep = 0, hit = -1; const t0 = Date.now();
  for (; ep < 3000; ep++) {
    for (const s of ds.samples) { const c = tfForward(m, s.x); const g = tfBackward(m, c, s, s.x); m = tfApplyUpdate(m, g.params, lr); }
    if (ep % 10 === 9) { const e = tfEvaluate(m, ds.samples); if (!Number.isFinite(e.loss)) { hit = -2; break; } if (e.loss < 0.05 && e.lastCorrect === 8) { hit = ep + 1; break; } }
  }
  const e = tfEvaluate(m, ds.samples);
  console.log(`lr ${lr} seed ${seed}: hit ${hit} loss ${e.loss.toFixed(4)} acc ${e.correct}/${e.scored} last ${e.lastCorrect} (${Date.now() - t0} ms)`);
}
