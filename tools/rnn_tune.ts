import { rnnForward, rnnBackward, rnnApplyUpdate, rnnEvaluate, rnnInit, seqLoss, paramTensors } from '../src/rnn/engine.ts';
import { cycleLm, memoryEcho } from '../src/rnn/data.ts';
const round = (m: any) => JSON.parse(JSON.stringify(m, (_k, v) => typeof v === 'number' ? Math.round(v * 1000) / 1000 : v));
function train(m: any, ds: any, eta: number, epochs: number, every = 0) {
  let e; for (let ep = 1; ep <= epochs; ep++) {
    for (const s of ds.samples) { const c = rnnForward(m, s.x); const g = rnnBackward(m, c, s, s.x); m = rnnApplyUpdate(m, g, eta); }
    if (every && ep % every === 0) { e = rnnEvaluate(m, ds.samples); if (e.loss < 0.05) return { ep, loss: e.loss, m }; }
  }
  e = rnnEvaluate(m, ds.samples); return { ep: epochs, loss: e.loss, m };
}
const which = process.argv[2];
if (which === 'cycle') {
  const ds = cycleLm();
  for (const seed of [1, 2, 3, 4, 5]) { const m0 = round(rnnInit({ cell: 'rnn', V: 6, H: 8, K: 6 }, seed)); const r = train(m0, ds, 0.2, 4000, 10); console.log('cycle seed', seed, r.ep, r.loss.toFixed(4)); }
}
if (which === 'van') {
  const ds = memoryEcho();
  for (const seed of [1, 2, 3]) for (const sc of [0.3, 0.5]) {
    const m0 = round(rnnInit({ cell: 'rnn', V: 4, H: 8, K: 2 }, seed, sc)); const e0 = rnnEvaluate(m0, ds.samples);
    const ratio = e0.gradRms[0] / Math.max(...e0.gradRms);
    const r = train(m0, ds, 0.1, 2000, 0); console.log('van seed', seed, 'scale', sc, 'ratio', ratio.toExponential(2), 'loss0', e0.loss.toFixed(3), 'loss2000', r.loss.toFixed(4));
  }
}
if (which === 'lstm') {
  const ds = memoryEcho();
  for (const seed of [1, 2, 3]) for (const eta of [0.3, 0.5]) { const m0 = round(rnnInit({ cell: 'lstm', V: 4, H: 8, K: 2 }, seed)); const r = train(m0, ds, eta, 3000, 10); console.log('lstm seed', seed, 'eta', eta, r.ep, r.loss.toFixed(4)); }
}
