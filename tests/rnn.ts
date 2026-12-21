// RNN family gates (spec §13.5–§13.6, §15.7). Run: node --experimental-strip-types tests/rnn.ts
import { rnnForward, rnnBackward, rnnApplyUpdate, rnnEvaluate, seqLoss, paramCount, GATES } from '../src/rnn/engine.ts';
import type { RnnModel } from '../src/rnn/engine.ts';
import { RNN_PRESETS } from '../src/rnn/presets.ts';
import ref from '../fixtures/rnn_torch_ref.json' with { type: 'json' };
let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };
const maxAbs = (a: unknown, b: unknown): number => Array.isArray(a) ? Math.max(0, ...a.map((v, i) => maxAbs(v, (b as unknown[])[i]))) : Math.abs((a as number) - (b as number));

// parameter counts (§13.5)
check('rnn_cycle has 174 parameters', paramCount(RNN_PRESETS.rnn_cycle.model) === 174);
check('rnn_vanishing_demo has 122 parameters', paramCount(RNN_PRESETS.rnn_vanishing_demo.model) === 122);
check('lstm_memory has 434 parameters', paramCount(RNN_PRESETS.lstm_memory.model) === 434);
check('lstm_memory forget-gate bias is 1.0', RNN_PRESETS.lstm_memory.model.lstm!.f.b.every(b => b === 1));

// PyTorch parity (nn.RNN tanh, nn.LSTM; float64 fixture)
for (const c of ref.cases) {
  const m = RNN_PRESETS[c.preset as keyof typeof RNN_PRESETS].model;
  const s = { x: c.x, y: c.y, mask: c.mask };
  const cache = rnnForward(m, s.x), g = rnnBackward(m, cache, s, s.x);
  const ours: any = { Why: g.dWhy, by: g.dby, ...(g.rnn ? { rnn: g.rnn } : {}), ...(g.lstm ? { lstm: g.lstm } : {}) };
  const worst = Math.max(maxAbs(cache.steps.map(st => st.logits), c.logits), Math.abs(seqLoss(cache, s) - c.loss), maxAbs(ours.Why, c.grads.Why), maxAbs(ours.by, c.grads.by),
    ...(c.grads.rnn ? [maxAbs(ours.rnn.Wx, c.grads.rnn.Wx), maxAbs(ours.rnn.Wh, c.grads.rnn.Wh), maxAbs(ours.rnn.b, c.grads.rnn.b)] : []),
    ...(c.grads.lstm ? GATES.flatMap(q => [maxAbs(ours.lstm[q].Wx, (c.grads.lstm as any)[q].Wx), maxAbs(ours.lstm[q].Wh, (c.grads.lstm as any)[q].Wh), maxAbs(ours.lstm[q].b, (c.grads.lstm as any)[q].b)]) : []));
  check(`PyTorch parity (${m.cell === 'rnn' ? 'nn.RNN' : 'nn.LSTM'}, ${c.preset}): logits, loss and BPTT gradients within 1e-10`, worst < 1e-10, `(max abs diff ${worst.toExponential(2)})`);
}

// invariants
{ const m = RNN_PRESETS.lstm_memory.model, s = RNN_PRESETS.lstm_memory.samples[0]; const c = rnnForward(m, s.x);
  check('h0 = c0 = 0', c.h0.every(v => v === 0) && c.c0.every(v => v === 0));
  check('LSTM gates f, i, o in (0, 1) and g in (−1, 1) at every step', c.steps.every(st => (['f', 'i', 'o'] as const).every(q => st.gates![q].every(v => v > 0 && v < 1)) && st.gates!.g.every(v => v > -1 && v < 1)));
  check('softmax rows sum to 1', c.steps.every(st => Math.abs(st.p.reduce((a, b) => a + b, 0) - 1) < 1e-12)); }
{ // one parameter tensor reused at every step: changing Wh changes every step after the first
  const m = structuredClone(RNN_PRESETS.rnn_cycle.model) as RnnModel; const s = RNN_PRESETS.rnn_cycle.samples[0];
  const a = rnnForward(m, s.x); m.rnn!.Wh[0][0] += 0.5; const b = rnnForward(m, s.x);
  check('shared weights: one W_hh used at every timestep', Math.abs(a.steps[0].h[0] - b.steps[0].h[0]) === 0 && a.steps.slice(1).every((st, t) => maxAbs(st.h, b.steps[t + 1].h) > 0)); }

// training gates (§13.5)
const train = (id: keyof typeof RNN_PRESETS, maxEpochs: number, stopBelow: number | null) => {
  const P = RNN_PRESETS[id]; let m = P.model;
  for (let ep = 1; ep <= maxEpochs; ep++) {
    for (const s of P.samples) { const g = rnnBackward(m, rnnForward(m, s.x), s, s.x); m = rnnApplyUpdate(m, g, P.learningRate); }
    if (stopBelow !== null) { const e = rnnEvaluate(m, P.samples); if (e.loss < stopBelow) return { ep, e }; }
  }
  return { ep: maxEpochs, e: rnnEvaluate(m, P.samples) };
};
{ const r = train('rnn_cycle', 4000, 0.05); check('rnn_cycle reaches cce < 0.05 within 4,000 epochs', r.e.loss < 0.05, `(epoch ${r.ep}, loss ${r.e.loss.toFixed(4)}, ${r.e.correct}/${r.e.scored} correct)`); }
{ const r = train('lstm_memory', 3000, 0.05); check('lstm_memory reaches cce < 0.05 within 3,000 epochs', r.e.loss < 0.05, `(epoch ${r.ep}, loss ${r.e.loss.toFixed(4)})`); }
{ const P = RNN_PRESETS.rnn_vanishing_demo; const e0 = rnnEvaluate(P.model, P.samples); const ratio = e0.gradRms[0] / Math.max(...e0.gradRms);
  check('rnn_vanishing_demo: RMS(δ₁)/max RMS(δₜ) < 1e-3 at Epoch 0', ratio < 1e-3, `(${ratio.toExponential(2)})`);
  const r = train('rnn_vanishing_demo', 2000, null); check('rnn_vanishing_demo: Full-Dataset loss stays ≥ 0.3 after 2,000 epochs', r.e.loss >= 0.3, `(${r.e.loss.toFixed(4)})`); }

if (fail) { console.log(`\n${fail} RNN test(s) failed`); process.exit(1); } else console.log('\nAll RNN tests passed');
