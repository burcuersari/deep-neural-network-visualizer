// Phase 3 CNN gates (§12.5, §15.7). Run with: npm test
import { cnnForward, cnnBackward, cnnInit, cceFromLogits, softmax, poolForward, paramCount, shapes, im2col } from '../src/cnn/engine.ts';
import type { CnnOp, Map3, ConvOp } from '../src/cnn/engine.ts';
import { CNN_PRESETS } from '../src/cnn/presets.ts';
import { CnnSim } from '../src/cnn/sim.ts';
import parity from '../fixtures/digits_cnn_parity.json' with { type: 'json' };
import step from '../fixtures/stripes_cnn_step.json' with { type: 'json' };
let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };
(globalThis as any).performance ??= { now: () => Date.now() };
const maxAbs = (a: unknown, b: unknown): number => Array.isArray(a) ? Math.max(0, ...a.map((v, i) => maxAbs(v, (b as unknown[])[i]))) : Math.abs((a as number) - (b as number));

// ---- finite-difference gradient checks (same ε and relative-error rule as §8.2)
const rng = (() => { let s = 12345; return () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; }; })();
const rimg = (c: number, h: number, w: number): Map3 => Array.from({ length: c }, () => Array.from({ length: h }, () => Array.from({ length: w }, () => rng() * 2 - 1)));
function addFlat(a: any, idx: number, d: number): number { // add d to the idx-th leaf; returns leaves seen
  let n = 0; for (let i = 0; i < a.length; i++) { if (Array.isArray(a[i])) { const k = addFlat(a[i], idx - n, d); n += k; if (idx < n && idx >= n - k) return Infinity; } else { if (n === idx) { a[i] += d; return Infinity; } n++; } } return n;
}
function gradCheck(name: string, ops: CnnOp[], x: Map3, y: number) {
  const L = (o: CnnOp[], xx: Map3) => cceFromLogits(cnnForward(o, xx).a.at(-1) as number[], y);
  const g = cnnBackward(ops, cnnForward(ops, x), y);
  const eps = 1e-5; let worst = 0;
  const rel = (an: number, num: number) => Math.abs(an - num) / Math.max(1e-8, Math.abs(an) + Math.abs(num));
  ops.forEach((op, l) => {
    if (op.kind !== 'conv2d' && op.kind !== 'dense') return;
    const flatW = (op.W as unknown[]).flat(3) as number[];
    flatW.forEach((_, idx) => {
      const bump = (d: number) => { const o = JSON.parse(JSON.stringify(ops)); addFlat(o[l].W, idx, d); return o; };
      const num = (L(bump(eps), x) - L(bump(-eps), x)) / (2 * eps);
      const an = (g.dW[l] as unknown[]).flat(3)[idx] as number;
      if (Math.abs(an) + Math.abs(num) > 1e-7) worst = Math.max(worst, rel(an, num));
    });
    op.b.forEach((_, i) => {
      const bump = (d: number) => { const o = JSON.parse(JSON.stringify(ops)); o[l].b[i] += d; return o; };
      const num = (L(bump(eps), x) - L(bump(-eps), x)) / (2 * eps);
      if (Math.abs(g.db[l]![i]) + Math.abs(num) > 1e-7) worst = Math.max(worst, rel(g.db[l]![i], num));
    });
  });
  // input gradient dL/da(0)
  x.forEach((ch, k) => ch.forEach((row, r) => row.forEach((_, c) => {
    const bump = (d: number) => { const xx = JSON.parse(JSON.stringify(x)); xx[k][r][c] += d; return xx; };
    const num = (L(ops, bump(eps)) - L(ops, bump(-eps))) / (2 * eps);
    const an = (g.da[0] as Map3)[k][r][c];
    if (Math.abs(an) + Math.abs(num) > 1e-7) worst = Math.max(worst, rel(an, num));
  })));
  check(`gradient check: ${name}`, worst < 1e-5, `(max rel err ${worst.toExponential(2)})`);
}
const conv = (inC: number, F: number, k: number, stride: number, padding: 'valid' | 'same', activation: 'relu' | 'tanh' | 'sigmoid' | 'linear' = 'tanh'): ConvOp => ({ kind: 'conv2d', id: 'c', name: 'Conv', inC, filters: F, k, stride, padding, activation, W: [], b: [] });
const head = (inD: number, out: number, hidden?: number): CnnOp[] => hidden
  ? [{ kind: 'flatten', id: 'f', name: 'Flatten' }, { kind: 'dense', id: 'd1', name: 'D1', inputDim: inD, outputDim: hidden, activation: 'tanh', softmax: false, W: [], b: [] }, { kind: 'dense', id: 'd2', name: 'D2', inputDim: hidden, outputDim: out, activation: 'linear', softmax: true, W: [], b: [] }]
  : [{ kind: 'flatten', id: 'f', name: 'Flatten' }, { kind: 'dense', id: 'd', name: 'D', inputDim: inD, outputDim: out, activation: 'linear', softmax: true, W: [], b: [] }];
const inp = (c: number, h: number, w: number): CnnOp => ({ kind: 'input', id: 'in', name: 'Input', shape: [c, h, w] });
gradCheck('conv 3×3 valid stride 1 + flatten + dense/softmax/cce', cnnInit([inp(1, 6, 6), conv(1, 2, 3, 1, 'valid'), ...head(32, 3)], 3), rimg(1, 6, 6), 1);
gradCheck('conv 3×3 same stride 2 (zero padding)', cnnInit([inp(1, 7, 7), conv(1, 2, 3, 2, 'same'), ...head(32, 2)], 4), rimg(1, 7, 7), 0);
gradCheck('conv 5×5 same, 2 input channels', cnnInit([inp(2, 6, 6), { ...conv(2, 3, 5, 1, 'same'), activation: 'sigmoid' }, ...head(108, 2)], 5), rimg(2, 6, 6), 1);
gradCheck('two conv layers + maxpool (no ties) + 2 dense', cnnInit([inp(1, 8, 8), conv(1, 2, 3, 1, 'same'), { kind: 'maxpool2d', id: 'p', name: 'P', size: 2, stride: 2 }, conv(2, 2, 3, 1, 'valid'), ...head(8, 3, 4)], 6), rimg(1, 8, 8), 2);
gradCheck('avgpool', cnnInit([inp(1, 6, 6), conv(1, 2, 3, 1, 'same'), { kind: 'avgpool2d', id: 'p', name: 'P', size: 2, stride: 2 }, ...head(18, 2)], 7), rimg(1, 6, 6), 0);

// ---- pooling tie convention and invariants
{ const r = poolForward({ kind: 'maxpool2d', id: 'p', name: 'P', size: 2, stride: 2 }, [[[5, 5], [5, 1]]]);
  check('max-pool ties resolve to the first index (row-major)', r.arg![0][0][0] === 0 && r.a[0][0][0] === 5); }
{ const p = softmax([1000, 999, -1000]); check('softmax stable for logits ~1e3', p.every(Number.isFinite) && Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-12 && Number.isFinite(cceFromLogits([1000, 999, -1000], 2))); }
check('stripes_cnn has 38 parameters', paramCount(CNN_PRESETS.stripes_cnn.ops) === 38);
check('digits_cnn has 410 parameters', paramCount(CNN_PRESETS.digits_cnn.ops) === 410);
check('stripes_cnn shapes 1×6×6 → 2×4×4 → 2×2×2 → 8 → 2', JSON.stringify(shapes(CNN_PRESETS.stripes_cnn.ops)) === '[[1,6,6],[2,4,4],[2,2,2],[8],[2]]');
{ const op = CNN_PRESETS.stripes_cnn.ops[1] as ConvOp; const x = CNN_PRESETS.stripes_cnn.samples[3].x;
  const cols = im2col(op, x); const z = cnnForward(CNN_PRESETS.stripes_cnn.ops, x).z[1] as Map3;
  const viaMat = cols.map(row => op.W.map((Wf, f) => Wf.flat(2).reduce((s, w, j) => s + w * row[j], op.b[f])));
  check('im2col × kernel matrix equals the convolution', maxAbs(viaMat, Array.from({ length: 16 }, (_, i) => [z[0][Math.floor(i / 4)][i % 4], z[1][Math.floor(i / 4)][i % 4]])) < 1e-12); }

// ---- offline PyTorch float64 references
{ let worst = 0;
  for (const c of step.cases) {
    const ops = CNN_PRESETS.stripes_cnn.ops; const cache = cnnForward(ops, c.x); const g = cnnBackward(ops, cache, c.y);
    worst = Math.max(worst, maxAbs(cache.a[4], c.z4), Math.abs(cceFromLogits(cache.a[4] as number[], c.y) - c.loss), maxAbs(g.dW[1], c.dWconv), maxAbs(g.db[1], c.dbconv), maxAbs(g.dW[4], c.dWdense), maxAbs(g.db[4], c.dbdense));
  }
  check('stripes_cnn loss and gradients match PyTorch (float64)', worst < 1e-10, `(max abs diff ${worst.toExponential(2)})`); }
{ let worst = 0;
  for (const c of parity.cases) {
    const cache = cnnForward(CNN_PRESETS.digits_cnn.ops, [c.x]);
    worst = Math.max(worst, maxAbs(cache.z[1], c.z1), maxAbs(cache.a[2], c.a2), maxAbs(cache.a[4], c.z4), maxAbs(cache.p, c.p));
  }
  check('digits_cnn forward matches PyTorch fixtures within 1e-6', worst < 1e-6, `(${parity.cases.length} cases, max abs diff ${worst.toExponential(2)})`); }
{ const s = new CnnSim('digits_cnn'); const acc = s.samples.filter(x => { const p = cnnForward(s.ops, x.x).p; return p.indexOf(Math.max(...p)) === x.y; }).length;
  check('digits_cnn classifies the example gallery', acc >= 18, `(${acc}/20)`);
  check('digits_cnn is inference-only (Play / Loss do nothing)', (s.play(), s.lossBtn(), s.state === 'FORWARDED')); }

// ---- stripes_cnn convergence gate (N_max ≤ 3,000)
{ const s = new CnnSim('stripes_cnn'); s.play(); let ep = -1;
  while (s.playing && s.epoch <= 3000) { s.playStep(); if (s.samplesUpdatedInEpoch.length === 0 && s.datasetLoss < 0.05) { ep = s.epoch; break; } }
  check('stripes_cnn reaches Full-Dataset cce < 0.05 within 3,000 epochs', ep > 0 && ep <= 3000, `(epoch ${ep}, accuracy ${s.datasetCorrect}/16)`);
  const k = (s.ops[1] as ConvOp).W.map(f => f[0]);
  const colVar = (m: number[][]) => Math.max(...[0, 1, 2].map(c => m.reduce((a, r) => a + r[c], 0))) - Math.min(...[0, 1, 2].map(c => m.reduce((a, r) => a + r[c], 0)));
  const rowVar = (m: number[][]) => Math.max(...m.map(r => r.reduce((a, b) => a + b))) - Math.min(...m.map(r => r.reduce((a, b) => a + b)));
  check('stripes_cnn: one filter becomes a vertical-edge and one a horizontal-edge detector', colVar(k[0]) > rowVar(k[0]) && rowVar(k[1]) > colVar(k[1]), `(f1 cols ${colVar(k[0]).toFixed(2)} vs rows ${rowVar(k[0]).toFixed(2)}; f2 rows ${rowVar(k[1]).toFixed(2)} vs cols ${colVar(k[1]).toFixed(2)})`); }

// ---- state machine and export / import v2
{ const s = new CnnSim('stripes_cnn');
  s.lossBtn(); const a = s.state === 'IDLE';
  s.forwardBtn(); s.lossBtn(); s.backwardBtn(); const b = s.state === 'BACKWARDED' && !!s.grads;
  s.updateBtn(); const c = s.state === 'UPDATED' && s.stepCount === 1 && !!s.lastUpdate[1];
  s.forwardBtn(); const d = s.activeSampleIndex === 1;
  check('CNN debugger: Forward → Loss → Backward → Update, then next sample', a && b && c && d);
  const json = s.exportJSON(); const t = new CnnSim('digits_cnn'); const err = t.importJSON(json);
  check('CNN export/import v2 round trip', err === null && JSON.stringify(t.ops) === JSON.stringify(s.ops) && t.N === 16 && t.state === 'IDLE', err ?? '');
  const bad = JSON.parse(json); bad.graph.nodes[1].attrs.filters = 9;
  check('CNN import rejects > 8 filters', /filters 1–8/.test(new CnnSim().importJSON(JSON.stringify(bad)) ?? ''));
  s.editPixel(0, 0, 1); check('editing a pixel switches to a custom dataset', s.customData && s.state === 'FORWARDED' && s.stepCount === 0); }
{ const s = new CnnSim('stripes_cnn'); (s.ops[4] as any).W[0][0] = Infinity; s.forwardBtn();
  check('CNN non-finite guard → DIVERGED', s.state === 'DIVERGED', `(${s.state})`); }

if (fail) { console.log(`\n${fail} CNN gate(s) failed`); process.exit(1); } else console.log('\nAll CNN gates passed');
