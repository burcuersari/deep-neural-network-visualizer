// Finite-difference gradient check for the Tiny Transformer (every parameter tensor, 1 and 2 blocks).
import { tfInit, tfForward, tfBackward, seqLoss, paramTensors } from '../src/tf/engine.ts';
let fails = 0;
for (const nBlocks of [1, 2]) {
  const m = tfInit({ V: 6, d: 8, heads: 2, dff: 16, Tmax: 6, nBlocks }, 3 + nBlocks);
  // non-trivial LN params
  m.blocks.forEach(B => { B.ln1.g = B.ln1.g.map((_, j) => 1 + 0.1 * j); B.ln2.b = B.ln2.b.map((_, j) => 0.05 * j); B.bq = B.bq.map((_, j) => 0.02 * j); });
  const s = { x: [0, 3, 1, 4, 1, 5], y: [3, 1, 4, 1, 5, 2], mask: [false, true, true, false, true, true] };
  const L = () => seqLoss(tfForward(m, s.x), s);
  const g = tfBackward(m, tfForward(m, s.x), s, s.x);
  const P = paramTensors(m), G = paramTensors(g.params);
  let worst = 0, cnt = 0, maxAbs = 0, big = 0;
  P.forEach((M, a) => M.forEach((r, i) => r.forEach((v, j) => {
    if ((i * 7 + j * 3 + a) % 3) return; // a third of the entries
    const h = 1e-5; r[j] = v + h; const lp = L(); r[j] = v - h; const lm = L(); r[j] = v;
    const num = (lp - lm) / (2 * h), an = G[a][i][j];
    const err = Math.abs(num - an) / Math.max(1e-6, Math.abs(num) + Math.abs(an));
    if (Math.abs(num - an) > 1e-9) worst = Math.max(worst, err); maxAbs = Math.max(maxAbs, Math.abs(num - an)); big = Math.max(big, Math.abs(an)); cnt++;
  })));
  const ok = worst < 1e-5;
  if (!ok) fails++;
  console.log(`${ok ? 'PASS' : 'FAIL'} tf gradcheck ${nBlocks} block(s): ${cnt} entries, worst rel err ${worst.toExponential(2)}, max abs diff ${maxAbs.toExponential(2)}, max |grad| ${big.toFixed(3)}`);
}
if (fails) process.exit(1);
