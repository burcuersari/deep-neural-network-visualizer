import { rnnForward, rnnBackward, rnnInit, seqLoss, GATES } from '../src/rnn/engine.ts';
let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };
for (const cell of ['rnn', 'lstm'] as const) {
  const m: any = rnnInit({ cell, V: 4, H: 3, K: 3 }, 11, 1.5);
  const s = { x: [0, 2, 1, 3, 2], y: [1, 0, 2, 1, 0], mask: [false, true, true, false, true] };
  const g: any = rnnBackward(m, rnnForward(m, s.x), s, s.x);
  const L = () => seqLoss(rnnForward(m, s.x), s);
  let worst = 0;
  const probe = (M: number[][], G: number[][]) => { for (let i = 0; i < M.length; i++) for (let j = 0; j < M[0].length; j++) { const v = M[i][j], e = 1e-5; M[i][j] = v + e; const a = L(); M[i][j] = v - e; const b = L(); M[i][j] = v; const num = (a - b) / (2 * e); worst = Math.max(worst, Math.abs(num - G[i][j]) / Math.max(1e-4, Math.abs(num) + Math.abs(G[i][j]))); } };
  probe(m.Why, g.dWhy); probe([m.by], [g.dby]);
  const affs = cell === 'rnn' ? [['rnn', m.rnn, g.rnn]] : GATES.map(q => [q, m.lstm[q], g.lstm[q]]);
  for (const [, A, G] of affs) { probe(A.Wx, G.Wx); probe(A.Wh, G.Wh); probe([A.b], [G.b]); }
  check(`${cell}: BPTT gradients match finite differences (every parameter)`, worst < 1e-6, `(max rel err ${worst.toExponential(2)})`);
}
if (fail) process.exit(1);
