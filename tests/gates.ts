// CI-style gates (§1.3, §8.2), run with: npm test
import { Sim } from '../src/sim.ts';
import { forward, backward, loss, initLayers } from '../src/engine.ts';
import type { DenseLayer, ActivationType } from '../src/engine.ts';
let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };
(globalThis as any).performance ??= { now: () => Date.now() };

// 1. Live convergence gate
{ const s = new Sim('xor_convergence'); s.play(); let ep = -1;
  while (s.playing && s.epoch <= 4000) { s.playStep(); if (s.datasetLossHistory.length && s.datasetLossHistory.at(-1)!.loss < 0.01) { ep = s.epoch; break; } }
  check('xor_convergence reaches loss < 0.01 within 4,000 epochs', ep > 0 && ep <= 4000, `(epoch ${ep})`); }
// 2. Dying ReLU gate
{ const s = new Sim('dying_relu_demo'); s.play(); let n = 0;
  while (s.playing && s.epoch <= 200 && n < 1e5) { s.playStep(); n++; }
  check('dying_relu_demo: dead neuron + auto-pause within 200 epochs', s.state === 'UPDATED' && !!s.lastEventNote && s.epoch <= 200, `(${s.lastEventNote}; sample ${s.activeSampleIndex + 1})`);
  check('dying_relu_demo: retains lastUpdate', !!s.lastUpdate[0] && s.lastUpdate[0]!.sampleIndex === s.activeSampleIndex); }
// 2b. linear regression converges
{ const s = new Sim('linear_regression'); s.play(); while (s.playing && s.epoch < 2000) { s.playStep(); if (s.datasetLoss < s.convergenceLoss && s.samplesUpdatedInEpoch.length === 0) break; }
  check('linear_regression converges below 0.001', s.datasetLoss < 0.001, `(epoch ${s.epoch}, W=${s.layers[0].weights[0].map(v => v.toFixed(3))}, b=${s.layers[0].biases[0].toFixed(3)})`); }
// 3. Finite-difference gradient check
for (const [f, lt] of [['relu', 'mse'], ['leaky_relu', 'mse'], ['tanh', 'mse'], ['sigmoid', 'bce'], ['linear', 'mse']] as [ActivationType, 'mse' | 'bce'][]) {
  let L: DenseLayer[] = [
    { id: 'L1', name: '', kind: 'hidden', inputDim: 3, outputDim: 5, activation: f, initialization: 'auto', biasInit: 'auto', weights: [], biases: [] },
    { id: 'L2', name: '', kind: 'hidden', inputDim: 5, outputDim: 4, activation: f, initialization: 'auto', biasInit: 'auto', weights: [], biases: [] },
    { id: 'L3', name: '', kind: 'output', inputDim: 4, outputDim: 2, activation: lt === 'bce' ? 'sigmoid' : f, initialization: 'auto', biasInit: 'auto', weights: [], biases: [] }];
  L = initLayers(L, 11);
  const x = [0.3, -0.7, 0.9], y = lt === 'bce' ? [1, 0] : [0.5, -0.2];
  const g = backward(L, forward(L, x), y, lt); let worst = 0; const eps = 1e-5;
  L.forEach((Ly, l) => Ly.weights.forEach((row, i) => row.forEach((_, j) => {
    const plus = JSON.parse(JSON.stringify(L)), minus = JSON.parse(JSON.stringify(L));
    plus[l].weights[i][j] += eps; minus[l].weights[i][j] -= eps;
    const n = (loss(lt, forward(plus, x).a[2], y) - loss(lt, forward(minus, x).a[2], y)) / (2 * eps), a = g.dW[l][i][j];
    worst = Math.max(worst, Math.abs(a - n) / Math.max(Math.abs(a) + Math.abs(n), 1e-6));
  })));
  check(`finite-difference gradients (${f}/${lt})`, worst < 1e-6, `(max rel err ${worst.toExponential(2)})`);
}
// 4. state machine smoke
{ const s = new Sim('xor_convergence');
  s.forwardBtn(); check('IDLE→FORWARDED', s.state === 'FORWARDED'); s.lossBtn(); check('→LOSS_COMPUTED', s.state === 'LOSS_COMPUTED');
  s.backwardBtn(); check('→BACKWARDED', s.state === 'BACKWARDED'); s.updateBtn(); check('→UPDATED', s.state === 'UPDATED' && s.stepCount === 1);
  s.forwardBtn(); check('Forward after Update advances sample', s.activeSampleIndex === 1);
  const d = new Sim('linear_regression'); d.editInput(0, 100); d.setLearningRate(5);
  d.play(); for (let k = 0; k < 400 && d.playing; k++) d.playStep();
  check('huge η → DIVERGED and history stays finite', d.state === 'DIVERGED' && d.datasetLossHistory.every(p => Number.isFinite(p.loss)), `(${d.state})`);
  d.resetWeights(); check('Reset clears DIVERGED', d.state === 'IDLE');
  s.resetWeights(); check('Reset → IDLE epoch 0', s.state === 'IDLE' && s.epoch === 0 && s.datasetLossHistory.length === 1);
  const j = s.exportJSON(); const t = new Sim('dying_relu_demo'); check('JSON round trip', t.importJSON(j) === null && JSON.stringify(t.layers) === JSON.stringify(s.layers));
  check('import rejects bad shape', t.importJSON(j.replace('"outputDim": 4', '"outputDim": 3')) !== null);
}
console.log(fail ? `${fail} FAILED` : 'ALL PASSED'); process.exit(fail ? 1 : 0);
