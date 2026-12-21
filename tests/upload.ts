import { readFileSync } from 'node:fs';
import { parseModel, parseDataFile, defaultRoles, buildDataset, parseCsv, detectDelimiter } from '../src/upload.ts';
import { Sim } from '../src/sim.ts';
import { forward, backward, loss } from '../src/engine.ts';
(globalThis as any).performance ??= { now: () => Date.now() };
let fail = 0;
const check = (n: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${n} ${info}`); if (!ok) fail++; };
const fx = (f: string) => readFileSync(new URL(`./fixtures/${f}`, import.meta.url), 'utf8');

check('CSV quotes + doubled quotes', JSON.stringify(parseCsv('a,"b,c","d""e"\n1,2,3', ',')) === JSON.stringify([['a', 'b,c', 'd"e'], ['1', '2', '3']]));
check('delimiter detection', detectDelimiter('a;b;c') === ';' && detectDelimiter('a\tb') === '\t' && detectDelimiter('a,b') === ',');
{ const r = parseDataFile(fx('flowers.csv'), 'flowers.csv'); const t = r.data!.kind === 'table' ? r.data!.table : null!;
  const roles = defaultRoles(t);
  check('default roles: numeric inputs, text ignored, last = target', JSON.stringify(roles) === JSON.stringify(['input', 'input', 'input', 'ignore', 'target']));
  const b = buildDataset(t, roles, { scaleInputs: true, scaleTargets: false, name: 'flowers' });
  check('one-hot classes sorted', JSON.stringify(b.classes) === JSON.stringify(['setosa', 'versicolor', 'virginica']));
  check('skipped row counted', b.skipped === 1 && b.dataset!.samples.length === 45, `(skipped ${b.skipped}, n ${b.dataset?.samples.length})`);
  check('min-max scaling in [0,1]', b.dataset!.samples.every(s => s.x.every(v => v >= 0 && v <= 1)));
  const s = new Sim('xor_convergence'); s.applyDataset(b.dataset!);
  check('adapt model to 3 inputs / 3 outputs', s.inputDim === 3 && s.layers[1].outputDim === 3 && s.layers[0].inputDim === 3 && s.state === 'IDLE');
  s.setLoss('bce'); s.setLearningRate(0.5); s.play(); while (s.playing && s.epoch < 300) s.playStep();
  check('trains on uploaded flowers dataset', s.datasetLoss < 0.2, `(loss ${s.datasetLoss.toFixed(4)} after ${s.epoch} epochs)`);
}
{ const r = parseDataFile(fx('semicolon.csv'), 'semicolon.csv'); check('semicolon CSV', r.data?.kind === 'table' && r.data.table.headers.length === 3); }
{ const r = parseModel(fx('torch_xor.json'), 'torch_xor.json');
  check('simple format parses with aliases', !!r.model && r.model.layers[0].activation === 'tanh' && r.model.loss === 'bce', r.errors.join('; '));
  const s = new Sim('xor_convergence'); s.loadCustom(r.model!, s.dataset);
  check('custom preset loads', s.presetId === 'custom' && s.preset.name === 'Custom: torch_xor' && s.state === 'IDLE');
  s.play(); while (s.playing && s.epoch < 3000) { s.playStep(); if (s.datasetLoss < 0.05 && s.samplesUpdatedInEpoch.length === 0) break; }
  check('uploaded model trains', s.datasetLoss < 0.1, `(loss ${s.datasetLoss.toFixed(4)}, epoch ${s.epoch})`);
  const w = JSON.stringify(s.layers[0].weights); s.resetWeights();
  check('Reset restores uploaded weights', JSON.stringify(s.layers[0].weights) === JSON.stringify(r.model!.layers[0].weights) && w !== JSON.stringify(s.layers[0].weights));
  const t = new Sim('dying_relu_demo'); check('export → import round trip (custom)', t.importJSON(s.exportJSON()) === null && t.presetId === 'custom' && JSON.stringify(t.layers) === JSON.stringify(s.layers) && t.lossFunction === 'bce');
}
{ const a = parseModel(fx('arch_only.json')), b = parseModel(fx('arch_only.json'));
  check('architecture-only drawn deterministically from seed', !!a.model && JSON.stringify(a.model.layers) === JSON.stringify(b.model!.layers) && a.model.layers[0].weights.length === 6); }
const bad = (o: object) => parseModel(JSON.stringify(o)).errors;
check('rejects too many units', bad({ inputDim: 2, layers: [{ units: 17, activation: 'relu' }] }).some(e => e.includes('layers[0].units')));
check('rejects softmax', bad({ inputDim: 2, layers: [{ units: 2, activation: 'softmax' }] }).some(e => e.includes('not part of the MLP family')));
check('path-specific shape error', bad({ inputDim: 2, layers: [{ units: 2, activation: 'relu', weights: [[1, 2], [3]], biases: [0, 0] }] }).some(e => e.includes('layers[0].weights[1]: expected 2 values, got 1')));
check('rejects CNN family', bad({ family: 'cnn', layers: [] }).length > 0);
check('fnn alias accepted', parseModel(JSON.stringify({ family: 'fnn', inputDim: 1, layers: [{ units: 1, activation: 'linear' }] })).errors.length === 0);
// gradient check on uploaded fixture 3 -> 5 -> 4 -> 2 tanh/sigmoid BCE
{ const m = parseModel(JSON.stringify({ inputDim: 3, seed: 5, layers: [{ units: 5, activation: 'tanh' }, { units: 4, activation: 'tanh' }, { units: 2, activation: 'sigmoid' }] })).model!;
  const L = m.layers, x = [0.2, -0.5, 0.9], y = [1, 0]; const g = backward(L, forward(L, x), y, 'bce'); let worst = 0; const eps = 1e-5;
  L.forEach((Ly, l) => Ly.weights.forEach((row, i) => row.forEach((_, j) => { const P = structuredClone(L), M = structuredClone(L); P[l].weights[i][j] += eps; M[l].weights[i][j] -= eps;
    const n = (loss('bce', forward(P, x).a[2], y) - loss('bce', forward(M, x).a[2], y)) / (2 * eps); worst = Math.max(worst, Math.abs(g.dW[l][i][j] - n) / Math.max(Math.abs(g.dW[l][i][j]) + Math.abs(n), 1e-6)); })));
  check('gradient check on uploaded fixture', worst < 1e-6, `(${worst.toExponential(2)})`); }
console.log(fail ? `${fail} FAILED` : 'ALL PASSED'); process.exit(fail ? 1 : 0);
