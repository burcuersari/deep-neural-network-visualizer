// v3.6 §20.7 CNN upload tests. Run with: npm test
import { buildOps, parseCnnModel, parseImageCsv, imagesFromCsv, imagesFromJson, finalize, stratifiedSubset, starterOps, classOrder, toGray, shouldInvert, areaResize, labelFromFileName } from '../src/cnn/upload.ts';
import { cnnForward, cnnBackward, cceFromLogits, paramCount } from '../src/cnn/engine.ts';
import { CnnSim } from '../src/cnn/sim.ts';
import torchModel from '../fixtures/torch_cnn.json' with { type: 'json' };
import ref from '../fixtures/torch_cnn_ref.json' with { type: 'json' };
import kerasModel from '../fixtures/keras_cnn.json' with { type: 'json' };
import kref from '../fixtures/keras_cnn_ref.json' with { type: 'json' };
let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };
(globalThis as any).performance ??= { now: () => Date.now() };
const maxAbs = (a: unknown, b: unknown): number => Array.isArray(a) ? Math.max(0, ...a.map((v, i) => maxAbs(v, (b as unknown[])[i]))) : Math.abs((a as number) - (b as number));

// PyTorch snippet parity
{ const r = parseCnnModel(JSON.stringify(torchModel), 'torch_cnn.json');
  check('PyTorch snippet output parses', !!r.model, r.errors.join('; '));
  if (r.model) {
    const ops = r.model.ops, c = cnnForward(ops, ref.x), g = cnnBackward(ops, c, ref.y);
    const z = c.a.at(-1) as number[];
    const ours = ops.flatMap((op, l) => op.kind === 'conv2d' || op.kind === 'dense' ? [g.dW[l], g.db[l]] : []);
    const worst = Math.max(maxAbs(z, ref.z), Math.abs(cceFromLogits(z, ref.y) - ref.loss), ...ours.map((v, i) => maxAbs(v, ref.grads[i])));
    check('PyTorch-exported CNN: logits and gradients match within 1e-10', worst < 1e-10, `(max abs diff ${worst.toExponential(2)}; ${ops.map(o => o.kind).join(' → ')})`);
    check('classes carried from the snippet', JSON.stringify(r.model.classes) === '["a","b","c"]');
  } }
// Keras snippet parity (channels-last kernels and the (h, w, c) flatten order are permuted by the snippet)
{ const r = parseCnnModel(JSON.stringify(kerasModel), 'keras_cnn.json');
  check('Keras snippet output parses', !!r.model, r.errors.join('; '));
  if (r.model) {
    const c = cnnForward(r.model.ops, [kref.x]);
    const worst = maxAbs(c.p, kref.p);
    check('Keras-exported CNN: probabilities match within 1e-5 (float32)', worst < 1e-5, `(max abs diff ${worst.toExponential(2)})`);
  } }
// Simple format, aliases, architecture only
{ const r = parseCnnModel(JSON.stringify({ format: 'ai-nv-cnn', name: 'arch', input: [1, 6, 6], seed: 3, layers: [{ type: 'Conv2D', filters: 2, kernel: 3 }, { type: 'MaxPooling2D' }, { type: 'Flatten' }, { type: 'Linear', units: 2, activation: 'Softmax' }] }));
  check('architecture-only upload with Keras/PyTorch layer names', !!r.model && !r.model.hadWeights && paramCount(r.model.ops) === 38, r.errors.join('; ')); }
const bad = (layers: unknown[], input: unknown = [1, 8, 8]) => parseCnnModel(JSON.stringify({ format: 'ai-nv-cnn', input, layers })).errors.join(' | ');
check('rejects RGB input', /only 1-channel/.test(bad([{ type: 'flatten' }, { type: 'dense', units: 2, activation: 'softmax' }], [3, 8, 8])));
check('rejects 9 filters', /filters: 1–8/.test(bad([{ type: 'conv2d', filters: 9 }, { type: 'flatten' }, { type: 'dense', units: 2, activation: 'softmax' }])));
check('rejects dense without flatten', /add a flatten/.test(bad([{ type: 'conv2d', filters: 2 }, { type: 'dense', units: 2, activation: 'softmax' }])));
check('rejects LSTM', /not supported in the CNN family/.test(bad([{ type: 'LSTM' }])));
check('rejects softmax before the last layer', /only allowed on the last dense/.test(bad([{ type: 'flatten' }, { type: 'dense', units: 4, activation: 'softmax' }, { type: 'dense', units: 2 }])));
check('rejects a map that shrinks below 1×1', /below 1 × 1/.test(bad([{ type: 'conv2d', filters: 1, kernel: 5 }, { type: 'conv2d', filters: 1, kernel: 5 }, { type: 'flatten' }, { type: 'dense', units: 2 }])));
check('reports weight shape with its path', /layers\[0\]\.weights: expected shape \[2, 1, 3, 3\]/.test(bad([{ type: 'conv2d', filters: 2, weights: [[[0]]], biases: [0, 0] }, { type: 'flatten' }, { type: 'dense', units: 2 }])));
check('an MLP file points to the MLP family', /MLP/.test(parseCnnModel(JSON.stringify({ format: 'ai-nv-mlp', inputDim: 2, layers: [] })).errors[0]));

// datasets
{ const header = ['label', ...Array.from({ length: 64 }, (_, i) => `p${i}`)].join(',');
  const rows = Array.from({ length: 30 }, (_, i) => [String(i % 3), ...Array.from({ length: 64 }, (_, j) => String((i * 7 + j) % 17))].join(','));
  const csv = parseImageCsv([header, ...rows, '1,' + 'x,'.repeat(63) + '1'].join('\n'), 'd.csv');
  check('CSV: label column detected', csv.csv?.labelCol === 0);
  const r = imagesFromCsv(csv.csv!, 0, 'd');
  check('CSV: 8 × 8 from 64 pixel columns, bad row skipped', r.set?.images.length === 30 && r.set.images[0].length === 8 && r.set.skipped === 1);
  const f = finalize(r.set!, { scale: true });
  check('pixels scaled by the dataset max', !!f.dataset && Math.max(...f.dataset.samples.flatMap(s => s.x.flat(2))) === 1 && f.dataset.notes.some(n => /divided by 16/.test(n)));
  check('numeric class order', JSON.stringify(f.dataset?.classes) === '["0","1","2"]'); }
check('alphabetical class order', JSON.stringify(classOrder(['dog', 'cat', 'dog'])) === '["cat","dog"]');
{ const big = { name: 'big', images: Array.from({ length: 100 }, () => [[0, 0, 0], [0, 1, 0], [0, 0, 0]]), labels: Array.from({ length: 100 }, (_, i) => String(i % 4)), skipped: 0, notes: [] };
  check('more than 64 images is rejected, not truncated', /at most 64/.test(finalize(big, { scale: false }).errors.join(' ')));
  const sub = stratifiedSubset(big, 64, 1);
  check('stratified 64-image subset keeps class balance', sub.images.length === 64 && [0, 1, 2, 3].every(k => sub.labels.filter(l => l === String(k)).length === 16) && /subset/.test(sub.name)); }
{ const r = imagesFromJson({ samples: [{ image: [[0, 1, 0], [1, 1, 1], [0, 1, 0]], label: 'plus' }, { x: { shape: [1, 3, 3], data: [1, 0, 1, 0, 1, 0, 1, 0, 1] }, y: 'cross' }] }, 'j');
  check('JSON: image/label and x/y tensor forms', r.set?.images.length === 2 && r.set.labels[1] === 'cross'); }
check('label from file name', labelFromFileName('3_a.png') === '3' && labelFromFileName('cat-01.png') === 'cat' && labelFromFileName('dir/7 x.jpg') === '7');
{ const rgba = [255, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255];
  const g = toGray(rgba, 2, 2); check('grayscale (transparent → 0)', g[0][0] === 1 && g[0][1] === 0 && g[1][0] === 0 && Math.abs(g[1][1] - 0.114) < 1e-12); }
{ const light = Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => r === 3 && c > 0 && c < 5 ? 0 : 1));
  check('dark-on-light images are detected for inversion', shouldInvert(light) && !shouldInvert(light.map(r => r.map(v => 1 - v)))); }
{ const g = Array.from({ length: 4 }, (_, r) => Array.from({ length: 4 }, (_, c) => r * 4 + c));
  const s = areaResize(g, 2, 2); check('area resize averages blocks', JSON.stringify(s) === JSON.stringify([[2.5, 4.5], [10.5, 12.5]]));
  const s3 = areaResize(g, 3, 3); check('area resize with fractional factors preserves the mean', Math.abs(s3.flat().reduce((a, b) => a + b) / 9 - 7.5) < 1e-9); }
// starter CNN + sim integration
{ const st = starterOps(8, 8, 3); check('starter CNN for 8 × 8, 3 classes', !!st.ops && paramCount(st.ops) === 4 * 9 + 4 + 36 * 3 + 3);
  const imgs = Array.from({ length: 12 }, (_, i) => { const k = i % 3; return Array.from({ length: 8 }, (_, r) => Array.from({ length: 8 }, (_, c) => (k === 0 ? r === 4 : k === 1 ? c === 4 : r === c) ? 1 : 0)); });
  const ds = finalize({ name: 'shapes', images: imgs, labels: imgs.map((_, i) => ['h', 'v', 'd'][i % 3]), skipped: 0, notes: [] }, { scale: false }).dataset!;
  const s = new CnnSim('stripes_cnn');
  check('8 × 8 data does not fit the 6 × 6 stripes CNN', !s.sizeFits(ds));
  s.loadCustom({ name: 'shapes starter', ops: st.ops!, learningRate: 0.05, seed: 1, hadWeights: false }, ds);
  check('starter loads as Custom, IDLE, epoch 0', s.presetId === 'custom' && s.state === 'IDLE' && s.epoch === 0 && s.customPreset?.name === 'Custom: shapes starter' && s.classes.join() === 'd,h,v');
  s.play(); while (s.playing && s.epoch < 400) { s.playStep(); if (s.samplesUpdatedInEpoch.length === 0 && s.datasetLoss < 0.05) break; }
  check('starter CNN trains on the uploaded data', s.datasetLoss < 0.05, `(epoch ${s.epoch}, loss ${s.datasetLoss.toFixed(4)})`);
  s.pause();
  const json = s.exportJSON(); const t = new CnnSim('stripes_cnn'); const err = t.importJSON(json);
  check('custom CNN export → import round trip', err === null && t.presetId === 'custom' && JSON.stringify(t.ops) === JSON.stringify(s.ops) && t.classes.join() === 'd,h,v' && t.N === 12, err ?? '');
  // class-count adaptation on the stripes CNN
  const four = finalize({ name: 'four', images: Array.from({ length: 8 }, () => Array.from({ length: 6 }, () => [0, 0, 1, 1, 0, 0])), labels: ['a', 'b', 'c', 'd', 'a', 'b', 'c', 'd'], skipped: 0, notes: [] }, { scale: false }).dataset!;
  const u = new CnnSim('stripes_cnn'); const convBefore = JSON.stringify(u.ops[1]);
  u.applyDataset(four);
  check('class-count change re-initialises only the last Dense layer', u.presetId === 'custom' && (u.ops.at(-1) as { outputDim: number }).outputDim === 4 && JSON.stringify(u.ops[1]) === convBefore); }

// CNN Architecture editor (§20.8)
{ const L = (xs: object[]) => xs.map((x, i) => ({ path: `Layer ${i + 1}`, ...x }) as any);
  const ok = (h: number, layers: object[]) => { const e: string[] = []; const r = buildOps([1, h, h], L(layers), 7, e); return { ops: r.ops, e }; };
  const deeper = ok(6, [{ type: 'conv2d', filters: 4, kernel: 3, padding: 'same' }, { type: 'conv2d', filters: 3, kernel: 3 }, { type: 'maxpool2d' }, { type: 'flatten' }, { type: 'dense', units: 5 }, { type: 'dense', units: 2, activation: 'softmax' }]);
  check('editor: a deeper 6 × 6 CNN validates', !!deeper.ops, deeper.e.join('; '));
  const shrink = ok(6, [{ type: 'conv2d', filters: 2, kernel: 5 }, { type: 'conv2d', filters: 2, kernel: 3 }, { type: 'flatten' }, { type: 'dense', units: 2, activation: 'softmax' }]);
  check('editor: a map that shrinks below 1 × 1 is refused', !shrink.ops && /shrinks below/.test(shrink.e.join(' ')), shrink.e.join('; '));
  const u = new CnnSim('stripes_cnn');
  u.applyArchitecture(deeper.ops!, 7);
  check('editor: Apply → Custom (edited), Epoch 0, same 16 samples and classes', u.presetId === 'custom' && u.preset.name === 'Custom: Stripes CNN (edited)' && u.N === 16 && u.classes.join() === 'horizontal bar,vertical bar' && u.epoch === 0 && u.paramCount === paramCount(deeper.ops!) && u.seed === 7);
  const d = new CnnSim('digits_cnn');
  const dig = ok(8, [{ type: 'conv2d', filters: 4, kernel: 3 }, { type: 'maxpool2d' }, { type: 'flatten' }, { type: 'dense', units: 10, activation: 'softmax' }]);
  d.applyArchitecture(dig.ops!, 3);
  check('editor: editing the pretrained digits CNN makes it trainable', d.trainable && d.presetId === 'custom' && d.preset.name === 'Custom: Digits CNN (edited)' && d.N === 20); }

if (fail) { console.log(`\n${fail} CNN upload test(s) failed`); process.exit(1); } else console.log('\nAll CNN upload tests passed');
