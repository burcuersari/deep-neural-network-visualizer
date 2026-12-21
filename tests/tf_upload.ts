// Transformer uploads (v3.9 §23): model files and sequence files.
import { parseTfModel, parseTfSeq, fitsTf } from '../src/tf/upload.ts';
import { TfSim } from '../src/tf/sim.ts';
import { tfForward, probs, tfInit } from '../src/tf/engine.ts';
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? 'PASS' : 'FAIL'} ${msg}`); if (!ok) fails++; };
const sim = new TfSim();
// 1. export → parse keeps every weight
const r = parseTfModel(sim.exportJSON(), 'x.json');
check(!!r.model && JSON.stringify(r.model.model) === JSON.stringify(sim.model) && r.model.samples.length === 8, 'schema 2.0 export parses back to the same model and dataset');
// 2. ai-nv-transformer format (what the PyTorch snippet writes)
const m = tfInit({ V: 4, d: 8, heads: 2, dff: 16, Tmax: 6, nBlocks: 2 }, 5);
const simple = { format: 'ai-nv-transformer', name: 'torch_tiny', vocab: ['a', 'b', 'c', 'd'], dModel: 8, heads: 2, dff: 16, context: 6, nBlocks: 2, E: m.E, P: m.P, blocks: m.blocks, lnf: m.lnf, learningRate: 0.1 };
const r2 = parseTfModel(JSON.stringify(simple), 'torch_tiny.json');
check(!!r2.model && r2.model.hadWeights && r2.model.samples.length === 0 && Math.abs(probs(tfForward(r2.model.model, [0, 1, 2]))[2][1] - probs(tfForward(m, [0, 1, 2]))[2][1]) < 1e-15, 'ai-nv-transformer file loads its weights exactly');
// 3. errors
const bad = (o: object, re: RegExp, what: string) => { const e = parseTfModel(JSON.stringify(o)).errors.join(' '); check(re.test(e), `${what}: "${e.slice(0, 90)}"`); };
bad({ ...simple, heads: 3 }, /heads/, 'heads must divide d');
bad({ ...simple, nBlocks: 3 }, /nBlocks/, 'at most 2 blocks');
bad({ ...simple, E: m.E.slice(0, 3) }, /E: expected shape \[4, 8\]/, 'shape check on E');
bad({ format: 'ai-nv-rnn', cell: 'rnn' }, /not a Transformer/, 'an RNN file is refused with a hint');
bad({ schemaVersion: '2.0', family: 'cnn' }, /not the Transformer family/, 'a CNN export is refused');
// 4. sequences
const s1 = parseTfSeq('ABCABCABC\nDEFDEFDEF\n', 'cyc', 3);
check(!!s1.data && s1.data.samples[0].x.length === 8 && s1.data.samples[0].mask.filter(Boolean).length === 6, 'text lines → next-token samples, scored from position 3');
const s2 = parseTfSeq('ABCDEFGHIJ\nJIHGFEDCBA\n', 'ten');
check(!!s2.data && s2.data.vocab.length === 10, 'a 10-token vocabulary is accepted (Transformer limit 12)');
const s3 = parseTfSeq('sequence,label\nAB,x\nBA,y\n', 'csv');
check(!s3.data && /sequence-to-one/.test(s3.errors.join()), 'a labelled CSV is refused with an explanation');
check(fitsTf(sim.model, s1.data!) && !fitsTf(sim.model, s2.data!), 'fitsTf checks vocabulary size and positions');
// 5. the sim loads a custom model and trains
sim.loadCustom({ ...r2.model!, vocab: s1.data!.vocab.slice(0, 4), samples: [{ x: [0, 1, 2, 3, 0], y: [1, 2, 3, 0, 1], mask: [true, true, true, true, true] }], datasetName: 't' });
sim.forwardBtn(); sim.lossBtn(); sim.backwardBtn(); sim.updateBtn();
check(sim.presetId === 'custom' && sim.stepCount === 1 && sim.ops.length === 15, 'custom 2-block model trains one step (15 ops)');
if (fails) process.exit(1);
