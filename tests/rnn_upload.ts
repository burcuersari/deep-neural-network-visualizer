// v3.8 §22: RNN uploads (sequence files, model files, PyTorch snippet), export/import and the starter model.
import { parseSeqText, parseRnnModel, fitsModel, starterModel } from '../src/rnn/upload.ts';
import { rnnForward } from '../src/rnn/engine.ts';
import { RnnSim } from '../src/rnn/sim.ts';
import snip from '../fixtures/rnn_snippet_ref.json' with { type: 'json' };

let fail = 0;
const check = (name: string, ok: boolean, info = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${info}`); if (!ok) fail++; };

// text lines → next-token task
const lines = parseSeqText('ABCABCABC\nBCABCABCA\nCABCABCAB\n', 'abc', 3);
const d = lines.data!;
check('text lines: next-token task, vocab A B C', !!d && d.task === 'next_token' && d.vocab.join('') === 'ABC' && d.classes.join('') === 'ABC', lines.errors.join('; '));
check('text lines: x = tokens[0..n−2], y = tokens[1..]', d.samples[0].x.join() === '0,1,2,0,1,2,0,1' && d.samples[0].y.join() === '1,2,0,1,2,0,1,2');
check('text lines: targets before step 3 are not scored', d.samples[0].mask.slice(0, 2).every(m => !m) && d.samples[0].mask.slice(2).every(Boolean));
check('space-separated tokens', parseSeqText('sun rain sun\nrain sun rain', 'w').data?.vocab.join() === 'rain,sun');
// CSV → seq-to-one
const csv = parseSeqText('sequence,label\nAAB,yes\nBBA,no\nABA,yes\n', 'lab').data!;
check('CSV: sequence-to-one, only the last step scored', csv.task === 'seq_to_one' && csv.classes.join() === 'no,yes' && csv.samples.every(s => s.mask.filter(Boolean).length === 1 && s.mask[s.mask.length - 1]));
// JSON
const js = parseSeqText(JSON.stringify({ samples: [{ x: ['A', 'B', 'A'], y: ['B', 'A', 'B'] }, { x: ['B', 'A', 'B'], y: ['A', 'B', 'A'] }] }), 'j').data;
check('JSON samples with string tokens', !!js && js.samples.length === 2 && js.vocab.join() === 'A,B');
// limits
check('rejects 9 different tokens', !!parseSeqText('ABCDEFGHI\nABCDEFGHI', 'big').errors.find(e => /vocabulary/.test(e)));
check('rejects a 20-step sequence', !!parseSeqText('ABABABABABABABABABABA', 'long').errors.find(e => /2–12/.test(e)));
check('rejects GRU models', !!parseRnnModel(JSON.stringify({ format: 'ai-nv-rnn', cell: 'gru', vocab: ['A', 'B'], hidden: 4 })).errors.find(e => /GRU/.test(e)));
check('rejects bidirectional models', parseRnnModel(JSON.stringify({ format: 'ai-nv-rnn', cell: 'rnn', vocab: ['A', 'B'], hidden: 4, bidirectional: true })).errors.length > 0);
check('rejects an MLP file with a clear message', !!parseRnnModel(JSON.stringify({ layers: [] })).errors.find(e => /not an RNN/.test(e)));
const noW = parseRnnModel(JSON.stringify({ format: 'ai-nv-rnn', cell: 'lstm', vocab: ['A', 'B', 'C'], hidden: 5, seed: 4 }));
check('a file without weights is drawn from its seed', !!noW.model && !noW.model.hadWeights && noW.model.model.H === 5 && noW.model.model.lstm!.f.b.every(v => v === 1));

// PyTorch snippet → our forward pass matches torch's logits
for (const cell of ['rnn', 'lstm'] as const) {
  const f = (snip as any)[cell];
  const r = parseRnnModel(JSON.stringify(f.file), `${cell}.json`);
  if (!r.model) { check(`snippet ${cell}: parses`, false, r.errors.join('; ')); continue; }
  const c = rnnForward(r.model.model, f.seq);
  let mx = 0; c.steps.forEach((st, t) => st.logits.forEach((v, k) => { mx = Math.max(mx, Math.abs(v - f.logits[t][k])); }));
  check(`PyTorch snippet (nn.${cell === 'rnn' ? 'RNN' : 'LSTM'}, bias_ih + bias_hh): logits match torch within 1e-10`, mx < 1e-10, `(max abs diff ${mx.toExponential(2)})`);
}

// dataset fit, starter, training
const sim = new RnnSim('rnn_cycle');
check('ABC data does not fit the 6-token cycle RNN', !fitsModel(sim.model, d));
const st = starterModel(d, 'rnn', 8, 1);
sim.loadCustom({ ...sim.asCustomBase(), name: 'Custom: abc starter', modelName: 'abc starter', model: st, hadWeights: false, seed: 1, learningRate: 0.2, vocab: d.vocab, classes: d.classes, samples: d.samples, datasetName: d.name, task: d.task });
check('starter loads as Custom, IDLE, epoch 0', sim.presetId === 'custom' && sim.state === 'IDLE' && sim.epoch === 0 && sim.N === 3);
sim.setSpeed('fast'); sim.play();
for (let i = 0; i < 400 && sim.playing && sim.datasetLoss >= 0.05; i++) sim.tick(1e9, 50);
sim.pause();
check('starter RNN trains on the uploaded data', sim.datasetLoss < 0.05, `(epoch ${sim.epoch}, loss ${sim.datasetLoss.toFixed(4)})`);
// export → import round trip
const text = sim.exportJSON();
const sim2 = new RnnSim('lstm_memory');
const err = sim2.importJSON(text, parseRnnModel);
check('custom RNN export → import round trip', err === null && JSON.stringify(sim2.model) === JSON.stringify(sim.model) && sim2.N === 3 && sim2.vocab.join('') === 'ABC', err ?? '');
// a weights-only model file keeps the current dataset when it fits
const bare = JSON.parse(text); delete bare.dataset;
const sim3 = new RnnSim('rnn_cycle');
const e3 = sim3.importJSON(JSON.stringify(bare), parseRnnModel);
check('a model file without sequences is refused when it does not fit the current data', typeof e3 === 'string' && /no sequences/.test(e3));
// editing a token switches to a custom dataset
const sim4 = new RnnSim('rnn_cycle'); sim4.doForward(); sim4.editToken(3, 0);
check('editing x_t → custom dataset, FORWARDED, epoch 0', sim4.customData && sim4.state === 'FORWARDED' && sim4.sample.x[3] === 0 && sim4.sample.y[2] === 0);

if (fail) { console.log(`${fail} RNN upload test(s) failed`); process.exit(1); } else console.log('All RNN upload tests passed');
