// v3.8 §22.5 — RNN Architecture editor: cell type, hidden size, seed and recurrent-weight scale. Vocabulary and
// classes come from the dataset. Applying draws fresh weights and loads the result as Custom (edited).
import { useState } from 'react';
import { Dialog } from '../Dialogs.tsx';
import { useRnn, Cap } from '../common.tsx';
import { rnnInit, paramCount } from '../../rnn/engine.ts';
import type { CellType } from '../../rnn/engine.ts';
import { RNN_LIMITS } from '../../rnn/sim.ts';

export function RnnArchDialog({ onClose }: { onClose: () => void }) {
  const sim = useRnn();
  const m = sim.model;
  const [cell, setCell] = useState<CellType>(m.cell);
  const [H, setH] = useState(m.H);
  const [seed, setSeed] = useState(sim.seed);
  const [scale, setScale] = useState(1);
  const spec = { cell, V: m.V, H, K: m.K };
  const apply = () => {
    const base = sim.asCustomBase(), modelName = `${base.modelName.replace(/ \(edited\)$/, '')} (edited)`;
    sim.loadCustom({ ...base, name: `Custom: ${modelName}`, modelName, hadWeights: false, seed, model: rnnInit(spec, seed, scale), samples: sim.samples, vocab: sim.vocab, classes: sim.classes, datasetName: sim.datasetName,
      whatToTry: 'Your edited architecture, with fresh weights from the seed. Press Play to train it, then step through the timesteps.' });
    sim.toast = `New architecture applied: ${cell === 'lstm' ? 'LSTM' : 'vanilla RNN'}, hidden ${H}, ${paramCount(spec)} parameters, seed ${seed}, Epoch 0. Restore Preset keeps it.`; sim.emit();
    onClose();
  };
  return <Dialog title="RNN Architecture Editor" onClose={onClose}>
    <p>One recurrent layer feeding a Dense + Softmax output at every timestep. The input size ({m.V} tokens: {sim.vocab.join(' ')}) and the {m.K} output classes come from the current dataset. Applying draws fresh weights from the seed and starts again at Epoch 0.</p>
    <table className="arch">
      <thead><tr><th>Part</th><th>Setting</th><th>Parameters</th></tr></thead>
      <tbody>
        <tr><td>Input <span className="muted">x_t</span></td><td className="muted">one-hot, {m.V} tokens (fixed by the dataset)</td><td>0</td></tr>
        <tr><td>Recurrent cell</td><td><div className="seg" role="radiogroup" aria-label="Cell type">
          <button role="radio" aria-checked={cell === 'rnn'} className={`btn mini ${cell === 'rnn' ? 'on' : ''}`} onClick={() => setCell('rnn')}>Vanilla RNN (tanh)</button>
          <button role="radio" aria-checked={cell === 'lstm'} className={`btn mini ${cell === 'lstm' ? 'on' : ''}`} onClick={() => setCell('lstm')}>LSTM</button></div>
          <label className="muted" style={{ marginLeft: 12 }}>hidden size <input aria-label="Hidden size" type="number" min={1} max={RNN_LIMITS.maxHidden} style={{ width: 52 }} value={H} onChange={e => setH(Math.max(1, Math.min(RNN_LIMITS.maxHidden, Math.round(+e.target.value || 1))))} /></label></td>
          <td>{(cell === 'lstm' ? 4 : 1) * H * (m.V + H + 1)}</td></tr>
        <tr><td>Output head</td><td className="muted">Dense + Softmax, {m.K} classes, at every timestep</td><td>{m.K * (H + 1)}</td></tr>
      </tbody>
    </table>
    <Cap>{cell === 'lstm' ? `An LSTM has four gates, each with its own weights over [x_t; h_t−1], so it has 4× the recurrent parameters of a vanilla RNN with the same hidden size.` : `A vanilla RNN has one weight matrix over [x_t; h_t−1]: ${H} × (${m.V} + ${H}) weights plus ${H} biases.`}</Cap>
    <div className="row" style={{ marginTop: 10, flexWrap: 'wrap', gap: 10 }}>
      <label className="muted">Recurrent weights <select className="num" style={{ width: 'auto' }} aria-label="Recurrent weight scale" value={scale} onChange={e => setScale(+e.target.value)}>
        <option value={1}>normal (std 1/√H)</option><option value={0.3}>small × 0.3 (shows vanishing gradients)</option><option value={2}>large × 2 (can explode)</option></select></label>
      <label className="muted">Seed <input className="num" type="number" min={1} value={seed} onChange={e => setSeed(Math.max(1, Math.floor(+e.target.value || 1)) >>> 0)} /></label>
      <button className="btn" onClick={() => setSeed(((Math.random() * 2 ** 31) >>> 0) || 1)}>New seed</button>
    </div>
    <p className="muted" style={{ marginTop: 12 }} role="status">{paramCount(spec)} parameters (now {sim.paramCount}).{cell === 'lstm' ? ' The forget-gate bias starts at 1.0, so the LSTM keeps its memory by default.' : ''}</p>
    <div className="row" style={{ justifyContent: 'flex-end', gap: 8 }}><button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={sim.playing} onClick={apply}>Apply</button></div>
  </Dialog>;
}
