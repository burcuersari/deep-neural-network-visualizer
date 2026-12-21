// v3.9 §23 — Transformer Architecture editor: blocks, heads, d_model, MLP width, seed. The vocabulary and the number
// of positions come from the dataset. Applying draws fresh weights and loads the result as Custom (edited).
import { useState } from 'react';
import { Dialog } from '../Dialogs.tsx';
import { useTf, Cap } from '../common.tsx';
import { tfInit, paramCount } from '../../tf/engine.ts';

export function TfArchDialog({ onClose }: { onClose: () => void }) {
  const sim = useTf();
  const m = sim.model;
  const [nb, setNb] = useState(m.blocks.length);
  const [d, setD] = useState(m.d);
  const [heads, setHeads] = useState(m.heads);
  const [mult, setMult] = useState(Math.round(m.dff / m.d) || 4);
  const [seed, setSeed] = useState(sim.seed);
  const Tmax = Math.max(...sim.samples.map(s => s.x.length));
  const okHeads = d % heads === 0;
  const spec = { V: m.V, d, heads, dff: d * mult, Tmax, nBlocks: nb };
  const pc = paramCount(spec);
  const block = pc - m.V * d - Tmax * d - 2 * d;
  const apply = () => {
    const base = sim.asCustomBase(), modelName = `${base.modelName.replace(/ \(edited\)$/, '')} (edited)`;
    sim.loadCustom({ ...base, name: `Custom: ${modelName}`, modelName, hadWeights: false, seed, model: tfInit(spec, seed), samples: sim.samples, vocab: sim.vocab, datasetName: sim.datasetName,
      whatToTry: 'Your edited architecture, with fresh weights from the seed. Press Play to train it, then open Attention to see where the tokens look.' });
    sim.toast = `New architecture applied: ${nb} block${nb > 1 ? 's' : ''}, d = ${d}, ${heads} head${heads > 1 ? 's' : ''}, MLP ${d} → ${d * mult}, ${pc} parameters, seed ${seed}, Epoch 0. Restore Preset keeps it.`; sim.emit();
    onClose();
  };
  const seg = <T extends number>(label: string, vals: T[], v: T, set: (x: T) => void, dis?: (x: T) => boolean) => <div className="seg" role="radiogroup" aria-label={label}>
    {vals.map(x => <button key={x} role="radio" aria-checked={v === x} disabled={dis?.(x)} className={`btn mini ${v === x ? 'on' : ''}`} onClick={() => set(x)}>{x}</button>)}</div>;
  return <Dialog title="Transformer Architecture Editor" onClose={onClose}>
    <p>A decoder-only (GPT-style) Transformer: embeddings, then {nb} block{nb > 1 ? 's' : ''} of LayerNorm → attention → (+) → LayerNorm → MLP → (+), then a final LayerNorm and the tied unembedding. The vocabulary ({m.V} tokens: {sim.vocab.join(' ')}) and the {Tmax} positions come from the current dataset. Applying draws fresh weights from the seed and starts again at Epoch 0.</p>
    <table className="arch">
      <thead><tr><th>Part</th><th>Setting</th><th>Parameters</th></tr></thead>
      <tbody>
        <tr><td>Embeddings <span className="muted">E, P</span></td><td>vector size d {seg('Model size d', [8, 16, 24, 32], d, setD)}</td><td>{m.V * d + Tmax * d}</td></tr>
        <tr><td>Blocks</td><td>{seg('Blocks', [1, 2], nb, setNb)}</td><td>{block}</td></tr>
        <tr><td>Attention heads</td><td>{seg('Heads', [1, 2, 4], heads, setHeads, h => d % h !== 0)} <span className="muted">each head has d_h = {okHeads ? d / heads : '—'}</span></td><td className="muted">in blocks</td></tr>
        <tr><td>MLP sub-layer</td><td>width × {seg('MLP width multiplier', [2, 4], mult, setMult)} <span className="muted">{d} → {d * mult} → {d}, GELU</span></td><td className="muted">in blocks</td></tr>
        <tr><td>Output</td><td className="muted">final LayerNorm, then E reused as the unembedding (no extra weights)</td><td>{2 * d}</td></tr>
      </tbody>
    </table>
    <Cap>Each block has 4 attention matrices of {d} × {d} (Q, K, V and the output), an MLP of {d} × {d * mult} and {d * mult} × {d}, two LayerNorms and the biases. More heads split the same {d} numbers into smaller pieces; they do not add parameters.</Cap>
    <div className="row" style={{ marginTop: 10, gap: 10 }}>
      <label className="muted">Seed <input className="num" type="number" min={1} value={seed} onChange={e => setSeed(Math.max(1, Math.floor(+e.target.value || 1)) >>> 0)} /></label>
      <button className="btn" onClick={() => setSeed(((Math.random() * 2 ** 31) >>> 0) || 1)}>New seed</button>
    </div>
    <p className="muted" style={{ marginTop: 12 }} role="status">{okHeads ? `${pc} parameters (now ${sim.paramCount}).` : `${heads} heads do not divide d = ${d}: pick another number of heads.`}</p>
    <div className="row" style={{ justifyContent: 'flex-end', gap: 8 }}><button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={sim.playing || !okHeads} onClick={apply}>Apply</button></div>
  </Dialog>;
}
