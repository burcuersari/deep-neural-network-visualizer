// v3.6 §20.8 — CNN Architecture editor: conv / pool layers, then Flatten, then up to one hidden Dense layer,
// then the fixed Dense + Softmax output (one unit per class). Applying draws fresh weights from the seed.
import { useMemo, useState } from 'react';
import { Dialog } from '../Dialogs.tsx';
import { useCnn, actLabel } from '../common.tsx';
import { buildOps, CNN_LIMITS } from '../../cnn/upload.ts';
import type { Layer } from '../../cnn/upload.ts';
import { shapes, paramCount } from '../../cnn/engine.ts';
import type { CnnOp } from '../../cnn/engine.ts';
import type { ActivationType } from '../../engine.ts';

type FeatRow = { type: 'conv2d' | 'maxpool2d' | 'avgpool2d'; filters: number; kernel: number; stride: number; padding: 'valid' | 'same'; activation: ActivationType };
type DenseRow = { units: number; activation: ActivationType };
const ACTS: ActivationType[] = ['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear'];
const newConv = (): FeatRow => ({ type: 'conv2d', filters: 2, kernel: 3, stride: 1, padding: 'valid', activation: 'relu' });

function rowsFrom(ops: CnnOp[]) {
  const feats: FeatRow[] = [], hidden: DenseRow[] = [];
  ops.forEach((op, l) => {
    if (op.kind === 'conv2d') feats.push({ type: 'conv2d', filters: op.filters, kernel: op.k, stride: op.stride, padding: op.padding, activation: op.activation });
    else if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') feats.push({ ...newConv(), type: op.kind });
    else if (op.kind === 'dense' && l < ops.length - 1) hidden.push({ units: op.outputDim, activation: op.activation });
  });
  return { feats, hidden };
}

/** The editor's rows → layer list → validated ops with fresh weights (or the errors). */
export function archOps(H: number, W: number, K: number, feats: FeatRow[], hidden: DenseRow[], seed: number) {
  const layers: Layer[] = [
    ...feats.map((r, i) => r.type === 'conv2d' ? { type: 'conv2d', filters: r.filters, kernel: r.kernel, stride: r.stride, padding: r.padding, activation: r.activation, path: `Layer ${i + 1}` } : { type: r.type, path: `Layer ${i + 1}` }),
    { type: 'flatten', path: 'Flatten' },
    ...hidden.map(h => ({ type: 'dense', units: h.units, activation: h.activation, path: 'Hidden Dense' })),
    { type: 'dense', units: K, activation: 'softmax', path: 'Output' },
  ];
  const errs: string[] = [];
  if (!feats.some(r => r.type === 'conv2d')) errs.push('Add at least one conv layer: without one this is not a CNN.');
  const { ops } = buildOps([1, H, W], layers, seed, errs);
  return { ops: errs.length ? undefined : ops, errors: errs };
}

export function CnnArchDialog({ onClose }: { onClose: () => void }) {
  const sim = useCnn();
  const inp = sim.ops[0];
  const [H, W] = inp.kind === 'input' ? [inp.shape[1], inp.shape[2]] : [0, 0];
  const K = sim.classes.length;
  const init = useMemo(() => rowsFrom(sim.ops), [sim]);
  const [feats, setFeats] = useState<FeatRow[]>(init.feats);
  const [hidden, setHidden] = useState<DenseRow[]>(init.hidden);
  const [seed, setSeed] = useState(sim.seed);
  const { ops, errors } = archOps(H, W, K, feats, hidden, seed);
  const sh = ops ? shapes(ops) : null;
  const shapeAt = (l: number) => sh ? `[${sh[l].join(', ')}]` : '–';
  const paramsAt = (l: number) => ops ? paramCount([ops[l]]) : null;
  const set = (i: number, p: Partial<FeatRow>) => setFeats(f => f.map((r, j) => j === i ? { ...r, ...p } : r));
  const move = (i: number, d: number) => setFeats(f => { const g = [...f]; const j = i + d; if (j < 0 || j >= g.length) return f; [g[i], g[j]] = [g[j], g[i]]; return g; });
  const convs = feats.filter(r => r.type === 'conv2d').length;
  const actSel = (v: ActivationType, on: (a: ActivationType) => void, label: string) =>
    <select aria-label={label} value={v} onChange={e => on(e.target.value as ActivationType)}>{ACTS.map(a => <option key={a} value={a}>{actLabel[a]}</option>)}</select>;
  const flatL = feats.length + 1, outL = flatL + hidden.length + 1;

  return <Dialog title="CNN Architecture Editor" onClose={onClose}>
    <p>Build the network as conv and pooling layers, then Flatten, then an optional hidden Dense layer, then the Dense + Softmax output. Limits: up to {CNN_LIMITS.maxConv} conv layers with 1–{CNN_LIMITS.maxFilters} filters, 3 × 3 or 5 × 5 kernels, 2 × 2 pooling, and at most {CNN_LIMITS.maxFlat} values after Flatten. The input size ({H} × {W}) and the {K} output classes come from the current dataset. Applying draws fresh weights from the seed (He for ReLU and Leaky ReLU, Xavier otherwise) and starts again at Epoch 0.</p>
    <table className="arch cnnarch">
      <thead><tr><th>Layer</th><th>Type</th><th>Settings</th><th>Activation</th><th>Output shape</th><th>Params</th><th /></tr></thead>
      <tbody>
        <tr><td>0</td><td>Input</td><td className="muted">fixed by the dataset</td><td /><td><code>{`[1, ${H}, ${W}]`}</code></td><td>0</td><td /></tr>
        {feats.map((r, i) => <tr key={i}>
          <td>{i + 1}</td>
          <td><select aria-label={`Layer ${i + 1} type`} value={r.type} onChange={e => set(i, { type: e.target.value as FeatRow['type'] })}>
            <option value="conv2d">Conv</option><option value="maxpool2d">MaxPool 2×2</option><option value="avgpool2d">AvgPool 2×2</option></select></td>
          <td>{r.type === 'conv2d' ? <span className="set">
            <label className="muted">filters <input aria-label={`Layer ${i + 1} filters`} type="number" min={1} max={CNN_LIMITS.maxFilters} style={{ width: 48 }} value={r.filters} onChange={e => set(i, { filters: Math.max(1, Math.min(CNN_LIMITS.maxFilters, Math.round(+e.target.value || 1))) })} /></label>
            <select aria-label={`Layer ${i + 1} kernel`} value={r.kernel} onChange={e => set(i, { kernel: +e.target.value })}><option value={3}>3 × 3</option><option value={5}>5 × 5</option></select>
            <select aria-label={`Layer ${i + 1} stride`} value={r.stride} onChange={e => set(i, { stride: +e.target.value })}><option value={1}>stride 1</option><option value={2}>stride 2</option></select>
            <select aria-label={`Layer ${i + 1} padding`} value={r.padding} onChange={e => set(i, { padding: e.target.value as FeatRow['padding'] })}><option value="valid">valid</option><option value="same">same</option></select>
          </span> : <span className="muted">2 × 2 window, stride 2</span>}</td>
          <td>{r.type === 'conv2d' ? actSel(r.activation, a => set(i, { activation: a }), `Layer ${i + 1} activation`) : null}</td>
          <td><code>{shapeAt(i + 1)}</code></td><td>{paramsAt(i + 1) ?? '–'}</td>
          <td className="row" style={{ gap: 4 }}>
            <button className="btn mini" aria-label={`Move layer ${i + 1} up`} disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
            <button className="btn mini" aria-label={`Move layer ${i + 1} down`} disabled={i === feats.length - 1} onClick={() => move(i, 1)}>↓</button>
            <button className="btn mini" onClick={() => setFeats(f => f.filter((_, j) => j !== i))}>Remove</button>
          </td>
        </tr>)}
        <tr><td>{flatL}</td><td>Flatten</td><td className="muted">channel-major (c, h, w)</td><td /><td><code>{shapeAt(flatL)}</code></td><td>0</td><td /></tr>
        {hidden.map((h, i) => <tr key={`d${i}`}>
          <td>{flatL + 1 + i}</td><td>Dense</td>
          <td><label className="muted">units <input aria-label="Hidden dense units" type="number" min={1} max={CNN_LIMITS.maxUnits} style={{ width: 48 }} value={h.units} onChange={e => setHidden([{ ...h, units: Math.max(1, Math.min(CNN_LIMITS.maxUnits, Math.round(+e.target.value || 1))) }])} /></label></td>
          <td>{actSel(h.activation, a => setHidden([{ ...h, activation: a }]), 'Hidden dense activation')}</td>
          <td><code>{shapeAt(flatL + 1 + i)}</code></td><td>{paramsAt(flatL + 1 + i) ?? '–'}</td>
          <td><button className="btn mini" onClick={() => setHidden([])}>Remove</button></td>
        </tr>)}
        <tr><td>{outL}</td><td>Dense + Softmax</td><td className="muted">{K} units, one per class</td><td className="muted">Softmax</td><td><code>{shapeAt(outL)}</code></td><td>{paramsAt(outL) ?? '–'}</td><td /></tr>
      </tbody>
    </table>
    <div className="row" style={{ marginTop: 10, flexWrap: 'wrap', gap: 8 }}>
      <button className="btn" disabled={convs >= CNN_LIMITS.maxConv || feats.length >= 6} onClick={() => setFeats(f => [...f, newConv()])}>+ Conv layer</button>
      <button className="btn" disabled={feats.length >= 6} onClick={() => setFeats(f => [...f, { ...newConv(), type: 'maxpool2d' }])}>+ Pooling layer</button>
      <button className="btn" disabled={hidden.length >= CNN_LIMITS.maxDense - 1} onClick={() => setHidden([{ units: 8, activation: 'relu' }])}>+ Hidden Dense layer</button>
    </div>
    <div className="row" style={{ marginTop: 10, minHeight: 22 }} role="status">
      {errors.length ? <span style={{ color: 'var(--bwd)' }}>{errors[0]}</span>
        : <span className="muted">{paramCount(ops!)} parameters (now {sim.paramCount}).{!sim.trainable ? ' The pretrained weights are replaced, so this network starts untrained and the training buttons switch on.' : ''}</span>}
    </div>
    <div className="row" style={{ marginTop: 12, flexWrap: 'wrap' }}>
      <label className="muted">Seed <input className="num" type="number" min={1} value={seed} onChange={e => setSeed(Math.max(1, Math.floor(+e.target.value || 1)) >>> 0)} /></label>
      <button className="btn" onClick={() => setSeed(((Math.random() * 2 ** 31) >>> 0) || 1)}>New seed</button>
      <span style={{ flex: 1 }} />
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={!ops || sim.playing} onClick={() => { sim.applyArchitecture(ops!, seed); onClose(); }}>Apply</button>
    </div>
  </Dialog>;
}
