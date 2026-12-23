import { parseModel, parseDataFile, defaultRoles, suggestScaleInputs, buildDataset, columnIsNumeric, LIMITS, SNIPPET_TORCH, SNIPPET_KERAS } from '../upload.ts';
import type { ParsedModel, Table, Role } from '../upload.ts';
import type { DatasetConfig } from '../presets.ts';
import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { useSim, useActive, actLabel, Toggle } from './common.tsx';
import { CnnSim } from '../cnn/sim.ts';
import { RnnSim } from '../rnn/sim.ts';
import { parseRnnModel } from '../rnn/upload.ts';
import { TfSim } from '../tf/sim.ts';
import type { ActivationType, BiasInitType, InitType } from '../engine.ts';

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    ref.current?.focus();
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    window.addEventListener('keydown', k, true);
    return () => { window.removeEventListener('keydown', k, true); prev?.focus?.(); };
  }, [onClose]);
  return <div className="scrim" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div className="dlg" role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} ref={ref}>
      <button className="btn x" onClick={onClose} aria-label="Close">✕</button>
      <h2>{title}</h2>{children}
    </div>
  </div>;
}

type Row = { dim: number; activation: ActivationType; initialization: InitType; biasInit: BiasInitType };
export function ArchDialog({ onClose }: { onClose: () => void }) {
  const sim = useSim();
  const [hidden, setHidden] = useState<Row[]>(sim.layers.slice(0, -1).map(L => ({ dim: L.outputDim, activation: L.activation, initialization: L.initialization, biasInit: L.biasInit })));
  const outL = sim.layers[sim.layers.length - 1];
  const [out, setOut] = useState<Omit<Row, 'dim'>>({ activation: outL.activation, initialization: outL.initialization, biasInit: outL.biasInit });
  const [seed, setSeed] = useState(sim.seed);
  const set = (i: number, p: Partial<Row>) => setHidden(h => h.map((r, j) => j === i ? { ...r, ...p } : r));
  const acts = ['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear'] as ActivationType[];
  const inits = ['auto', 'he', 'xavier', 'uniform'] as InitType[];
  const biasCell = (v: BiasInitType, onChange: (v: BiasInitType) => void) => <span className="row" style={{ gap: 4 }}>
    <select value={v === 'auto' ? 'auto' : 'num'} onChange={e => onChange(e.target.value === 'auto' ? 'auto' : 0)}><option value="auto">auto</option><option value="num">value</option></select>
    {v !== 'auto' && <input type="number" step={0.1} min={-100} max={100} style={{ width: 70 }} value={v} onChange={e => { const n = +e.target.value; if (Number.isFinite(n) && n >= -100 && n <= 100) onChange(n); }} />}
  </span>;
  return <Dialog title="Architecture Editor" onClose={onClose}>
    <p>Up to 6 layers (1 input + 4 hidden + 1 output) and 16 neurons per layer. The input and output sizes come from the dataset. Applying re-draws weights from the seed (He for ReLU/Leaky ReLU, Xavier otherwise, unless you pick one) and starts a fresh Epoch 0.</p>
    <table className="arch">
      <thead><tr><th>Layer</th><th>Neurons</th><th>Activation</th><th>Init</th><th>Bias init</th><th /></tr></thead>
      <tbody>
        <tr><td>Layer 0 · Input</td><td>{sim.inputDim}</td><td colSpan={4} className="muted">fixed by the dataset</td></tr>
        {hidden.map((r, i) => <tr key={i}>
          <td>Layer {i + 1} · Hidden</td>
          <td><input type="number" min={1} max={16} style={{ width: 60 }} value={r.dim} onChange={e => set(i, { dim: Math.max(1, Math.min(16, Math.round(+e.target.value || 1))) })} /></td>
          <td><select value={r.activation} onChange={e => set(i, { activation: e.target.value as ActivationType })}>{acts.map(a => <option key={a} value={a}>{actLabel[a]}</option>)}</select></td>
          <td><select value={r.initialization} onChange={e => set(i, { initialization: e.target.value as InitType })}>{inits.map(a => <option key={a}>{a}</option>)}</select></td>
          <td>{biasCell(r.biasInit, v => set(i, { biasInit: v }))}</td>
          <td><button className="btn mini" onClick={() => setHidden(h => h.filter((_, j) => j !== i))}>Remove</button></td>
        </tr>)}
        <tr><td>Layer {hidden.length + 1} · Output</td><td>{sim.dataset.samples[0].y.length}</td>
          <td><select value={out.activation} onChange={e => setOut({ ...out, activation: e.target.value as ActivationType })}>{acts.map(a => <option key={a} value={a}>{actLabel[a]}</option>)}</select></td>
          <td><select value={out.initialization} onChange={e => setOut({ ...out, initialization: e.target.value as InitType })}>{inits.map(a => <option key={a}>{a}</option>)}</select></td>
          <td>{biasCell(out.biasInit, v => setOut({ ...out, biasInit: v }))}</td><td /></tr>
      </tbody>
    </table>
    <div className="row" style={{ marginTop: 12, flexWrap: 'wrap' }}>
      <button className="btn" disabled={hidden.length >= 4} onClick={() => setHidden(h => [...h, { dim: 4, activation: 'relu', initialization: 'auto', biasInit: 'auto' }])}>+ Add hidden layer</button>
      <label className="muted">Seed <input className="num" type="number" min={0} value={seed} onChange={e => setSeed(Math.max(0, Math.floor(+e.target.value || 0)) >>> 0)} /></label>
      <button className="btn" onClick={() => setSeed((Math.random() * 2 ** 31) >>> 0)}>New seed</button>
      <span style={{ flex: 1 }} />
      <button className="btn primary" onClick={() => { sim.applyArchitecture({ hidden, output: out, seed }); onClose(); }}>Apply</button>
    </div>
  </Dialog>;
}

export function JsonDialog({ onClose }: { onClose: () => void }) {
  const sim = useActive();
  const cnn = sim instanceof CnnSim, rnn = sim instanceof RnnSim, tf = sim instanceof TfSim;
  const [text, setText] = useState(sim.exportJSON());
  const [msg, setMsg] = useState<string | null>(null);
  return <Dialog title="Export / Import JSON" onClose={onClose}>
    {tf ? <p>This is the current Transformer (schemaVersion "2.0", family "transformer"): the token and positional embeddings, every block (LayerNorm γ and β, W_Q, W_K, W_V, W_O, the MLP) and the final LayerNorm, plus the vocabulary and the sequences. Copy it to save your work, or paste a file and press Import. Imports are checked against the Transformer limits (vocabulary ≤ 12, d ≤ 32, 1–4 heads that divide d, 1–2 blocks, MLP width ≤ 128, ≤ 12 positions) and land at Epoch 0.</p>
      : rnn ? <p>This is the current RNN (schemaVersion "2.0", family "rnn"): the cell type, every weight matrix (for an LSTM one per gate f, i, g, o), the output layer, the vocabulary and the sequences. Copy it to save your work, or paste a file and press Import. Imports are checked against the RNN limits (vanilla RNN or LSTM, vocabulary ≤ 8, hidden ≤ 16, 2–8 classes, sequences of 2–12 steps) and land at Epoch 0.</p>
      : cnn ? <p>This is the current CNN as an op graph (schemaVersion "2.0"): every op with its shape, attributes and weights, plus the dataset. Copy it to save your work, or paste a file and press Import. Imports are checked against the CNN limits (1-channel input ≤ 16 × 16, ≤ 3 conv layers, ≤ 8 filters, 3 × 3 or 5 × 5 kernels, ≤ 2 dense layers, Dense + Softmax output) and land at Epoch 0.</p>
      : <p>This is the current network (schemaVersion "1.1"). Copy it to save your work, or paste a file here and press Import. Imports are validated for shapes, the 6 × 16 limits and finite values, and land at Epoch 0.</p>}
    <textarea value={text} onChange={e => setText(e.target.value)} aria-label="Network JSON" spellCheck={false} />
    <div className="row" style={{ marginTop: 10 }}>
      <button className="btn" onClick={async () => { try { await navigator.clipboard.writeText(text); setMsg('Copied to the clipboard.'); } catch { setMsg('Copy was blocked; select the text and copy it by hand.'); } }}>Copy</button>
      <button className="btn" onClick={() => { setText(sim.exportJSON()); setMsg(null); }}>Refresh from current network</button>
      <span style={{ flex: 1 }} />
      <button className="btn primary" onClick={() => { const err = sim instanceof RnnSim ? sim.importJSON(text, parseRnnModel) : sim.importJSON(text); if (err) setMsg(`Import failed: ${err}`); else onClose(); }}>Import</button>
    </div>
    {msg && <p role="status" style={{ color: msg.startsWith('Import failed') ? 'var(--bad)' : undefined }}>{msg}</p>}
  </Dialog>;
}

export function GuideDialog({ onClose }: { onClose: () => void }) {
  return <Dialog title="How to use the Deep Neural Network Visualizer" onClose={onClose}>
    <p>A neural network is a stack of layers of numbers. This tool runs a tiny one in your browser so you can watch every number change as it learns. Nothing is pre-drawn: every value on screen is computed live.</p>
    <h3>Try this in five minutes</h3>
    <ol>
      <li>With <b>XOR Convergence</b> selected, press <b>Forward</b>, <b>Loss</b>, <b>Backward</b> and <b>Update Weights</b> in turn. That is one training step.</li>
      <li>Prefer to go slowly? Choose <b>By layer</b> next to the speeds. A frame marks the current layer (blue input, orange hidden, pink output). Each <b>Next ▶</b> moves it one layer to the right and calculates that layer; click the framed layer to see the calculation. At the output, Next trains on the sample and starts the next one. <b>◀ Back</b> moves back.</li>
      <li>Press <b>Play</b> with speed <b>10x</b>. Watch the Loss Function chart at the bottom fall below the dashed 0.01 line.</li>
      <li>Click <b>Layer 1</b>. It pins to the left edge. Hover a cell of <i>z</i> in Module C to see exactly which weights and inputs produced it.</li>
      <li>Switch to <b>Dying ReLU Demo</b> and press Play. It pauses the moment a neuron "dies"; open Layer 1 and read Module D to see the update that killed it.</li>
    </ol>
    <h3>Convolutional networks (CNN)</h3>
    <p>Choose <b>CNN</b> in the Model menu. <b>Stripes CNN</b> learns to tell horizontal from vertical bars: press Play, then open <b>Conv 1</b> and watch each 3 × 3 filter turn into an edge detector. Hover any output pixel to see the input patch (the receptive field), the kernel and the dot product that made it; switch to <b>Unrolled (im2col)</b> to see the same convolution as one matrix multiplication. <b>Digits CNN</b> is pretrained: draw a digit on the Input layer and follow it through the feature maps to the probabilities <i>p</i>. To change the network itself, press <b>Architecture…</b>: add, remove or reorder conv and pooling layers, pick filters, kernel size, stride and padding, and see each layer’s output shape before you apply.</p>
    <h3>Recurrent networks (RNN, LSTM)</h3>
    <p>Choose <b>RNN</b> in the Model menu. An RNN reads a sequence one token at a time and carries a memory, the hidden state <i>h</i>, from one step to the next. <b>RNN Cycle</b> learns to continue repeating letter patterns: press Play, then use the <b>Unrolled</b> view to see one copy of the cell per timestep, all sharing the same weights. Click a timestep (or press [ and ]) to see what the cell computes there. <b>RNN Vanishing Demo</b> must remember the first token for 9 steps: press Forward, Loss, Backward and read the gradient-through-time chart, which falls by a factor of thousands before it reaches step 1. <b>LSTM Memory</b> solves the same task with gates that decide what to keep. <b>Architecture…</b> switches between a vanilla RNN and an LSTM and sets the hidden size.</p>
    <h3>Transformers</h3>
    <p>Choose <b>Transformer</b> in the Model menu. A Transformer reads the whole sequence at once. Every token becomes a vector (its <b>embedding</b> plus a <b>position</b> vector), and <b>attention</b> lets each token look back at the earlier tokens and copy what it needs. <b>Tiny LM Cycle</b> learns to continue repeating letter patterns: press Play, then click <b>Attention</b> and pick a head to see which earlier token each position looks at. The greyed triangle is the causal mask: a token can never look at the future. Each column on the canvas is one step of the calculation, and each row is one token travelling through the network. <b>Architecture…</b> sets the number of blocks, heads, the vector size <i>d</i> and the MLP width.</p>
    <h3>Use your own model and data</h3>
    <p>Press <b>Upload…</b> (or drop a file on the canvas). Upload a dataset as a CSV file with a header row, choose which columns are inputs and which is the target, and train any network on it. Upload a model exported from this tool, or from PyTorch or Keras with the snippet shown in the dialog, and train it here step by step. Files never leave your browser.</p>
    <h3>Words you will see</h3>
    <dl className="gloss">
      <dt>Neuron <i>a</i></dt><dd>One number in a layer. Layer 0 holds the input <i>a</i>⁽⁰⁾; the last layer's value is the network's answer.</dd>
      <dt>Weights <i>W</i>, bias <i>b</i></dt><dd>The adjustable numbers on the lines (green = positive, purple = negative, thicker = larger). Learning means changing these.</dd>
      <dt>Forward pass</dt><dd>Each layer computes <i>z = W a + b</i>, then an activation function <i>a = f(z)</i>, from left to right (blue particles).</dd>
      <dt>Loss <i>L</i></dt><dd>How wrong the output is compared with the target <i>y</i>. Smaller is better.</dd>
      <dt>Backpropagation</dt><dd>The chain rule, run right to left (orange particles), giving each weight its gradient ∂L/∂W: which direction makes the loss bigger.</dd>
      <dt>Gradient descent</dt><dd>Step every weight a little against its gradient: <i>W ← W − η ∂L/∂W</i>. η is the learning rate slider.</dd>
      <dt>Epoch</dt><dd>One pass over every sample in the dataset. This tool updates after each single sample (batch size 1).</dd>
      <dt>Dead neuron</dt><dd>A ReLU neuron whose <i>z</i> is ≤ 0 for every sample: it always outputs 0 and gets no gradient, so it can never recover.</dd>
      <dt>Convolution, kernel <i>W</i></dt><dd>A small grid of weights slid over the image. Each output pixel is the dot product of the kernel with the patch under it, plus a bias. Here, as in PyTorch, the kernel is not flipped (cross-correlation).</dd>
      <dt>Feature map, filter</dt><dd>The image a filter produces. Each filter has its own kernel, so a layer with 2 filters makes 2 maps.</dd>
      <dt>Pooling, Flatten</dt><dd>Max pooling keeps the largest value of each 2 × 2 window; Flatten lines the maps up into one vector for the Dense layer.</dd>
      <dt>Softmax <i>p</i>, cross-entropy</dt><dd>Softmax turns the scores <i>z</i> into probabilities that sum to 1 (yellow). The loss is <i>L</i> = −ln <i>p<sub>y</sub></i>: small when the right class is likely.</dd>
      <dt>Hidden state <i>h<sub>t</sub></i>, timestep <i>t</i></dt><dd>The RNN's memory after reading token <i>t</i>: <i>h<sub>t</sub></i> = tanh(<i>W<sub>xh</sub> x<sub>t</sub></i> + <i>W<sub>hh</sub> h<sub>t−1</sub></i> + <i>b</i>). The same weights are used at every step.</dd>
      <dt>BPTT, vanishing gradient</dt><dd>Backpropagation through time runs the chain rule backwards over the steps. Each step multiplies the gradient by <i>W<sub>hh</sub></i> and a tanh slope, so it can shrink to almost nothing (vanishing) or blow up (exploding). Gradient clipping caps its size.</dd>
      <dt>LSTM gates <i>f, i, o</i>, cell state <i>c</i></dt><dd>Numbers between 0 (closed) and 1 (open). The forget gate <i>f</i> decides how much of the cell state to keep, the input gate <i>i</i> how much new information to write, and the output gate <i>o</i> how much to show in <i>h</i>.</dd>
      <dt>Embedding, positional embedding</dt><dd>A learned vector for every token (one row of the matrix <i>E</i>) and one for every position (a row of <i>P</i>). The Transformer adds them, so it knows both what the token is and where it is.</dd>
      <dt>Attention <i>Q, K, V</i>, head</dt><dd>Each token makes a query <i>Q</i> (what am I looking for?), a key <i>K</i> (what do I contain?) and a value <i>V</i> (what do I pass on?). The scores <i>QK</i>ᵀ/√<i>d<sub>h</sub></i> go through Softmax to give attention weights (each row sums to 1), and the output is the weighted sum of the values. Several heads do this side by side with their own weights.</dd>
      <dt>Causal mask</dt><dd>Hides the future: a token may only attend to itself and the tokens before it, so the model cannot cheat when it predicts the next token.</dd>
      <dt>LayerNorm, residual (+)</dt><dd>LayerNorm rescales each token's vector to mean 0 and variance 1, then applies a learned scale γ and shift β. The residual connection adds a sub-layer's output back onto its input, so information (and the gradient) can flow straight through.</dd>
      <dt>GELU, temperature, top-k</dt><dd>GELU is the smooth activation used in the MLP sub-layer. When generating text, the temperature τ flattens (τ &gt; 1) or sharpens (τ &lt; 1) the probabilities, and top-k keeps only the k most likely tokens before drawing one.</dd>
      <dt>Saturated</dt><dd>A Sigmoid/Tanh neuron stuck on a flat part of its curve, where its slope is below 0.01, so it learns very slowly.</dd>
    </dl>
    <h3>Keyboard</h3>
    <p>Tab moves between regions; arrow keys move between neurons or matrix cells; Enter opens a layer; [ and ] (or PageUp/PageDown) step to the previous/next layer (in an RNN, the previous/next timestep; in a Transformer, the previous/next op); Esc zooms back out (so does the ✕ on the pinned layer view, or a click on empty space in it). Shortcuts are ignored while you type in a field.</p>
    <h3>About</h3>
    <p>Built from the Deep Neural Network Visualizer specification v3.9. This release covers the multilayer perceptron (MLP), convolutional (CNN), recurrent (RNN, LSTM) and Transformer families. The GPT-2 Small Explorer (Phase 5b) follows later. The Digits CNN was trained on the UCI “Optical Recognition of Handwritten Digits” data set (E. Alpaydin, C. Kaynak, 1998; CC BY 4.0). Colours use the colour-blind-safe Okabe-Ito palette. Works best on a desktop screen at least 1280 px wide.</p>
  </Dialog>;
}

// ---------------- v3.5 §19: Upload dialog

export type UploadTab = 'model' | 'data';
export const looksLikeModel = (text: string) => { try { const d = JSON.parse(text); return !!d && !Array.isArray(d) && Array.isArray(d.layers); } catch { return false; } };

export function DropZone({ accept, label, onFile }: { accept: string; label: string; onFile: (f: File) => void }) {
  const inp = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return <>
    <button className="drop" data-over={over} onClick={() => inp.current?.click()}
      onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={e => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) onFile(f); }}>
      <b>{label}</b><span>Drop a file here, or click to choose one ({accept})</span>
    </button>
    <input ref={inp} type="file" accept={accept} hidden onChange={e => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ''; }} />
  </>;
}
export function Snippet({ title, code }: { title: string; code: string }) {
  const [ok, setOk] = useState(false);
  return <details className="snip"><summary>{title}</summary>
    <button className="btn mini" style={{ float: 'right' }} onClick={async () => { try { await navigator.clipboard.writeText(code); setOk(true); } catch { setOk(false); } }}>{ok ? 'Copied' : 'Copy'}</button>
    <pre className="code">{code}</pre></details>;
}

export function UploadDialog({ onClose, initial }: { onClose: () => void; initial?: { file: File; tab: UploadTab } }) {
  const sim = useSim();
  const [tab, setTab] = useState<UploadTab>(initial?.tab ?? 'model');
  const [model, setModel] = useState<{ m?: ParsedModel; errors: string[]; file: string } | null>(null);
  const [data, setData] = useState<{ file: string; errors: string[]; ds?: DatasetConfig; table?: Table } | null>(null);
  const [roles, setRoles] = useState<Role[]>([]);
  const [scaleIn, setScaleIn] = useState(false);
  const [scaleOut, setScaleOut] = useState(false);

  const readModel = async (f: File) => {
    if (f.size > LIMITS.maxBytes) { setModel({ errors: ['The file is larger than 1 MB.'], file: f.name }); return; }
    const r = parseModel(await f.text(), f.name); setModel({ m: r.model, errors: r.errors, file: f.name }); setTab('model');
  };
  const readData = async (f: File) => {
    if (f.size > LIMITS.maxBytes) { setData({ errors: ['The file is larger than 1 MB.'], file: f.name }); return; }
    const r = parseDataFile(await f.text(), f.name);
    if (!r.data) { setData({ errors: r.errors, file: f.name }); setTab('data'); return; }
    if (r.data.kind === 'samples') setData({ ds: { ...r.data.dataset, name: r.data.dataset.name || f.name }, errors: [], file: f.name });
    else { const t = r.data.table, ro = defaultRoles(t); setRoles(ro); setScaleIn(suggestScaleInputs(t, ro)); setScaleOut(false); setData({ table: t, errors: [], file: f.name }); }
    setTab('data');
  };
  useEffect(() => { if (initial) (initial.tab === 'model' ? readModel : readData)(initial.file); /* eslint-disable-next-line */ }, []);

  const built = data?.table ? buildDataset(data.table, roles, { scaleInputs: scaleIn, scaleTargets: scaleOut, name: data.file.replace(/\.[^.]+$/, '') }) : null;
  const userDs: DatasetConfig | undefined = data?.ds ?? built?.dataset;
  const m = model?.m;
  const outOf = (layers: { outputDim: number }[]) => layers[layers.length - 1].outputDim;
  const fits = (ds: DatasetConfig | undefined, inD: number, outD: number) => !!ds && ds.samples[0].x.length === inD && ds.samples[0].y.length === outD;
  // dataset for a staged model: uploaded data > the model's own > the current one
  const dsForModel = m ? (fits(userDs, m.inputDim, outOf(m.layers)) ? userDs : fits(m.dataset, m.inputDim, outOf(m.layers)) ? m.dataset : fits(sim.dataset, m.inputDim, outOf(m.layers)) ? sim.dataset : undefined) : undefined;
  const curFits = userDs ? sim.datasetFits(userDs) : false;
  const sigOut = m ? m.layers[m.layers.length - 1].activation === 'sigmoid' : sim.layers[sim.layers.length - 1].activation === 'sigmoid';

  const loadModel = () => { if (m && dsForModel) { sim.loadCustom(m, dsForModel); onClose(); } };
  const useData = () => { if (userDs) { sim.applyDataset(userDs); onClose(); } };
  const summary = (L: { inputDim: number; outputDim: number }[]) => `${[L[0].inputDim, ...L.map(l => l.outputDim)].join(' → ')} MLP, ${L.reduce((s, l) => s + l.inputDim * l.outputDim + l.outputDim, 0)} parameters`;

  return <Dialog title="Upload your own model or dataset" onClose={onClose}>
    <p className="muted" style={{ fontSize: 13 }}>Files are read only in your browser. Nothing is sent anywhere or saved: reloading the page clears uploads, so use Export to keep your work. Uploads work for the MLP family.</p>
    <div className="tabs" role="tablist">
      <button role="tab" aria-selected={tab === 'model'} className={`btn ${tab === 'model' ? 'on' : ''}`} onClick={() => setTab('model')}>Model</button>
      <button role="tab" aria-selected={tab === 'data'} className={`btn ${tab === 'data' ? 'on' : ''}`} onClick={() => setTab('data')}>Dataset</button>
    </div>
    {tab === 'model' ? <>
      <DropZone accept=".json" label="Upload a model (.json)" onFile={readModel} />
      <p style={{ fontSize: 13 }}>Accepted: a file from <b>Export / Import</b>, or the simple <code>ai-nv-mlp</code> format written by the snippets below. Up to 6 layers (input included) and 16 neurons per layer; ReLU, Leaky ReLU, Sigmoid, Tanh or Linear. A file without weights is initialised from its seed.</p>
      <Snippet title="Export a PyTorch nn.Sequential" code={SNIPPET_TORCH} />
      <Snippet title="Export a Keras Sequential model" code={SNIPPET_KERAS} />
      <div aria-live="polite">
        {model && model.errors.length > 0 && <div className="errs"><b>{model.file}</b> could not be used:<ul>{model.errors.slice(0, 12).map((e, i) => <li key={i}>{e}</li>)}</ul>{model.errors.length > 12 && <p>…and {model.errors.length - 12} more.</p>}</div>}
        {m && <div className="okbox"><b>{m.name}</b> ({model!.file}): {summary(m.layers)} · η = {m.learningRate} · {m.loss.toUpperCase()}
          {m.notices.map((n, i) => <div key={i} className="muted">{n}</div>)}
          <div style={{ marginTop: 6 }}>{dsForModel ? <>Dataset: <b>{dsForModel === userDs ? `uploaded "${userDs!.name}"` : dsForModel === m.dataset ? 'the one inside the file' : `the current "${sim.dataset.name}"`}</b> ({dsForModel.samples.length} samples).</>
            : <span style={{ color: 'var(--bwd)' }}>This model expects {m.inputDim} input{m.inputDim > 1 ? 's' : ''} and {outOf(m.layers)} target{outOf(m.layers) > 1 ? 's' : ''}; the current dataset has {sim.inputDim} and {sim.dataset.samples[0].y.length}. Upload a matching dataset on the <button className="linkbtn" onClick={() => setTab('data')}>Dataset tab</button>.</span>}</div>
        </div>}
      </div>
    </> : <>
      <DropZone accept=".csv,.tsv,.txt,.json" label="Upload a dataset (.csv, .tsv or .json)" onFile={readData} />
      <p style={{ fontSize: 13 }}>CSV/TSV with a header row (comma, semicolon or tab), or JSON: an array of <code>{'{x: [...], y: [...]}'}</code>, a <code>samples</code> object, or row objects. Up to {LIMITS.maxSamples} rows, 16 inputs and 16 targets.</p>
      <div aria-live="polite">{data && data.errors.length > 0 && <div className="errs"><b>{data.file}</b> could not be used:<ul>{data.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      {data?.table && <>
        <div className="scroll" style={{ maxHeight: 260, overflow: 'auto' }}>
          <table className="arch map">
            <thead><tr>{data.table.headers.map((h, c) => <th key={c}>{h}<br />
              <select aria-label={`Role of column ${h}`} value={roles[c]} onChange={e => setRoles(r => r.map((x, i) => i === c ? e.target.value as Role : x))}>
                <option value="input" disabled={!columnIsNumeric(data.table!, c)}>Input a⁽⁰⁾</option>
                <option value="target">{columnIsNumeric(data.table!, c) ? 'Target y' : 'Target y (one-hot)'}</option>
                <option value="ignore">Ignore</option>
              </select></th>)}</tr></thead>
            <tbody>{data.table.rows.slice(0, 8).map((r, i) => <tr key={i}>{r.map((v, c) => <td key={c} className="mono" style={{ opacity: roles[c] === 'ignore' ? 0.4 : 1 }}>{v}</td>)}</tr>)}</tbody>
          </table>
        </div>
        <p className="muted" style={{ fontSize: 12 }}>Showing {Math.min(8, data.table.rows.length)} of {data.table.rows.length} rows.</p>
        <div className="row" style={{ gap: 18, flexWrap: 'wrap' }}>
          <Toggle on={scaleIn} onClick={() => setScaleIn(!scaleIn)}>Scale inputs to [0, 1] (min–max)</Toggle>
          <Toggle on={scaleOut} onClick={() => setScaleOut(!scaleOut)}>Scale targets to [0, 1]</Toggle>
        </div>
        <div aria-live="polite">{built && built.errors.length > 0 && <div className="errs"><ul>{built.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      </>}
      {userDs && <div className="okbox"><b>{userDs.name}</b>: {userDs.samples.length} samples, {userDs.samples[0].x.length} input{userDs.samples[0].x.length > 1 ? 's' : ''}, {userDs.samples[0].y.length} target{userDs.samples[0].y.length > 1 ? 's' : ''}
        {built?.skipped ? <span> · {built.skipped} row{built.skipped > 1 ? 's' : ''} skipped (empty or non-numeric)</span> : null}
        {built?.classes && <div>One-hot classes: {built.classes.join(', ')}.{!sigOut && ' Tip: a Sigmoid output layer with BCE loss suits one-hot targets.'}</div>}
        {!m && !curFits && <div style={{ color: 'var(--bwd)', marginTop: 4 }}>The current network has {sim.inputDim} inputs and {sim.layers[sim.layers.length - 1].outputDim} outputs. Using this dataset adapts it: Layer 1 gets {userDs.samples[0].x.length} inputs and the output layer {userDs.samples[0].y.length} neurons, and only those {sim.layers.length > 1 ? 'two layers are' : 'layer is'} re-drawn from seed {sim.seed}; other weights are kept.</div>}
        {m && !fits(userDs, m.inputDim, outOf(m.layers)) && <div style={{ color: 'var(--bwd)', marginTop: 4 }}>This does not match the uploaded model ({m.inputDim} inputs, {outOf(m.layers)} targets).</div>}
      </div>}
    </>}
    <div className="row" style={{ marginTop: 14, justifyContent: 'flex-end', gap: 8 }}>
      <button className="btn" onClick={onClose}>Cancel</button>
      {m ? <button className="btn primary" disabled={!dsForModel || sim.playing} onClick={loadModel}>Load model{dsForModel && dsForModel === userDs ? ' with this dataset' : ''}</button>
        : <button className="btn primary" disabled={!userDs || sim.playing} onClick={useData}>{userDs && !curFits ? 'Adapt the model and use this dataset' : 'Use this dataset'}</button>}
    </div>
  </Dialog>;
}
