// v3.8 §22: Upload dialog for the RNN family (model + sequence dataset).
import { useEffect, useMemo, useState } from 'react';
import { useRnn } from '../common.tsx';
import { Dialog, DropZone, Snippet } from '../Dialogs.tsx';
import { parseSeqText, parseRnnModel, fitsModel, starterModel, describeModel, RNN_UPLOAD_LIMITS, RNN_SNIPPET_TORCH } from '../../rnn/upload.ts';
import type { SeqData } from '../../rnn/upload.ts';
import type { RnnCustom } from '../../rnn/sim.ts';
import type { CellType } from '../../rnn/engine.ts';

export type RnnUploadTab = 'model' | 'data';
export const looksLikeRnnModel = (text: string) => { try { const d = JSON.parse(text); return !!d && (d.format === 'ai-nv-rnn' || (d.schemaVersion === '2.0' && d.family === 'rnn')); } catch { return false; } };

function SeqPreview({ ds }: { ds: SeqData }) {
  return <div className="seqprev" aria-label="First sequences">
    {ds.samples.slice(0, 8).map((s, n) => <div key={n} className="seqrow">
      {s.x.map((v, t) => <span key={t} className={`tok ${s.mask[t] ? 'scored' : ''}`} title={s.mask[t] ? `step ${t + 1}: target ${ds.classes[s.y[t]]} (scored)` : `step ${t + 1}: not scored`}>
        {ds.vocab[v]}{s.mask[t] && <sub>→{ds.classes[s.y[t]]}</sub>}</span>)}
    </div>)}
    {ds.samples.length > 8 && <div className="muted" style={{ fontSize: 12 }}>…and {ds.samples.length - 8} more.</div>}
  </div>;
}

export function RnnUploadDialog({ onClose, initial }: { onClose: () => void; initial?: { file: File; tab: RnnUploadTab } }) {
  const sim = useRnn();
  const [tab, setTab] = useState<RnnUploadTab>(initial?.tab ?? 'model');
  const [model, setModel] = useState<{ m?: RnnCustom; errors: string[]; file: string } | null>(null);
  const [raw, setRaw] = useState<{ text: string; file: string } | null>(null);
  const [scoreFrom, setScoreFrom] = useState(1);
  const [cell, setCell] = useState<CellType>('rnn');

  const readModel = async (f: File) => {
    setTab('model');
    if (f.size > RNN_UPLOAD_LIMITS.maxBytes) { setModel({ errors: ['The file is larger than 1 MB.'], file: f.name }); return; }
    const r = parseRnnModel(await f.text(), f.name); setModel({ m: r.model, errors: r.errors, file: f.name });
  };
  const readData = async (f: File) => {
    setTab('data');
    if (f.size > RNN_UPLOAD_LIMITS.maxBytes) { setRaw({ text: '', file: f.name }); return; }
    setRaw({ text: await f.text(), file: f.name });
  };
  useEffect(() => { if (initial) (initial.tab === 'model' ? readModel : readData)(initial.file); /* eslint-disable-next-line */ }, []);

  const parsed = useMemo(() => {
    if (!raw) return null;
    if (!raw.text) return { errors: ['The file is larger than 1 MB, or empty.'] } as { data?: SeqData; errors: string[] };
    if (looksLikeRnnModel(raw.text) && !/"samples"/.test(raw.text)) return { errors: ['This looks like a model file. Use the Model tab for it.'] } as { data?: SeqData; errors: string[] };
    return parseSeqText(raw.text, raw.file.replace(/\.[^.]+$/, ''), scoreFrom);
  }, [raw, scoreFrom]);
  const ds = parsed?.data;
  const isLines = !!raw && !!ds && ds.task === 'next_token' && !/^\s*[[{]/.test(raw.text);
  const m = model?.m;

  // dataset for a staged model: uploaded > the one inside the file > the current one
  const own: SeqData | undefined = m && m.samples.length ? { name: m.datasetName, vocab: m.vocab, classes: m.classes, samples: m.samples, task: m.task, notes: [] } : undefined;
  const cur: SeqData = { name: sim.datasetName, vocab: sim.vocab, classes: sim.classes, samples: sim.samples, task: sim.preset.task, notes: [] };
  const dsForModel = m ? (ds && fitsModel(m.model, ds) ? ds : own ?? (fitsModel(m.model, cur) ? cur : undefined)) : undefined;
  const fitsCur = ds ? fitsModel(sim.model, ds) : false;

  const withData = (c: RnnCustom, d: SeqData): RnnCustom => ({ ...c, vocab: d.vocab, classes: d.classes, samples: d.samples, datasetName: d.name, task: d.task });
  const loadModel = () => { if (m && dsForModel) { sim.loadCustom(withData(m, dsForModel)); onClose(); } };
  const useData = () => {
    if (!ds) return;
    const base = sim.asCustomBase();
    sim.loadCustom(withData({ ...base, name: `Custom: ${base.modelName} on ${ds.name}`.slice(0, 48), model: JSON.parse(JSON.stringify(sim.model)), hadWeights: true, learningRate: sim.learningRate }, ds));
    onClose();
  };
  const useStarter = () => {
    if (!ds) return;
    const name = `${ds.name} starter`.slice(0, 40);
    sim.loadCustom(withData({ ...sim.asCustomBase(), name: `Custom: ${name}`, modelName: name, model: starterModel(ds, cell, 8, 1), hadWeights: false, seed: 1, learningRate: cell === 'lstm' ? 0.3 : 0.2,
      whatToTry: 'Your uploaded sequences. Press Play to train, then click a timestep to see what the network computes there.' }, ds));
    onClose();
  };

  return <Dialog title="Upload your own RNN or sequence dataset" onClose={onClose}>
    <p className="muted" style={{ fontSize: 13 }}>Files are read only in your browser. Nothing is sent anywhere or saved: reloading the page clears uploads, so use Export to keep your work. This dialog is for the RNN family.</p>
    <div className="tabs" role="tablist">
      <button role="tab" aria-selected={tab === 'model'} className={`btn ${tab === 'model' ? 'on' : ''}`} onClick={() => setTab('model')}>Model</button>
      <button role="tab" aria-selected={tab === 'data'} className={`btn ${tab === 'data' ? 'on' : ''}`} onClick={() => setTab('data')}>Dataset</button>
    </div>
    {tab === 'model' ? <>
      <DropZone accept=".json" label="Upload an RNN model (.json)" onFile={readModel} />
      <p style={{ fontSize: 13 }}>Accepted: an RNN file from <b>Export / Import</b> (schema 2.0), or the simple <code>ai-nv-rnn</code> format the snippet below writes. One recurrent layer (vanilla tanh RNN or LSTM, not GRU, not bidirectional), vocabulary up to 8 tokens, hidden size up to 16, and a Dense + Softmax head with 2–8 classes. A file without weights is initialised from its seed.</p>
      <Snippet title="Export a PyTorch nn.RNN or nn.LSTM (plus its nn.Linear head)" code={RNN_SNIPPET_TORCH} />
      <div aria-live="polite">
        {model && model.errors.length > 0 && <div className="errs"><b>{model.file}</b> could not be used:<ul>{model.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}
        {m && <div className="okbox"><b>{m.modelName}</b> ({model!.file}): {describeModel(m.model)} · η = {m.learningRate}{m.hadWeights ? '' : ` · weights drawn from seed ${m.seed}`}
          <div className="muted">Vocabulary: {m.vocab.join(' ')} · classes: {m.classes.join(', ')}</div>
          <div style={{ marginTop: 6 }}>{dsForModel ? <>Dataset: <b>{dsForModel === ds ? `uploaded "${ds!.name}"` : dsForModel === own ? 'the one inside the file' : `the current "${sim.datasetName}"`}</b> ({dsForModel.samples.length} sequences).</>
            : <span style={{ color: 'var(--bwd)' }}>This model expects {m.model.V} tokens and {m.model.K} classes; the current dataset has {sim.vocab.length} and {sim.classes.length}. Upload matching sequences on the <button className="linkbtn" onClick={() => setTab('data')}>Dataset tab</button>.</span>}</div>
        </div>}
      </div>
    </> : <>
      <DropZone accept=".txt,.csv,.tsv,.json" label="Upload sequences (.txt, .csv or .json)" onFile={readData} />
      <p style={{ fontSize: 13 }}><b>Text</b>: one sequence per line, letters (<code>ABCABC</code>) or space-separated tokens (<code>sun rain sun</code>); the network learns to predict the next token. <b>CSV</b> <code>sequence,label</code>: one label per sequence, scored at the last step. <b>JSON</b>: <code>{'{"samples": [{"x": ["A","B"], "y": ["B","C"]}]}'}</code>. Up to {RNN_UPLOAD_LIMITS.maxSamples} sequences of 2–12 steps and at most 8 different tokens.</p>
      {isLines && <label className="muted" style={{ fontSize: 12 }}>Score predictions from step <select className="num" style={{ width: 'auto' }} value={scoreFrom} onChange={e => setScoreFrom(+e.target.value)}>
        {Array.from({ length: 6 }, (_, i) => i + 1).map(v => <option key={v} value={v}>{v}{v === 1 ? ' (every step)' : ''}</option>)}</select> <span>Early steps have little context, so leaving them unscored is common.</span></label>}
      <div aria-live="polite">{parsed && parsed.errors.length > 0 && <div className="errs"><b>{raw?.file}</b> could not be used:<ul>{parsed.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      {ds && <div className="okbox"><b>{ds.name}</b>: {ds.samples.length} sequences · vocabulary {ds.vocab.join(' ')} · {ds.task === 'next_token' ? 'next-token prediction' : `${ds.classes.length} classes (${ds.classes.join(', ')})`}
        {ds.notes.length > 0 && <div className="muted">{ds.notes.join('; ')}.</div>}
        <SeqPreview ds={ds} />
        {!m && <div style={{ marginTop: 6, color: fitsCur ? undefined : 'var(--bwd)' }}>{fitsCur ? <>Fits the current network ({sim.model.V} tokens, {sim.model.K} classes): its weights are kept.</>
          : <>The current network has {sim.model.V} tokens and {sim.model.K} classes. Train a starter network on this data instead:</>}
          <div className="row" style={{ gap: 6, marginTop: 4 }} role="radiogroup" aria-label="Starter cell">
            <span className="muted" style={{ fontSize: 12 }}>Starter cell</span>
            {(['rnn', 'lstm'] as CellType[]).map(c => <button key={c} role="radio" aria-checked={cell === c} className={`btn mini ${cell === c ? 'on' : ''}`} onClick={() => setCell(c)}>{c === 'rnn' ? 'Vanilla RNN' : 'LSTM'}</button>)}
            <span className="muted" style={{ fontSize: 12 }}>{describeModel(starterModel(ds, cell))}</span>
          </div></div>}
        {m && !fitsModel(m.model, ds) && <div style={{ color: 'var(--bwd)', marginTop: 4 }}>This does not match the uploaded model ({m.model.V} tokens, {m.model.K} classes).</div>}
      </div>}
    </>}
    <div className="row" style={{ marginTop: 14, justifyContent: 'flex-end', gap: 8 }}>
      <button className="btn" onClick={onClose}>Cancel</button>
      {m ? <button className="btn primary" disabled={!dsForModel || sim.playing} onClick={loadModel}>Load model{dsForModel && dsForModel === ds ? ' with this dataset' : ''}</button> : <>
        {ds && fitsCur && <button className="btn" disabled={sim.playing} onClick={useStarter}>Use a starter {cell === 'lstm' ? 'LSTM' : 'RNN'} instead</button>}
        {ds && !fitsCur ? <button className="btn primary" disabled={sim.playing} onClick={useStarter}>Train a starter {cell === 'lstm' ? 'LSTM' : 'RNN'} on this data</button>
          : <button className="btn primary" disabled={!ds || sim.playing} onClick={useData}>Use this dataset</button>}
      </>}
    </div>
  </Dialog>;
}
