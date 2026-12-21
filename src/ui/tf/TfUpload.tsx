// v3.9 §23: Upload dialog for the Transformer family (model + sequence dataset).
import { useEffect, useMemo, useState } from 'react';
import { useTf } from '../common.tsx';
import { Dialog, DropZone, Snippet } from '../Dialogs.tsx';
import { parseTfModel, parseTfSeq, fitsTf, describeTf, TF_UPLOAD_LIMITS, TF_SNIPPET_TORCH } from '../../tf/upload.ts';
import type { SeqData } from '../../rnn/upload.ts';
import type { TfCustom } from '../../tf/sim.ts';
import { tfInit } from '../../tf/engine.ts';

export type TfUploadTab = 'model' | 'data';
export const looksLikeTfModel = (text: string) => { try { const d = JSON.parse(text); return !!d && (d.format === 'ai-nv-transformer' || (d.schemaVersion === '2.0' && d.family === 'transformer')); } catch { return false; } };

function SeqPreview({ ds }: { ds: SeqData }) {
  return <div className="seqprev" aria-label="First sequences">
    {ds.samples.slice(0, 8).map((s, n) => <div key={n} className="seqrow">
      {s.x.map((v, t) => <span key={t} className={`tok ${s.mask[t] ? 'scored' : ''}`} title={s.mask[t] ? `position ${t + 1}: next token ${ds.vocab[s.y[t]]} (scored)` : `position ${t + 1}: not scored`}>
        {ds.vocab[v]}{s.mask[t] && <sub>→{ds.vocab[s.y[t]]}</sub>}</span>)}
    </div>)}
    {ds.samples.length > 8 && <div className="muted" style={{ fontSize: 12 }}>…and {ds.samples.length - 8} more.</div>}
  </div>;
}

export function TfUploadDialog({ onClose, initial }: { onClose: () => void; initial?: { file: File; tab: TfUploadTab } }) {
  const sim = useTf();
  const [tab, setTab] = useState<TfUploadTab>(initial?.tab ?? 'model');
  const [model, setModel] = useState<{ m?: TfCustom; errors: string[]; file: string } | null>(null);
  const [raw, setRaw] = useState<{ text: string; file: string } | null>(null);
  const [scoreFrom, setScoreFrom] = useState(1);
  const readModel = async (f: File) => {
    setTab('model');
    if (f.size > TF_UPLOAD_LIMITS.maxBytes) { setModel({ errors: ['The file is larger than 2 MB.'], file: f.name }); return; }
    const r = parseTfModel(await f.text(), f.name); setModel({ m: r.model, errors: r.errors, file: f.name });
  };
  const readData = async (f: File) => { setTab('data'); setRaw({ text: f.size > 1_000_000 ? '' : await f.text(), file: f.name }); };
  useEffect(() => { if (initial) (initial.tab === 'model' ? readModel : readData)(initial.file); /* eslint-disable-next-line */ }, []);
  const parsed = useMemo(() => {
    if (!raw) return null;
    if (!raw.text) return { errors: ['The file is larger than 1 MB, or empty.'] } as { data?: SeqData; errors: string[] };
    if (looksLikeTfModel(raw.text) && !/"samples"/.test(raw.text)) return { errors: ['This looks like a model file. Use the Model tab for it.'] } as { data?: SeqData; errors: string[] };
    return parseTfSeq(raw.text, raw.file.replace(/\.[^.]+$/, ''), scoreFrom);
  }, [raw, scoreFrom]);
  const ds = parsed?.data, m = model?.m;
  const isLines = !!raw && !!ds && !/^\s*[[{]/.test(raw.text);
  const own: SeqData | undefined = m && m.samples.length ? { name: m.datasetName, vocab: m.vocab, classes: m.vocab, samples: m.samples, task: 'next_token', notes: [] } : undefined;
  const cur: SeqData = { name: sim.datasetName, vocab: sim.vocab, classes: sim.vocab, samples: sim.samples, task: 'next_token', notes: [] };
  const dsForModel = m ? (ds && fitsTf(m.model, ds) ? ds : own ?? (fitsTf(m.model, cur) ? cur : undefined)) : undefined;
  const fitsCur = ds ? fitsTf(sim.model, ds) : false;
  const withData = (c: TfCustom, d: SeqData): TfCustom => ({ ...c, vocab: d.vocab, samples: d.samples, datasetName: d.name });
  const loadModel = () => { if (m && dsForModel) { sim.loadCustom(withData(m, dsForModel)); onClose(); } };
  const useData = () => { if (!ds) return; const base = sim.asCustomBase(); sim.loadCustom(withData({ ...base, name: `Custom: ${base.modelName} on ${ds.name}`.slice(0, 48), model: JSON.parse(JSON.stringify(sim.model)), hadWeights: true, learningRate: sim.learningRate }, ds)); onClose(); };
  const starter = (d: SeqData) => tfInit({ V: d.vocab.length, d: 16, heads: 2, dff: 64, Tmax: Math.max(...d.samples.map(s => s.x.length)), nBlocks: 1 }, 1);
  const useStarter = () => {
    if (!ds) return;
    const name = `${ds.name} starter`.slice(0, 40);
    sim.loadCustom(withData({ ...sim.asCustomBase(), name: `Custom: ${name}`, modelName: name, model: starter(ds), hadWeights: false, seed: 1, learningRate: 0.1,
      whatToTry: 'Your uploaded sequences. Press Play to train, then open Attention to see which earlier tokens each position uses.' }, ds));
    onClose();
  };
  return <Dialog title="Upload your own Transformer or sequence dataset" onClose={onClose}>
    <p className="muted" style={{ fontSize: 13 }}>Files are read only in your browser. Nothing is sent anywhere or saved: reloading the page clears uploads, so use Export to keep your work. This dialog is for the Transformer family.</p>
    <div className="tabs" role="tablist">
      <button role="tab" aria-selected={tab === 'model'} className={`btn ${tab === 'model' ? 'on' : ''}`} onClick={() => setTab('model')}>Model</button>
      <button role="tab" aria-selected={tab === 'data'} className={`btn ${tab === 'data' ? 'on' : ''}`} onClick={() => setTab('data')}>Dataset</button>
    </div>
    {tab === 'model' ? <>
      <DropZone accept=".json" label="Upload a Transformer model (.json)" onFile={readModel} />
      <p style={{ fontSize: 13 }}>Accepted: a Transformer file from <b>Export / Import</b> (schema 2.0), or the <code>ai-nv-transformer</code> format the snippet below writes. Decoder-only, pre-LayerNorm, GELU, tied unembedding; vocabulary up to {TF_UPLOAD_LIMITS.maxVocab} tokens, d up to {TF_UPLOAD_LIMITS.maxD}, 1–{TF_UPLOAD_LIMITS.maxHeads} heads, 1–{TF_UPLOAD_LIMITS.maxBlocks} blocks, MLP width up to {TF_UPLOAD_LIMITS.maxDff}, up to {TF_UPLOAD_LIMITS.maxT} positions. A file without weights is initialised from its seed.</p>
      <Snippet title="Define and export a tiny GPT in PyTorch" code={TF_SNIPPET_TORCH} />
      <div aria-live="polite">
        {model && model.errors.length > 0 && <div className="errs"><b>{model.file}</b> could not be used:<ul>{model.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}
        {m && <div className="okbox"><b>{m.modelName}</b> ({model!.file}): {describeTf(m.model)} · η = {m.learningRate}{m.hadWeights ? '' : ` · weights drawn from seed ${m.seed}`}
          <div className="muted">Vocabulary: {m.vocab.join(' ')}</div>
          <div style={{ marginTop: 6 }}>{dsForModel ? <>Dataset: <b>{dsForModel === ds ? `uploaded "${ds!.name}"` : dsForModel === own ? 'the one inside the file' : `the current "${sim.datasetName}"`}</b> ({dsForModel.samples.length} sequences).</>
            : <span style={{ color: 'var(--bwd)' }}>This model expects {m.model.V} tokens and at most {m.model.Tmax} positions; the current dataset does not fit. Upload matching sequences on the <button className="linkbtn" onClick={() => setTab('data')}>Dataset tab</button>.</span>}</div>
        </div>}
      </div>
    </> : <>
      <DropZone accept=".txt,.json" label="Upload sequences (.txt or .json)" onFile={readData} />
      <p style={{ fontSize: 13 }}><b>Text</b>: one sequence per line, letters (<code>ABCABCAB</code>) or space-separated tokens (<code>sun rain sun</code>); the model learns to predict the next token at every position. <b>JSON</b>: <code>{'{"samples": [{"x": ["A","B"], "y": ["B","C"]}]}'}</code>. Up to 64 sequences of 2–{TF_UPLOAD_LIMITS.maxT} inputs and at most {TF_UPLOAD_LIMITS.maxVocab} different tokens.</p>
      {isLines && <label className="muted" style={{ fontSize: 12 }}>Score predictions from position <select className="num" style={{ width: 'auto' }} value={scoreFrom} onChange={e => setScoreFrom(+e.target.value)}>
        {Array.from({ length: 6 }, (_, i) => i + 1).map(v => <option key={v} value={v}>{v}{v === 1 ? ' (every position)' : ''}</option>)}</select> <span>Early positions have little context, so leaving them unscored is common.</span></label>}
      <div aria-live="polite">{parsed && parsed.errors.length > 0 && <div className="errs"><b>{raw?.file}</b> could not be used:<ul>{parsed.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      {ds && <div className="okbox"><b>{ds.name}</b>: {ds.samples.length} sequences · vocabulary {ds.vocab.join(' ')} · next-token prediction
        <SeqPreview ds={ds} />
        {!m && <div style={{ marginTop: 6, color: fitsCur ? undefined : 'var(--bwd)' }}>{fitsCur ? <>Fits the current Transformer ({sim.model.V} tokens, {sim.model.Tmax} positions): its weights are kept.</>
          : <>The current Transformer has {sim.model.V} tokens and {sim.model.Tmax} positions. A starter Transformer will be trained on this data instead: {describeTf(starter(ds))}.</>}</div>}
        {m && !fitsTf(m.model, ds) && <div style={{ color: 'var(--bwd)', marginTop: 4 }}>This does not match the uploaded model ({m.model.V} tokens, {m.model.Tmax} positions).</div>}
      </div>}
    </>}
    <div className="row" style={{ marginTop: 14, justifyContent: 'flex-end', gap: 8 }}>
      <button className="btn" onClick={onClose}>Cancel</button>
      {m ? <button className="btn primary" disabled={!dsForModel || sim.playing} onClick={loadModel}>Load model{dsForModel && dsForModel === ds ? ' with this dataset' : ''}</button> : <>
        {ds && fitsCur && <button className="btn" disabled={sim.playing} onClick={useStarter}>Use a starter Transformer instead</button>}
        {ds && !fitsCur ? <button className="btn primary" disabled={sim.playing} onClick={useStarter}>Train a starter Transformer on this data</button>
          : <button className="btn primary" disabled={!ds || sim.playing} onClick={useData}>Use this dataset</button>}
      </>}
    </div>
  </Dialog>;
}
