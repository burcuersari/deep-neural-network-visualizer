// v3.6 §20: Upload dialog for the CNN family (model + image dataset).
import { useEffect, useMemo, useRef, useState } from 'react';
import { useCnn, Toggle } from '../common.tsx';
import { Dialog, Snippet } from '../Dialogs.tsx';
import { MapGrid } from './tensor.tsx';
import {
  CNN_LIMITS, parseCnnModel, parseImageCsv, imagesFromCsv, imagesFromJson, stratifiedSubset, finalize, starterOps, describeOps,
  inputHW, classCount, toGray, shouldInvert, areaResize, labelFromFileName, CNN_SNIPPET_TORCH, CNN_SNIPPET_KERAS,
} from '../../cnn/upload.ts';
import type { ParsedCnn, RawImages, CsvImages, ImageDataset } from '../../cnn/upload.ts';

export type CnnUploadTab = 'model' | 'data';
export const looksLikeCnnModel = (text: string) => { try { const d = JSON.parse(text); return !!d && !Array.isArray(d) && (Array.isArray(d.layers) || !!d.graph); } catch { return false; } };
const IMG = /\.(png|jpe?g|gif|bmp|webp)$/i;

interface Decoded { name: string; label: string; gray: number[][]; w: number; h: number }
async function decode(f: File): Promise<Decoded> {
  const bmp = await createImageBitmap(f);
  const w = Math.min(bmp.width, 512), h = Math.min(bmp.height, 512);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d')!; g.drawImage(bmp, 0, 0, w, h);
  return { name: f.name, label: labelFromFileName(f.name), gray: toGray(g.getImageData(0, 0, w, h).data, w, h), w: bmp.width, h: bmp.height };
}

function MultiDrop({ onFiles, label, accept }: { onFiles: (f: File[]) => void; label: string; accept: string }) {
  const inp = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return <>
    <button className="drop" data-over={over} onClick={() => inp.current?.click()} onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={e => { e.preventDefault(); setOver(false); const fs = Array.from(e.dataTransfer.files); if (fs.length) onFiles(fs); }}>
      <b>{label}</b><span>Drop files here, or click to choose ({accept})</span>
    </button>
    <input ref={inp} type="file" accept={accept} multiple hidden onChange={e => { const fs = Array.from(e.target.files ?? []); if (fs.length) onFiles(fs); e.target.value = ''; }} />
  </>;
}

export function CnnUploadDialog({ onClose, initial }: { onClose: () => void; initial?: { files: File[]; tab: CnnUploadTab } }) {
  const sim = useCnn();
  const [tab, setTab] = useState<CnnUploadTab>(initial?.tab ?? 'model');
  const [model, setModel] = useState<{ m?: ParsedCnn; errors: string[]; file: string } | null>(null);
  const [src, setSrc] = useState<{ kind: 'csv'; csv: CsvImages; file: string } | { kind: 'json'; set: RawImages; file: string } | { kind: 'images'; imgs: Decoded[]; file: string } | null>(null);
  const [dataErr, setDataErr] = useState<{ file: string; errors: string[] } | null>(null);
  const [labelCol, setLabelCol] = useState(0);
  const [scale, setScale] = useState(true);
  const [subset, setSubset] = useState(false);
  const [invert, setInvert] = useState(true);
  const m = model?.m;
  const targetHW: [number, number] = m ? inputHW(m.ops) : inputHW(sim.ops);
  const [size, setSize] = useState<string>('model');

  const readModel = async (f: File) => {
    if (f.size > CNN_LIMITS.maxBytes) { setModel({ errors: ['The file is larger than 1 MB.'], file: f.name }); return; }
    const r = parseCnnModel(await f.text(), f.name); setModel({ m: r.model, errors: r.errors, file: f.name }); setTab('model');
  };
  const readData = async (fs: File[]) => {
    setTab('data'); setDataErr(null);
    const imgs = fs.filter(f => IMG.test(f.name));
    if (imgs.length) {
      if (imgs.length > CNN_LIMITS.maxFiles) { setDataErr({ file: `${imgs.length} images`, errors: [`At most ${CNN_LIMITS.maxFiles} image files at once.`] }); return; }
      try { const dec = await Promise.all(imgs.map(decode)); setSrc({ kind: 'images', imgs: dec, file: `${imgs.length} image file${imgs.length > 1 ? 's' : ''}` }); setScale(true); setSubset(false); }
      catch { setDataErr({ file: 'images', errors: ['An image could not be decoded by this browser.'] }); }
      return;
    }
    const f = fs[0];
    if (f.size > CNN_LIMITS.maxBytes) { setDataErr({ file: f.name, errors: ['The file is larger than 1 MB.'] }); return; }
    const text = await f.text(); const t = text.trim();
    if (t[0] === '{' || t[0] === '[') {
      let d: unknown; try { d = JSON.parse(t); } catch (e) { setDataErr({ file: f.name, errors: [`Not valid JSON: ${(e as Error).message}`] }); return; }
      if (looksLikeCnnModel(t) && !(d as { samples?: unknown }).samples) { setDataErr({ file: f.name, errors: ['This looks like a model file. Use the Model tab for it.'] }); return; }
      const r = imagesFromJson(d, f.name.replace(/\.[^.]+$/, ''));
      if (!r.set) { setDataErr({ file: f.name, errors: r.errors }); return; }
      setSrc({ kind: 'json', set: r.set, file: f.name }); setScale(Math.max(...r.set.images.flat(2)) > 1); setSubset(false); return;
    }
    const r = parseImageCsv(text, f.name);
    if (!r.csv) { setDataErr({ file: f.name, errors: r.errors }); return; }
    setLabelCol(r.csv.labelCol); setSrc({ kind: 'csv', csv: r.csv, file: f.name }); setScale(true); setSubset(false);
  };
  useEffect(() => { if (initial) { if (initial.tab === 'model') readModel(initial.files[0]); else readData(initial.files); } /* eslint-disable-next-line */ }, []);

  const hw: [number, number] = size === 'model' ? targetHW : size === 'orig' ? [0, 0] : [+size, +size];
  const raw = useMemo((): { set?: RawImages; errors: string[]; note?: string } => {
    if (!src) return { errors: [] };
    const name = src.file.replace(/\.[^.]+$/, '');
    if (src.kind === 'csv') return imagesFromCsv(src.csv, labelCol, name, targetHW);
    if (src.kind === 'json') return { set: src.set, errors: [] };
    const first = src.imgs[0]; const [H, W] = hw[0] ? hw : [first.gray.length, first.gray[0].length];
    if (!hw[0] && (H > 16 || W > 16)) return { errors: [`The images are ${first.w} × ${first.h}: choose a size of at most 16 × 16 to resize them to.`] };
    let inv = 0, resized: [number, number] | null = null;
    const images = src.imgs.map(d => { let g = d.gray; if (invert && shouldInvert(g)) { g = g.map(r => r.map(v => 1 - v)); inv++; } if (g.length !== H || g[0].length !== W) resized = [d.w, d.h]; return areaResize(g, H, W); });
    const notes = [...(resized ? [`resized from ${resized[0]} × ${resized[1]} to ${W} × ${H}`] : []), ...(inv ? [`${inv} image${inv > 1 ? 's' : ''} inverted (dark ink on a light background)`] : [])];
    return { set: { name, images, labels: src.imgs.map(d => d.label), skipped: 0, notes }, errors: [], note: notes.join('; ') };
  }, [src, labelCol, hw[0], hw[1], invert, targetHW[0], targetHW[1]]); // eslint-disable-line react-hooks/exhaustive-deps
  const big = !!raw.set && raw.set.images.length > CNN_LIMITS.maxSamples;
  const fin = useMemo(() => {
    if (!raw.set) return null;
    const s = big && subset ? stratifiedSubset(raw.set, CNN_LIMITS.maxSamples, 1) : raw.set;
    const given = m?.classes && s.labels.every(l => m.classes!.includes(l)) ? m.classes : undefined;
    return finalize(s, { scale, classes: given, numericLabels: src?.kind === 'json' });
  }, [raw, subset, scale, m, big, src]);
  const ds: ImageDataset | undefined = fin?.dataset;

  const fitsOps = (d: ImageDataset | undefined, ops: ParsedCnn['ops']) => !!d && d.samples[0].x[0].length === inputHW(ops)[0] && d.samples[0].x[0][0].length === inputHW(ops)[1] && d.classes.length === classCount(ops);
  const curDs: ImageDataset = { name: sim.datasetName, samples: sim.samples, classes: sim.classes, notes: [] };
  const dsForModel = m ? (fitsOps(ds, m.ops) ? ds : fitsOps(m.dataset, m.ops) ? m.dataset : fitsOps(curDs, m.ops) && sim.trainable ? curDs : undefined) : undefined;
  const fitsCur = ds ? sim.datasetFits(ds) : false, sizeCur = ds ? sim.sizeFits(ds) : false;
  const starter = ds ? starterOps(ds.samples[0].x[0].length, ds.samples[0].x[0][0].length, ds.classes.length) : null;
  const counts = ds ? ds.classes.map((c, k) => `${c}: ${ds.samples.filter(s => s.y === k).length}`).join(' · ') : '';

  const loadModel = () => { if (m && dsForModel) { sim.loadCustom(m, dsForModel); onClose(); } };
  const useData = () => { if (ds) { sim.applyDataset(ds); onClose(); } };
  const useStarter = () => { if (ds && starter?.ops) { sim.loadCustom({ name: `${ds.name} starter`.slice(0, 40), ops: starter.ops, learningRate: 0.05, seed: 1, hadWeights: false, classes: ds.classes }, ds); onClose(); } };

  return <Dialog title="Upload your own CNN or image dataset" onClose={onClose}>
    <p className="muted" style={{ fontSize: 13 }}>Files are read only in your browser. Nothing is sent anywhere or saved: reloading the page clears uploads, so use Export to keep your work. This dialog is for the CNN family; switch the Model menu to MLP for tabular data.</p>
    <div className="tabs" role="tablist">
      <button role="tab" aria-selected={tab === 'model'} className={`btn ${tab === 'model' ? 'on' : ''}`} onClick={() => setTab('model')}>Model</button>
      <button role="tab" aria-selected={tab === 'data'} className={`btn ${tab === 'data' ? 'on' : ''}`} onClick={() => setTab('data')}>Dataset</button>
    </div>
    {tab === 'model' ? <>
      <MultiDrop accept=".json" label="Upload a CNN model (.json)" onFiles={fs => readModel(fs[0])} />
      <p style={{ fontSize: 13 }}>Accepted: a CNN file from <b>Export / Import</b> (schema 2.0), or the simple <code>ai-nv-cnn</code> format the snippets below write. One-channel input up to 16 × 16; up to 3 conv layers (≤ 8 filters, 3 × 3 or 5 × 5, stride 1 or 2, valid or same), 2 × 2 max/avg pooling, flatten (≤ 512 values), up to 2 dense layers ending in Dense + Softmax with 2–16 classes. Layers without weights are initialised from the seed.</p>
      <Snippet title="Export a PyTorch nn.Sequential CNN" code={CNN_SNIPPET_TORCH} />
      <Snippet title="Export a Keras Sequential CNN" code={CNN_SNIPPET_KERAS} />
      <div aria-live="polite">
        {model && model.errors.length > 0 && <div className="errs"><b>{model.file}</b> could not be used:<ul>{model.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}
        {m && <div className="okbox"><b>{m.name}</b> ({model!.file}): {describeOps(m.ops)} · η = {m.learningRate}{m.hadWeights ? '' : ` · weights drawn from seed ${m.seed}`}
          {m.classes && <div className="muted">Classes: {m.classes.join(', ')}</div>}
          <div style={{ marginTop: 6 }}>{dsForModel ? <>Dataset: <b>{dsForModel === ds ? `uploaded "${ds!.name}"` : dsForModel === m.dataset ? 'the one inside the file' : `the current "${sim.datasetName}"`}</b> ({dsForModel.samples.length} images).</>
            : <span style={{ color: 'var(--bwd)' }}>This model expects 1 × {inputHW(m.ops).join(' × ')} images and {classCount(m.ops)} classes; the current dataset has {inputHW(sim.ops).join(' × ')} images and {sim.classes.length} classes. Upload matching images on the <button className="linkbtn" onClick={() => setTab('data')}>Dataset tab</button>.</span>}</div>
        </div>}
      </div>
    </> : <>
      <MultiDrop accept=".csv,.tsv,.txt,.json,.png,.jpg,.jpeg,.gif,.bmp,.webp" label="Upload images (.png, .jpg…), a CSV or a JSON file" onFiles={readData} />
      <p style={{ fontSize: 13 }}><b>Image files</b>: the label is the start of the file name (<code>3_a.png</code> → 3, <code>cat-01.png</code> → cat); colour is converted to grayscale. <b>CSV/TSV</b>: one image per row, a label column and H × W pixel columns. <b>JSON</b>: <code>{'{"samples": [{"image": [[…]], "label": 3}]}'}</code>. Up to {CNN_LIMITS.maxSamples} images, 2–16 classes.</p>
      <div aria-live="polite">{(dataErr || raw.errors.length > 0) && <div className="errs"><b>{dataErr?.file ?? src?.file}</b> could not be used:<ul>{(dataErr?.errors ?? raw.errors).map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      {src && !dataErr && <div className="row" style={{ gap: 16, flexWrap: 'wrap', margin: '6px 0' }}>
        {src.kind === 'csv' && <label className="muted" style={{ fontSize: 12 }}>Label column <select className="num" style={{ width: 'auto' }} value={labelCol} onChange={e => setLabelCol(+e.target.value)}>{src.csv.headers.map((h, i) => <option key={i} value={i}>{h}</option>)}</select></label>}
        {src.kind === 'images' && <label className="muted" style={{ fontSize: 12 }}>Resize to <select className="num" style={{ width: 'auto' }} value={size} onChange={e => setSize(e.target.value)}>
          <option value="model">{targetHW.join(' × ')} ({m ? 'the uploaded model' : 'the current model'})</option>
          {['6', '8', '12', '16'].filter(v => +v !== targetHW[0] || targetHW[0] !== targetHW[1]).map(v => <option key={v} value={v}>{v} × {v}</option>)}
          <option value="orig">original size (≤ 16 × 16 only)</option></select></label>}
        {src.kind === 'images' && <Toggle on={invert} onClick={() => setInvert(!invert)}>Invert dark-on-light images</Toggle>}
        <Toggle on={scale} onClick={() => setScale(!scale)}>Scale pixels to [0, 1]</Toggle>
        {big && <Toggle on={subset} onClick={() => setSubset(!subset)}>Use a stratified {CNN_LIMITS.maxSamples}-image subset (of {raw.set!.images.length})</Toggle>}
      </div>}
      <div aria-live="polite">{fin && fin.errors.length > 0 && <div className="errs"><ul>{fin.errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>}</div>
      {ds && <div className="okbox"><b>{ds.name}</b>: {ds.samples.length} images of {ds.samples[0].x[0].length} × {ds.samples[0].x[0][0].length}, {ds.classes.length} classes ({counts}){raw.set?.skipped ? ` · ${raw.set.skipped} rows skipped` : ''}
        {ds.notes.length > 0 && <div className="muted">{ds.notes.join('; ')}.</div>}
        <div className="gallery" style={{ marginTop: 6 }}>{ds.samples.slice(0, 24).map((s, i) => <div key={i} className="gthumb"><MapGrid m={s.x[0]} scale={1} cs={Math.max(3, Math.floor(48 / s.x[0][0].length))} numbers={false} label={`image ${i + 1}`} /><span>{ds.classes[s.y]}</span></div>)}</div>
        {!m && <div style={{ marginTop: 6, color: fitsCur ? undefined : 'var(--bwd)' }}>{fitsCur ? <>Fits the current network ({inputHW(sim.ops).join(' × ')} input, {sim.classes.length} classes).</>
          : sizeCur ? <>The current network has {classCount(sim.ops)} output classes; using this dataset re-initialises its last Dense layer for {ds.classes.length} classes from seed {sim.seed}. Other weights are kept.</>
            : <>The current network expects {inputHW(sim.ops).join(' × ')} images. Train a starter CNN on this data instead: {starter?.ops ? describeOps(starter.ops) : starter?.errors.join('; ')}.</>}</div>}
        {m && !fitsOps(ds, m.ops) && <div style={{ color: 'var(--bwd)', marginTop: 4 }}>This does not match the uploaded model (1 × {inputHW(m.ops).join(' × ')} images, {classCount(m.ops)} classes).</div>}
      </div>}
    </>}
    <div className="row" style={{ marginTop: 14, justifyContent: 'flex-end', gap: 8 }}>
      <button className="btn" onClick={onClose}>Cancel</button>
      {m ? <button className="btn primary" disabled={!dsForModel || sim.playing} onClick={loadModel}>Load model{dsForModel && dsForModel === ds ? ' with this dataset' : ''}</button> : <>
        {ds && starter?.ops && sizeCur && <button className="btn" disabled={sim.playing} onClick={useStarter}>Use a starter CNN instead</button>}
        {ds && !sizeCur ? <button className="btn primary" disabled={!starter?.ops || sim.playing} onClick={useStarter}>Train a starter CNN on this data</button>
          : <button className="btn primary" disabled={!ds || sim.playing} onClick={useData}>{ds && !fitsCur ? 'Re-initialise the last layer and use this dataset' : 'Use this dataset'}</button>}
      </>}
    </div>
  </Dialog>;
}
