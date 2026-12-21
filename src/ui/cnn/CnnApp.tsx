import { useCallback, useEffect, useState } from 'react';
import { CloseLayerCtx } from '../DockClose.tsx';
import { useCnn, isTyping } from '../common.tsx';
import { TopBar } from '../TopBar.tsx';
import { StatusBar } from '../Status.tsx';
import { JsonDialog, GuideDialog } from '../Dialogs.tsx';
import type React from 'react';
import { CnnMacro, opTitle } from './CnnMacro.tsx';
import { CnnMicro } from './CnnMicro.tsx';
import { probBg } from './tensor.tsx';
import { CnnUploadDialog, looksLikeCnnModel } from './CnnUpload.tsx';
import { CnnArchDialog } from './CnnArch.tsx';
import type { CnnUploadTab } from './CnnUpload.tsx';
import { fmt } from '../../notation.ts';

/** Inference-only presets show the class probabilities where the Live Loss chart would be (§9.1). */
function ProbPanel() {
  const sim = useCnn();
  const p = sim.cache?.p;
  const best = p ? p.indexOf(Math.max(...p)) : -1;
  return <div className="chart probs" aria-label="Class probabilities">
    <header><b>Class probabilities · p = softmax(z)</b><span className="paused">inference only</span><span style={{ flex: 1 }} /><span className="muted" style={{ fontSize: 12 }}>{sim.drawn ? 'your drawing' : `gallery example ${sim.activeSampleIndex + 1} (label ${sim.sample.y})`}</span></header>
    <div className="bars">{sim.classes.map((c, i) => <div key={i} className={`bar ${i === best ? 'best' : ''}`} title={`p(${c}) = ${p ? p[i] : '—'}`}>
      <div className="track"><div className="fill" style={{ height: `${p ? Math.max(1, p[i] * 100) : 0}%`, background: p ? probBg(Math.max(p[i], 0.15)) : undefined }} /></div>
      <span className="mono">{p ? fmt(p[i], 3) : '—'}</span><b>{c}</b></div>)}</div>
  </div>;
}

export function CnnApp() {
  const sim = useCnn();
  const [k, setK] = useState<number | null>(null);
  const [fromX, setFromX] = useState(0);
  const [dlg, setDlg] = useState<null | 'arch' | 'json' | 'guide' | 'upload'>(null);
  const [zoom, setZoom] = useState(1);
  const [drop, setDrop] = useState<{ files: File[]; tab: CnnUploadTab } | undefined>(undefined);
  const [dragging, setDragging] = useState(false);
  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false);
    const fs = Array.from(e.dataTransfer.files); if (!fs.length || sim.playing) return;
    const f = fs[0];
    const tab: CnnUploadTab = fs.length === 1 && /\.json$/i.test(f.name) && f.size < 1_000_000 && looksLikeCnnModel(await f.text()) ? 'model' : 'data';
    setDrop({ files: fs, tab }); setDlg('upload');
  };
  const n = sim.ops.length;
  useEffect(() => { if (k !== null && k > n - 1) setK(n - 1); }, [k, n]);
  useEffect(() => {
    if (!sim.playing) return;
    let id = 0;
    const loop = () => { const sp = sim.playSpeed; sim.tick(sp === 'fast' ? 8 : 1e9, sp === '1x' ? 1 : sp === '10x' ? 10 : 100); if (sim.playing) id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [sim, sim.playing]);
  const open = useCallback((l: number, x: number) => { setFromX(Math.max(0, x - 140)); setK(l); }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (dlg) return;
      if (isTyping()) { if (e.key === 'Escape') (document.activeElement as HTMLElement).blur(); return; }
      if (k === null) return;
      if (e.key === 'Escape') { e.preventDefault(); setK(null); }
      else if (e.key === '[' || e.key === 'PageUp') { e.preventDefault(); setK(Math.max(0, k - 1)); }
      else if (e.key === ']' || e.key === 'PageDown') { e.preventDefault(); setK(Math.min(n - 1, k + 1)); }
    };
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey);
  }, [k, n, dlg]);
  useEffect(() => { const fit = () => setZoom(Math.min(1, window.innerWidth / 1280)); fit(); window.addEventListener('resize', fit); return () => window.removeEventListener('resize', fit); }, []);
  const trainOps = sim.ops.map((op, l) => [op, l] as const).filter(([op]) => op.kind === 'conv2d' || op.kind === 'dense').reverse();
  const crumb = k === null ? null : opTitle(sim.ops[k]);
  return <div className="app" style={zoom < 1 ? { zoom, height: `${100 / zoom}vh` } : undefined}>
    <TopBar crumb={crumb} onZoomOut={() => setK(null)} openDialog={setDlg} />
    <main className="work" onDragOver={e => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDragging(true); } }} onDragLeave={e => { if (e.currentTarget === e.target) setDragging(false); }} onDrop={onDrop}>
      {dragging && <div className="dropcover">Drop a CNN model (.json), images, or a CSV/JSON image dataset to upload it</div>}
      {k === null ? <CnnMacro onOpen={open} /> : <CloseLayerCtx.Provider value={() => setK(null)}><CnnMicro k={k} setK={setK} fromX={fromX} /></CloseLayerCtx.Provider>}
      <div aria-live="assertive">{sim.state === 'DIVERGED' && <div className="banner div">Training diverged (NaN / Infinity detected). Try a smaller η.<button className="btn" onClick={() => sim.resetWeights()}>Reset Weights</button></div>}</div>
      <div aria-live="polite">{sim.state === 'BACKWARDED' && k === null && <div className="banner ev" style={{ background: '#1A1406' }}>
        <b>Gradients computed.</b> See the backpropagation math:
        {trainOps.map(([op, l]) => <button key={l} className="btn" onClick={() => open(l, 300)}>{opTitle(op)}</button>)}
      </div>}</div>
      <div aria-live="polite">{sim.lastEventNote && sim.state === 'UPDATED' && k === null && <div className="banner ev"><b>Auto-paused:</b> {sim.lastEventNote}. <button className="btn" onClick={() => open(sim.deadEvent?.op ?? 1, 300)}>Inspect</button></div>}</div>
      <div aria-live="polite">{sim.toast && <div className="toast">{sim.toast}<button onClick={() => sim.dismissToast()} aria-label="Dismiss">✕</button></div>}</div>
    </main>
    <StatusBar right={sim.trainable ? undefined : <ProbPanel />} />
    {dlg === 'arch' && <CnnArchDialog onClose={() => setDlg(null)} />}
    {dlg === 'json' && <JsonDialog onClose={() => setDlg(null)} />}
    {dlg === 'guide' && <GuideDialog onClose={() => setDlg(null)} />}
    {dlg === 'upload' && <CnnUploadDialog initial={drop} onClose={() => { setDlg(null); setDrop(undefined); }} />}
  </div>;
}
