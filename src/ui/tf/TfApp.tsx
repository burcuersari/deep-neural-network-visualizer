import { useEffect, useState } from 'react';
import { CloseLayerCtx } from '../DockClose.tsx';
import type React from 'react';
import { useTf, isTyping } from '../common.tsx';
import { TopBar } from '../TopBar.tsx';
import { StatusBar } from '../Status.tsx';
import { JsonDialog, GuideDialog } from '../Dialogs.tsx';
import { TfMacro } from './TfMacro.tsx';
import { TfMicro } from './TfMicro.tsx';
import { TfArchDialog } from './TfArch.tsx';
import { TfUploadDialog, looksLikeTfModel } from './TfUpload.tsx';
import type { TfUploadTab } from './TfUpload.tsx';

export function TfApp() {
  const sim = useTf();
  const [k, setK] = useState<number | null>(null);
  const [dlg, setDlg] = useState<null | 'arch' | 'json' | 'guide' | 'upload'>(null);
  const [zoom, setZoom] = useState(1);
  const [drop, setDrop] = useState<{ file: File; tab: TfUploadTab } | undefined>(undefined);
  const [dragging, setDragging] = useState(false);
  const n = sim.ops.length;
  useEffect(() => { if (k !== null && k > n - 1) setK(n - 1); }, [k, n]);
  useEffect(() => {
    if (!sim.playing) return;
    let id = 0;
    const loop = () => { const sp = sim.playSpeed; sim.tick(sp === 'fast' ? 8 : 1e9, sp === '1x' ? 1 : sp === '10x' ? 10 : 100); if (sim.playing) id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [sim, sim.playing]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (dlg) return;
      if (isTyping()) { if (e.key === 'Escape') (document.activeElement as HTMLElement).blur(); return; }
      if (k === null) return;
      if (e.key === 'Escape') { e.preventDefault(); setK(null); }
      else if (e.key === '[' || (e.key === 'PageUp' && !e.shiftKey)) { e.preventDefault(); setK(Math.max(0, k - 1)); }
      else if (e.key === ']' || (e.key === 'PageDown' && !e.shiftKey)) { e.preventDefault(); setK(Math.min(n - 1, k + 1)); }
      else if (e.key === 'PageDown' || e.key === 'PageUp') {
        // Shift+PageUp / Shift+PageDown: the same op in the previous / next block (§10.2)
        e.preventDefault(); const ops = sim.ops, op = ops[k], b = op.block + (e.key === 'PageDown' ? 1 : -1);
        const j = ops.findIndex(o => o.block === b && o.kind === op.kind); if (j >= 0) setK(j);
      }
    };
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey);
  }, [k, n, dlg, sim]);
  useEffect(() => { const fit = () => setZoom(Math.min(1, window.innerWidth / 1280)); fit(); window.addEventListener('resize', fit); return () => window.removeEventListener('resize', fit); }, []);
  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false);
    const f = e.dataTransfer.files[0]; if (!f || sim.playing) return;
    const tab: TfUploadTab = /\.json$/i.test(f.name) && f.size < 2_000_000 && looksLikeTfModel(await f.text()) ? 'model' : 'data';
    setDrop({ file: f, tab }); setDlg('upload');
  };
  const crumb = k === null ? null : sim.ops[k].name;
  const trainOps = sim.ops.map((op, i) => [op, i] as const).filter(([op]) => op.kind === 'attn' || op.kind === 'mlp' || op.kind === 'embed').reverse();
  return <div className="app" style={zoom < 1 ? { zoom, height: `${100 / zoom}vh` } : undefined}>
    <TopBar crumb={crumb} onZoomOut={() => setK(null)} openDialog={setDlg} />
    <main className="work tfwork" onDragOver={e => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDragging(true); } }} onDragLeave={e => { if (e.currentTarget === e.target) setDragging(false); }} onDrop={onDrop}>
      {dragging && <div className="dropcover">Drop a Transformer model (.json) or a sequence file (.txt, .json) to upload it</div>}
      {k === null ? <TfMacro onOpen={setK} /> : <CloseLayerCtx.Provider value={() => setK(null)}><TfMicro k={k} setK={setK} /></CloseLayerCtx.Provider>}
      <div aria-live="assertive">{sim.state === 'DIVERGED' && <div className="banner div">Training diverged (NaN / Infinity detected). Try a smaller η.<button className="btn" onClick={() => sim.resetWeights()}>Reset Weights</button></div>}</div>
      <div aria-live="polite">{sim.state === 'BACKWARDED' && k === null && <div className="banner ev" style={{ background: '#1A1406' }}>
        <b>Gradients computed.</b> {sim.warnings.map(w => w.text).join(' ')} See the backpropagation math:
        {trainOps.map(([op, i]) => <button key={i} className="btn" onClick={() => setK(i)}>{op.name}</button>)}
      </div>}</div>
      <div aria-live="polite">{sim.toast && <div className="toast">{sim.toast}<button onClick={() => sim.dismissToast()} aria-label="Dismiss">✕</button></div>}</div>
    </main>
    <StatusBar />
    {dlg === 'arch' && <TfArchDialog onClose={() => setDlg(null)} />}
    {dlg === 'json' && <JsonDialog onClose={() => setDlg(null)} />}
    {dlg === 'guide' && <GuideDialog onClose={() => setDlg(null)} />}
    {dlg === 'upload' && <TfUploadDialog initial={drop} onClose={() => { setDlg(null); setDrop(undefined); }} />}
  </div>;
}
