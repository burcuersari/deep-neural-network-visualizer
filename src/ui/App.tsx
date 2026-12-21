import { useCallback, useEffect, useState } from 'react';
import { CloseLayerCtx } from './DockClose.tsx';
import type React from 'react';
import { useSim, isTyping } from './common.tsx';
import { TopBar } from './TopBar.tsx';
import { Macro } from './Macro.tsx';
import { Micro } from './Micro.tsx';
import { StatusBar } from './Status.tsx';
import { ArchDialog, JsonDialog, GuideDialog, UploadDialog, looksLikeModel } from './Dialogs.tsx';
import type { UploadTab } from './Dialogs.tsx';

export function App() {
  const sim = useSim();
  const [k, setK] = useState<number | null>(null);
  const [fromX, setFromX] = useState(0);
  const [focus, setFocus] = useState<[number, number]>([0, 0]);
  const [dlg, setDlg] = useState<null | 'arch' | 'json' | 'guide' | 'upload'>(null);
  const [dropFile, setDropFile] = useState<{ file: File; tab: UploadTab } | undefined>(undefined);
  const [dragging, setDragging] = useState(false);
  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false);
    const f = e.dataTransfer.files[0]; if (!f || sim.playing) return;
    const tab: UploadTab = /\.json$/i.test(f.name) && f.size < 1_000_000 && looksLikeModel(await f.text()) ? 'model' : 'data';
    setDropFile({ file: f, tab }); setDlg('upload');
  };
  const [zoom, setZoom] = useState(1);
  const L = sim.layers.length;

  // keep the pinned layer valid after architecture changes
  useEffect(() => { if (k !== null && k > L) setK(L); }, [k, L]);

  // play loop (§4 speeds)
  useEffect(() => {
    if (!sim.playing) return;
    let id = 0;
    const loop = () => {
      const sp = sim.playSpeed;
      sim.tick(sp === 'fast' ? 8 : 1e9, sp === '1x' ? 1 : sp === '10x' ? 10 : 100);
      if (sim.playing) id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [sim, sim.playing]);

  const open = useCallback((layer: number, x: number) => { setFromX(Math.max(0, x - 140)); setK(layer); }, []);
  const zoomOut = useCallback(() => setK(null), []);

  // global shortcuts with input-focus suppression (§3.2)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (dlg) return;
      if (isTyping()) { if (e.key === 'Escape') (document.activeElement as HTMLElement).blur(); return; }
      if (k === null) return;
      if (e.key === 'Escape') { e.preventDefault(); setK(null); }
      else if (e.key === '[' || e.key === 'PageUp') { e.preventDefault(); setK(Math.max(0, k - 1)); }
      else if (e.key === ']' || e.key === 'PageDown') { e.preventDefault(); setK(Math.min(L, k + 1)); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [k, L, dlg]);

  // desktop-first layout: scale the 1280 px workspace down on narrower windows
  useEffect(() => {
    const fit = () => setZoom(Math.min(1, window.innerWidth / 1280));
    fit(); window.addEventListener('resize', fit); return () => window.removeEventListener('resize', fit);
  }, []);

  // dev-only benchmark harness: ?devBenchmark=max6x16 or #devbenchmark-max6x16
  useEffect(() => {
    if (/devBenchmark=max6x16/.test(location.search) || location.hash === '#devbenchmark-max6x16') sim.loadBenchmark();
  }, [sim]);

  const crumb = k === null ? null : k === 0 ? 'Layer 0 (Input)' : `Layer ${k} (${sim.layers[k - 1]?.kind === 'output' ? 'Output' : 'Hidden'})`;
  const dead = sim.lastEventNote && sim.state === 'UPDATED';
  return <div className="app" style={zoom < 1 ? { zoom, height: `${100 / zoom}vh` } : undefined}>
    <TopBar crumb={crumb} onZoomOut={zoomOut} openDialog={setDlg} />
    <main className="work" onDragOver={e => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDragging(true); } }} onDragLeave={e => { if (e.currentTarget === e.target) setDragging(false); }} onDrop={onDrop}>
      {dragging && <div className="dropcover">Drop a model (.json) or a dataset (.csv / .json) to upload it</div>}
      {k === null ? <Macro onOpen={open} focus={focus} setFocus={setFocus} /> : <CloseLayerCtx.Provider value={zoomOut}><Micro k={k} setK={setK} fromX={fromX} /></CloseLayerCtx.Provider>}
      <div aria-live="assertive">{sim.state === 'DIVERGED' && <div className="banner div">Training diverged (NaN / Infinity detected). Try a smaller η.<button className="btn" onClick={() => sim.resetWeights()}>Reset Weights</button></div>}</div>
      <div aria-live="polite">{sim.state === 'BACKWARDED' && k === null && <div className="banner ev" style={{ background: '#1A1406' }}>
        <b>Gradients computed.</b> See the backpropagation math (chain rule, ∂L/∂W, update preview):
        {Array.from({ length: L }, (_, i) => L - i).map(l => <button key={l} className="btn" onClick={() => open(l, 300)}>Layer {l}{l === L ? ' (Output)' : ''}</button>)}
      </div>}</div>
      <div aria-live="polite">{dead && k === null && <div className="banner ev"><b>Auto-paused:</b> {sim.lastEventNote}. <button className="btn" onClick={() => open(sim.deadEvent?.layer ?? 1, 300)}>Inspect Layer {sim.deadEvent?.layer}</button></div>}</div>
      <div aria-live="polite">{sim.toast && <div className="toast">{sim.toast}<button onClick={() => sim.dismissToast()} aria-label="Dismiss">✕</button></div>}</div>
    </main>
    <StatusBar />
    {dlg === 'arch' && <ArchDialog onClose={() => setDlg(null)} />}
    {dlg === 'json' && <JsonDialog onClose={() => setDlg(null)} />}
    {dlg === 'guide' && <GuideDialog onClose={() => setDlg(null)} />}
    {dlg === 'upload' && <UploadDialog initial={dropFile} onClose={() => { setDlg(null); setDropFile(undefined); }} />}
  </div>;
}
