import { useEffect, useState } from 'react';
import { CloseLayerCtx } from '../DockClose.tsx';
import { useRnn, isTyping } from '../common.tsx';
import { TopBar } from '../TopBar.tsx';
import { StatusBar } from '../Status.tsx';
import { JsonDialog, GuideDialog } from '../Dialogs.tsx';
import { RnnMacro, Scrubber } from './RnnMacro.tsx';
import { RnnMicro } from './RnnMicro.tsx';
import { RnnArchDialog } from './RnnArch.tsx';
import { RnnUploadDialog } from './RnnUpload.tsx';

export function RnnApp() {
  const sim = useRnn();
  const [open, setOpen] = useState(false);
  const [dlg, setDlg] = useState<null | 'arch' | 'json' | 'guide' | 'upload'>(null);
  const [zoom, setZoom] = useState(1);
  const t = sim.scrubT, T = sim.T;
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
      const inGrid = (document.activeElement as HTMLElement | null)?.closest?.('[role=grid], [role=tablist], [role=radiogroup], input');
      if (e.key === 'Escape' && open) { e.preventDefault(); setOpen(false); }
      else if (e.key === '[' || e.key === 'PageUp' || (e.key === 'ArrowLeft' && !inGrid)) { e.preventDefault(); sim.setScrub(sim.scrubT - 1); }
      else if (e.key === ']' || e.key === 'PageDown' || (e.key === 'ArrowRight' && !inGrid)) { e.preventDefault(); sim.setScrub(sim.scrubT + 1); }
    };
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey);
  }, [open, dlg, sim]);
  useEffect(() => { const fit = () => setZoom(Math.min(1, window.innerWidth / 1280)); fit(); window.addEventListener('resize', fit); return () => window.removeEventListener('resize', fit); }, []);
  const openT = (u: number) => { sim.setScrub(u); setOpen(true); };
  return <div className="app" style={zoom < 1 ? { zoom, height: `${100 / zoom}vh` } : undefined}>
    <TopBar crumb={open ? `Timestep ${t + 1}` : null} onZoomOut={() => setOpen(false)} openDialog={setDlg} />
    <main className="work rnnwork">
      {open ? <><CloseLayerCtx.Provider value={() => setOpen(false)}><RnnMicro t={Math.min(t, T - 1)} setT={u => sim.setScrub(u)} /></CloseLayerCtx.Provider><div className="scrubdock"><Scrubber /></div></> : <RnnMacro onOpen={openT} />}
      <div aria-live="assertive">{sim.state === 'DIVERGED' && <div className="banner div">Training diverged (NaN / Infinity detected). Try a smaller η or turn on gradient clipping.<button className="btn" onClick={() => sim.resetWeights()}>Reset Weights</button></div>}</div>
      <div aria-live="polite">{sim.state === 'BACKWARDED' && !open && <div className="banner ev" style={{ background: '#1A1406' }}>
        <b>Gradients computed through time.</b> {sim.warnings.map(w => w.text).join(' ')} <button className="btn" onClick={() => openT(sim.scrubT)}>See the BPTT math at t = {sim.scrubT + 1}</button>
        <button className="btn" onClick={() => openT(0)}>at t = 1</button>
      </div>}</div>
      <div aria-live="polite">{sim.state !== 'BACKWARDED' && !sim.playing && sim.warnings.length > 0 && !open && <div className="banner ev">{sim.warnings.map(w => <span key={w.kind}><b>{w.kind === 'vanishing' ? 'Vanishing gradient through time.' : 'Exploding gradient.'}</b> {w.text.replace(/^[^:]*: /, '')} </span>)}</div>}</div>
      <div aria-live="polite">{sim.toast && <div className="toast">{sim.toast}<button onClick={() => sim.dismissToast()} aria-label="Dismiss">✕</button></div>}</div>
    </main>
    <StatusBar />
    {dlg === 'arch' && <RnnArchDialog onClose={() => setDlg(null)} />}
    {dlg === 'json' && <JsonDialog onClose={() => setDlg(null)} />}
    {dlg === 'guide' && <GuideDialog onClose={() => setDlg(null)} />}
    {dlg === 'upload' && <RnnUploadDialog onClose={() => setDlg(null)} />}
  </div>;
}
