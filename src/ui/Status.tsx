import { useMemo, useRef, useState } from 'react';
import { useActive } from './common.tsx';
import type { ReactNode } from 'react';
import { useSize } from './Macro.tsx';
import { C, fmt } from '../notation.ts';
import type { LossPoint } from '../sim.ts';

/** Largest-Triangle-Three-Buckets downsampling. */
export function lttb(data: LossPoint[], threshold: number): LossPoint[] {
  if (data.length <= threshold || threshold < 3) return data;
  const out: LossPoint[] = [data[0]];
  const every = (data.length - 2) / (threshold - 2);
  let a = 0;
  for (let i = 0; i < threshold - 2; i++) {
    const s = Math.floor((i + 1) * every) + 1, e = Math.min(Math.floor((i + 2) * every) + 1, data.length);
    let ax = 0, ay = 0; for (let j = s; j < e; j++) { ax += data[j].epoch; ay += data[j].loss; } ax /= (e - s) || 1; ay /= (e - s) || 1;
    const rs = Math.floor(i * every) + 1, re = Math.floor((i + 1) * every) + 1;
    let best = -1, bi = rs;
    for (let j = rs; j < re; j++) {
      const area = Math.abs((data[a].epoch - ax) * (data[j].loss - data[a].loss) - (data[a].epoch - data[j].epoch) * (ay - data[a].loss));
      if (area > best) { best = area; bi = j; }
    }
    out.push(data[bi]); a = bi;
  }
  out.push(data[data.length - 1]);
  return out;
}

function LossChart({ expanded, setExpanded }: { expanded: boolean; setExpanded: (v: boolean) => void }) {
  const sim = useActive();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [logY, setLogY] = useState(true);
  const [cross, setCross] = useState<number | null>(null);
  const bounds = useRef({ hi: 1, lo: 1e-4, preset: '' });
  const key = sim.playing ? Math.floor(performance.now() / 100) : sim.version; // 10 Hz while PLAYING
  const conv = sim.convergenceLoss;
  const view = useMemo(() => {
    const ds = lttb(sim.datasetLossHistory, 500), ss = lttb(sim.sampleLossHistory, 500);
    const all = [...ds, ...ss].map(p => p.loss).filter(v => v > 0);
    const bk = `${sim.presetId}|${sim.lossFunction}`;
    if (bounds.current.preset !== bk || sim.datasetLossHistory.length <= 1) bounds.current = { hi: 1, lo: Math.min(1e-4, conv / 100), preset: bk };
    const mx = Math.max(...all, conv);
    while (bounds.current.hi < mx) bounds.current.hi *= 10;
    const mn = Math.min(...all);
    while (all.length && bounds.current.lo > mn && bounds.current.lo > 1e-12) bounds.current.lo /= 10;
    const xMax = Math.max(10, sim.datasetLossHistory.length ? sim.datasetLossHistory[sim.datasetLossHistory.length - 1].epoch : 0, sim.stepCount / sim.N);
    return { ds, ss, xMax, hi: bounds.current.hi, lo: bounds.current.lo };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, logY]);
  const padL = 46, padR = 54, padT = 8, padB = 18;
  const X = (e: number) => padL + (e / view.xMax) * (w - padL - padR);
  const linHi = Math.max(conv * 2, ...view.ds.map(p => p.loss), ...view.ss.map(p => p.loss));
  const Y = (v: number) => {
    const t = logY ? (Math.log10(Math.max(v, view.lo)) - Math.log10(view.lo)) / (Math.log10(view.hi) - Math.log10(view.lo)) : v / linHi;
    return padT + (1 - Math.min(1, Math.max(0, t))) * (h - padT - padB);
  };
  const line = (pts: LossPoint[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.epoch).toFixed(1)},${Y(p.loss).toFixed(1)}`).join('');
  const ticks: number[] = [];
  if (logY) for (let v = view.hi; v >= view.lo * 0.999; v /= 10) ticks.push(v);
  else for (let i = 0; i <= 4; i++) ticks.push((linHi * i) / 4);
  const xt: number[] = []; const raw = view.xMax / 6, mag = Math.pow(10, Math.floor(Math.log10(raw))); const step = [1, 2, 5, 10].map(m => m * mag).find(v => v >= raw) ?? 10 * mag;
  for (let e = 0; e <= view.xMax + 1e-9; e += step) xt.push(e);
  const last = sim.datasetLossHistory[sim.datasetLossHistory.length - 1];
  const hist = sim.datasetLossHistory;
  const crossPt = cross !== null && hist.length ? hist[Math.min(hist.length - 1, Math.max(0, cross))] : null;
  const emaAt = (e: number) => { const s = sim.sampleLossHistory; let best: LossPoint | null = null; for (let i = s.length - 1; i >= 0; i--) if (s[i].epoch <= e) { best = s[i]; break; } return best?.loss; };
  const nearest = (px: number) => { const e = ((px - padL) / (w - padL - padR)) * view.xMax; let bi = 0, bd = Infinity; hist.forEach((p, i) => { const d = Math.abs(p.epoch - e); if (d < bd) { bd = d; bi = i; } }); return bi; };
  return <div className="chart">
    <header>
      <b>Loss Function · {sim.lossFunction === 'cce' ? 'cce' : sim.lossFunction.toUpperCase()}</b>
      {sim.playing ? <span className="live">● LIVE</span> : <span className="paused">paused</span>}
      <span className="legend"><i /> Full-Dataset Loss</span>
      <span className="legend"><i style={{ opacity: 0.35 }} /> Sample loss (EMA)</span>
      <span className="legend"><i style={{ background: `repeating-linear-gradient(90deg, ${C.bwd} 0 4px, transparent 4px 7px)` }} /> target {conv}</span>
      <span style={{ flex: 1 }} />
      <button className="btn mini" onClick={() => setLogY(!logY)} aria-label="Toggle y scale">y: {logY ? 'log' : 'linear'} ▾</button>
      <button className="btn mini" onClick={() => setExpanded(!expanded)} aria-label={expanded ? 'Shrink chart' : 'Enlarge chart'}>⤢</button>
    </header>
    <div className="plot" ref={ref}>
      <svg tabIndex={0} role="group" aria-label="Live loss chart. Use left and right arrow keys to move the crosshair."
        onMouseMove={e => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(); setCross(nearest(e.clientX - r.left)); }} onMouseLeave={() => setCross(null)}
        onKeyDown={e => { if (!hist.length) return; if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); setCross(c => Math.max(0, (c ?? hist.length) - 1)); } if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); setCross(c => Math.min(hist.length - 1, (c ?? -1) + 1)); } }}
        onBlur={() => setCross(null)}>
        {ticks.map((t, i) => <g key={i}><line x1={padL} x2={w - padR} y1={Y(t)} y2={Y(t)} stroke="#1E293B" /><text x={padL - 6} y={Y(t) + 3} textAnchor="end" fill="#64748B" fontSize={10}>{logY ? (t >= 1 ? t.toFixed(0) : t.toPrecision(1)) : t.toFixed(3)}</text></g>)}
        {xt.map((e, i) => <text key={i} x={X(e)} y={h - 4} textAnchor="middle" fill="#64748B" fontSize={10}>{Math.round(e)}</text>)}
        <line x1={padL} x2={w - padR} y1={Y(conv)} y2={Y(conv)} stroke={C.bwd} strokeDasharray="5 4" />
        <text x={padL + 4} y={Y(conv) - 3} fill={C.bwd} fontSize={9.5}>convergenceLoss {conv}</text>
        <defs><clipPath id="plotclip"><rect x={padL} y={0} width={Math.max(0, w - padL - padR + 6)} height={h} /></clipPath></defs>
        <g clipPath="url(#plotclip)">
        <path d={line(view.ss)} fill="none" stroke={C.fwd} strokeOpacity={0.35} strokeWidth={1.2} />
        <path d={line(view.ds)} fill="none" stroke={C.fwd} strokeWidth={2} /></g>
        {sim.events.map((ev, i) => ev.kind === 'dead'
          ? <g key={i}><line x1={X(ev.epoch)} x2={X(ev.epoch)} y1={padT} y2={h - padB} stroke={C.bwd} strokeWidth={2} /><title>{ev.note}</title></g>
          : <g key={i}><circle cx={X(ev.epoch)} cy={Y(ev.loss)} r={5} fill="#EF4444" /><title>Diverged after this point</title></g>)}
        {last && <g><circle cx={X(last.epoch)} cy={Y(last.loss)} r={4} fill={C.fwd} stroke="#fff" /><text x={Math.min(X(last.epoch) + 6, w - 4)} y={Math.max(12, Y(last.loss) - 6)} fill="#E2E8F0" fontSize={11} textAnchor={X(last.epoch) > w - padR - 20 ? 'end' : 'start'} fontFamily="JetBrains Mono">{fmt(last.loss, 4)}</text></g>}
        {crossPt && <g><line x1={X(crossPt.epoch)} x2={X(crossPt.epoch)} y1={padT} y2={h - padB} stroke="#94A3B8" strokeDasharray="2 3" /><circle cx={X(crossPt.epoch)} cy={Y(crossPt.loss)} r={4} fill="#fff" /></g>}
      </svg>
      {crossPt && <div className="tip" style={{ left: Math.min(X(crossPt.epoch) + 10, w - 220), top: 4 }}>Epoch {crossPt.epoch} · Full-Dataset Loss {fmt(crossPt.loss, 4)} · Sample EMA {fmt(emaAt(crossPt.epoch), 4)}</div>}
      <div className="sr" aria-live="polite">{crossPt ? `Epoch ${crossPt.epoch}, full-dataset loss ${fmt(crossPt.loss, 4)}` : ''}</div>
      <table className="sr"><caption>Last 20 epoch points</caption><thead><tr><th>Epoch</th><th>Full-dataset loss</th></tr></thead>
        <tbody>{hist.slice(-20).map(p => <tr key={p.epoch}><td>{p.epoch}</td><td>{fmt(p.loss, 4)}</td></tr>)}</tbody></table>
    </div>
  </div>;
}

export function StatusBar({ right }: { right?: ReactNode }) {
  const sim = useActive();
  const [big, setBig] = useState(false);
  return <footer className={`status ${big ? 'big' : ''}`}>
    <div className="counters">
      <div className="ctr"><small>Epoch</small><b>{sim.epoch}</b></div>
      <div className="ctr"><small>Update Steps</small><b>{sim.stepCount}</b></div>
      <div className="ctr"><small>Active Sample</small><b>{sim.activeSampleIndex + 1} / {sim.N}</b></div>
      <div className="ctr"><small>Sample Loss</small><b>{sim.sampleLoss !== null ? fmt(sim.sampleLoss, 4) : '—'}</b></div>
      <div className="ctr"><small>Full-Dataset Loss</small><b className="fwd">{fmt(sim.datasetLoss, 4)}</b></div>
      <div className="ctr"><small>Parameters</small><b>{sim.paramCount}</b></div>
    </div>
    {right ?? <LossChart expanded={big} setExpanded={setBig} />}
  </footer>;
}
