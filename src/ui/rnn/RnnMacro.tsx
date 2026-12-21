// RNN L0 (§13.3): Unrolled (default) ↔ Folded view, hidden-state lane (and the LSTM cell-state lane), per-step
import { StageFrame } from '../StageFrame.tsx';
import { stage } from '../walk.ts';
import { justUpdated, unitChanges } from '../changes.ts';
import { UpdateNote, UPD } from '../UpdateNote.tsx';
// output probabilities with the scored targets, the Loss node and the gradient-through-time chart (§13.4).
import { useState } from 'react';
import type { KeyboardEvent, ReactElement } from 'react';
import { useRnn, Tex } from '../common.tsx';
import { useSize, reducedMotion, glowOpacity } from '../Macro.tsx';
import { C, cellBg, clamp, fmt } from '../../notation.ts';
import { probBg } from '../cnn/tensor.tsx';
import { GradThroughTime } from './RnnParts.tsx';

const texNum = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
export const rmsv = (v: number[] | undefined) => v && v.length ? Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length) : 0;

export function RnnMacro({ onOpen }: { onOpen: (t: number) => void }) {
  const sim = useRnn();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [folded, setFolded] = useState(false);
  const [hov, setHov] = useState<{ text: string; x: number; y: number } | null>(null);
  const m = sim.model, s = sim.sample, T = s.x.length, c = sim.cache, g = sim.grads, sc = sim.preset.scale;
  const stg = stage(sim);
  const upd = justUpdated(sim), rch = unitChanges(sim).get(-1);
  const updNote = upd && rch ? <UpdateNote eta={sim.learningRate} max={rch.max} what="Every cell is outlined: all timesteps share the same weights." /> : null;
  const lstm = m.cell === 'lstm', H = m.H, K = m.K;
  const lossW = 230, left = 70, right = w - lossW - 50;
  const colW = (right - left) / T;
  const chartH = 150;
  const top = 100, laneY = top + Math.min(250, (h - chartH - top - 40) * 0.62);
  const xs = Array.from({ length: T }, (_, t) => left + colW * (t + 0.5));
  const cellW = clamp(colW * 0.62, 46, 92), hcs = clamp(Math.floor(Math.min(110, laneY - top - 120) / H), 4, 12);
  const playing = sim.playing, rm = reducedMotion();
  const showBwd = sim.backwardOverlayEnabled && sim.state === 'BACKWARDED' && !!g;
  const pred = (t: number) => c?.steps[t] ? c.steps[t].p.indexOf(Math.max(...c.steps[t].p)) : -1;
  const n = s.mask.filter(Boolean).length;
  const onKey = (e: KeyboardEvent, t: number) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(t); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); const u = clamp(t + (e.key === 'ArrowRight' ? 1 : -1), 0, T - 1); sim.setScrub(u); (document.querySelector(`[data-step="${u}"]`) as HTMLElement | null)?.focus(); }
  };
  const lossNode = <div className="lossNode" style={{ left: w - lossW - 16, top: laneY - 60 }} aria-label="Loss node">
    <h4>Loss · cce</h4>
    <div style={{ textAlign: 'center', fontSize: 12 }}><Tex>{`L=-\\tfrac{1}{${n}}\\sum_{t\\in\\text{mask}}\\ln p_{t,y_t}${sim.sampleLoss !== null ? `=${texNum(sim.sampleLoss)}` : ''}`}</Tex></div>
    <div className="k"><span>scored steps</span><span className="tchip">{n} of {T}</span></div>
    <div className="k"><span>sample loss <Tex>{'L'}</Tex></span><span className="mono" style={{ color: sim.sampleLoss !== null ? 'var(--bwd)' : 'var(--dim)' }}>{sim.sampleLoss !== null ? fmt(sim.sampleLoss, 4) : 'press Loss'}</span></div>
    <div style={{ fontSize: 10.5, color: 'var(--dim)', marginTop: 4, textAlign: 'center' }}>targets <Tex>{'y_t'}</Tex> sit above each step (orange outline); dashed outlines are not scored</div>
  </div>;

  if (folded) {
    const t = sim.scrubT, st = c?.steps[t], cx = (left + right) / 2 - 80, cy = laneY + 10;
    return <div className="macro" ref={ref}>
      <ViewToggle folded={folded} setFolded={setFolded} />
      <svg role="group" aria-label="Folded RNN cell">
        <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#64748B" /></marker></defs>
        <rect x={cx - 90} y={cy - 55} width={180} height={110} rx={16} className="layerBox" fill="#14233B" stroke={C.fwd} strokeWidth={1.5} tabIndex={0} role="button" aria-label={`Recurrent cell at timestep ${t + 1}. Press Enter to open it.`} onClick={() => onOpen(t)} onKeyDown={e => onKey(e, t)} />
        {upd && <rect x={cx - 94} y={cy - 59} width={188} height={118} rx={18} fill="none" stroke={UPD} strokeWidth={2.5} pointerEvents="none" />}
        <text x={cx} y={cy - 22} textAnchor="middle" style={{ font: '600 15px Inter', fill: '#E2E8F0' }}>{lstm ? 'LSTM cell' : 'tanh cell'}</text>
        <text x={cx} y={cy + 2} textAnchor="middle" style={{ font: '12px Inter', fill: '#94A3B8' }}>the same weights at every step</text>
        <text x={cx} y={cy + 22} textAnchor="middle" style={{ font: '12px Inter', fill: '#94A3B8' }}>showing t = {t + 1} of {T}</text>
        <path d={`M${cx + 90},${cy} C${cx + 190},${cy} ${cx + 190},${cy - 130} ${cx},${cy - 130} C${cx - 190},${cy - 130} ${cx - 190},${cy} ${cx - 92},${cy}`} fill="none" stroke={C.fwd} strokeWidth={2} markerEnd="url(#arr)" />
        <text x={cx} y={cy - 138} textAnchor="middle" style={{ font: 'italic 14px Times New Roman', fill: '#94A3B8' }}>{lstm ? 'hₜ and cₜ loop back as the next step’s hₜ₋₁, cₜ₋₁' : 'hₜ loops back as the next step’s hₜ₋₁'}</text>
        <line x1={cx} y1={cy + 110} x2={cx} y2={cy + 57} stroke="#64748B" markerEnd="url(#arr)" />
        <rect x={cx - 26} y={cy + 110} width={52} height={34} rx={8} fill="#1E293B" stroke="#475569" />
        <text x={cx} y={cy + 133} textAnchor="middle" style={{ font: '700 16px JetBrains Mono', fill: '#E2E8F0' }}>{sim.vocab[s.x[t]]}</text>
        <text x={cx + 40} y={cy + 132} style={{ font: 'italic 13px Times New Roman', fill: '#94A3B8' }}>x{sub(t + 1)}</text>
        {st && <g>{st.p.map((p, k) => <g key={k}><rect x={cx + 260} y={cy - 55 + k * 16} width={Math.max(2, p * 110)} height={13} rx={2} fill={probBg(Math.max(p, 0.1))} />
          <text x={cx + 252} y={cy - 45 + k * 16} textAnchor="end" style={{ font: '11px JetBrains Mono', fill: k === s.y[t] && s.mask[t] ? '#FCD9A0' : '#94A3B8' }}>{sim.classes[k]}</text>
          <text x={cx + 264 + Math.max(2, p * 110)} y={cy - 45 + k * 16} style={{ font: '10px JetBrains Mono', fill: '#94A3B8' }}>{fmt(p, 3)}</text></g>)}</g>}
        <line x1={cx + 90} y1={cy - 55 + K * 8} x2={cx + 236} y2={cy - 55 + K * 8} stroke="#64748B" markerEnd="url(#arr)" /><text x={cx + 200} y={cy - 40 + K * 8} textAnchor="middle" style={{ font: 'italic 12px Times New Roman', fill: '#94A3B8' }}>h{sub(t + 1)}</text>
        {st && <text x={cx + 260} y={cy - 64} style={{ font: '12px Inter', fill: '#94A3B8' }}>p{sub(t + 1)} = softmax(W_hy h{sub(t + 1)} + b_y)</text>}
      </svg>
      {lossNode}
      <Scrubber />
      {updNote ?? <div className="canvasNote">Folded view: one cell with a loop. Unrolling copies the same cell once per timestep. Use the slider or ← / → to pick t.</div>}
    </div>;
  }

  const els: ReactElement[] = [], lanes: ReactElement[] = [], parts: ReactElement[] = [];
  const cy = laneY, cTop = cy - 34, cH = 68;
  // h0 / c0
  lanes.push(<g key="h0"><text x={left - 8} y={cy + 4} textAnchor="end" style={{ font: 'italic 12px Times New Roman', fill: '#94A3B8' }}>h₀ = 0</text>
    {lstm && <text x={left - 8} y={cy - 26} textAnchor="end" style={{ font: 'italic 12px Times New Roman', fill: '#94A3B8' }}>c₀ = 0</text>}</g>);
  for (let t = 0; t < T; t++) {
    const x = xs[t], st = c?.steps[t], on = sim.scrubT === t;
    const xa = t === 0 ? left : xs[t - 1] + cellW / 2, xb = x - cellW / 2;
    // hidden-state lane h_{t-1} → h_t
    lanes.push(<line key={`hl${t}`} x1={xa} y1={cy} x2={xb - 2} y2={cy} stroke={C.fwd} strokeOpacity={0.7} strokeWidth={2} markerEnd="url(#arr2)" />);
    if (lstm) lanes.push(<line key={`cl${t}`} x1={xa} y1={cy - 26} x2={xb - 2} y2={cy - 26} stroke={C.prob} strokeOpacity={0.55} strokeWidth={3} />);
    if (showBwd) {
      const op = g!.dh[t] ? 0.1 + 0.8 * glowOpacity(rmsv(g!.dh[t])) : 0;
      lanes.push(<line key={`bl${t}`} x1={xa} y1={cy + 4} x2={xb} y2={cy + 4} stroke={C.bwd} strokeOpacity={op} strokeWidth={4}><title>{`Backward: RMS(δʰ at t = ${t + 1}) = ${g!.dh[t] ? fmt(rmsv(g!.dh[t]), 4) : 'not computed yet'}`}</title></line>);
    }
    if (!rm && (playing || sim.state === 'FORWARDED')) parts.push(<circle key={`pf${t}`} r={3.5} fill={C.fwd}><animateMotion dur="0.7s" begin={`${playing ? 0 : t * 0.25}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={`M${xa},${cy} L${xb},${cy}`} /></circle>);
    if (showBwd && !rm) parts.push(<circle key={`pb${t}`} r={3.5} fill={C.bwd}><animateMotion dur="0.9s" repeatCount="indefinite" path={`M${xb},${cy + 4} L${xa},${cy + 4}`} /></circle>);
    // the cell copy
    els.push(<g key={`c${t}`}>
      <rect data-step={t} x={x - cellW / 2} y={cTop} width={cellW} height={cH} rx={10} className={`layerBox ${on ? 'hl' : ''}`} fill={on ? '#1B3050' : '#14233B'} stroke={on ? C.fwd : '#3B5676'} strokeWidth={on ? 2 : 1}
        tabIndex={0} role="button" aria-label={`Timestep ${t + 1}: input ${sim.vocab[s.x[t]]}${st ? `, predicts ${sim.classes[pred(t)]}` : ''}. Press Enter to open it.`}
        onClick={() => onOpen(t)} onKeyDown={e => onKey(e, t)} onMouseEnter={() => sim.setScrub(t)}><title>Click to open timestep {t + 1}</title></rect>
      {upd && <rect x={x - cellW / 2 - 3} y={cTop - 3} width={cellW + 6} height={cH + 6} rx={12} fill="none" stroke={UPD} strokeWidth={2.5} pointerEvents="none" />}
      {stg && stg.view === t && <StageFrame x={x - cellW / 2} y={cTop} w={cellW} h={cH} color={stg.color} text={stg.text} rx={10} />}
      <text x={x} y={cTop + 16} textAnchor="middle" pointerEvents="none" style={{ font: '600 12px Inter', fill: '#E2E8F0' }}>{lstm ? 'LSTM' : 'tanh'}</text>
      <text x={x} y={cTop + 30} textAnchor="middle" pointerEvents="none" style={{ font: '10px Inter', fill: '#7D8DA6' }}>shared W</text>
      {/* h_t strip */}
      {Array.from({ length: H }, (_, j) => { const v = st?.h[j]; const ww = Math.min(cellW - 10, H * 7) / H;
        return <rect key={j} x={x - (ww * H) / 2 + j * ww} y={cTop + cH - 22} width={ww - 1} height={14} rx={1.5} fill={v === undefined ? C.zero : cellBg(v, sc.activation)}
          onMouseEnter={() => setHov({ text: `h_${t + 1}[${j + 1}] = ${v === undefined ? 'not computed' : fmt(v, 4)}${sim.datasetSaturated[j] ? ' · saturated' : ''}`, x: x + cellW / 2, y: cTop + cH })} onMouseLeave={() => setHov(null)} />; })}
      <text x={x + cellW / 2 + 3} y={cTop + cH - 11} style={{ font: 'italic 11px Times New Roman', fill: '#94A3B8' }}>h</text>
      {/* x_t chip */}
      <line x1={x} y1={cTop + cH + 34} x2={x} y2={cTop + cH + 4} stroke="#64748B" markerEnd="url(#arr)" />
      <rect x={x - 17} y={cTop + cH + 34} width={34} height={26} rx={7} fill="#1E293B" stroke="#475569" />
      <text x={x} y={cTop + cH + 52} textAnchor="middle" style={{ font: '700 14px JetBrains Mono', fill: '#E2E8F0' }}>{sim.vocab[s.x[t]]}</text>
      <text x={x} y={cTop + cH + 74} textAnchor="middle" style={{ font: 'italic 11px Times New Roman', fill: '#7D8DA6' }}>x{sub(t + 1)}</text>
      {/* p_t bars */}
      <line x1={x} y1={cTop - 4} x2={x} y2={cTop - 18} stroke="#64748B" markerEnd="url(#arr)" />
      {Array.from({ length: K }, (_, k) => { const p = st?.p[k]; const bh = Math.min(16, Math.floor(120 / K)); const y0 = cTop - 24 - (K - k) * bh;
        const tgt = s.y[t] === k, scored = s.mask[t];
        return <g key={k} onMouseEnter={() => setHov({ text: `p_${t + 1}(${sim.classes[k]}) = ${p === undefined ? 'not computed' : fmt(p, 4)}${tgt ? (scored ? ' · target' : ' · target, not scored') : ''}`, x: x + cellW / 2, y: y0 })} onMouseLeave={() => setHov(null)}>
          <rect x={x - cellW / 2 + 12} y={y0} width={cellW - 14} height={bh - 1} rx={1.5} fill="#111A2C" />
          <rect x={x - cellW / 2 + 12} y={y0} width={p === undefined ? 0 : Math.max(1, p * (cellW - 14))} height={bh - 1} rx={1.5} fill={p === undefined ? C.zero : probBg(Math.max(p, 0.12))} />
          {tgt && <rect x={x - cellW / 2 + 11} y={y0 - 1} width={cellW - 12} height={bh + 1} rx={2} fill="none" stroke={scored ? C.bwd : '#64748B'} strokeDasharray={scored ? undefined : '3 2'} strokeWidth={scored ? 1.5 : 1} />}
          {bh >= 9 && <text x={x - cellW / 2 + 9} y={y0 + bh - 3} textAnchor="end" style={{ font: '9.5px JetBrains Mono', fill: tgt && scored ? '#FCD9A0' : '#7D8DA6' }}>{sim.classes[k]}</text>}
        </g>; })}
      <text x={x} y={cTop - 30 - K * Math.min(16, Math.floor(120 / K))} textAnchor="middle" style={{ font: '11px Inter', fill: s.mask[t] ? '#FCD9A0' : '#64748B' }}>
        y{sub(t + 1)} = {sim.classes[s.y[t]]}{s.mask[t] ? '' : colW >= 120 ? ' · not scored' : ''}</text>
    </g>);
  }
  const lastX = xs[T - 1] + cellW / 2;
  return <div className="macro" ref={ref}>
    <ViewToggle folded={folded} setFolded={setFolded} />
    <svg role="group" aria-label={`Unrolled ${lstm ? 'LSTM' : 'RNN'} over ${T} timesteps`}>
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#64748B" /></marker>
        <marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={C.fwd} /></marker>
      </defs>
      <g>{lanes}</g>
      <line x1={lastX} y1={cy} x2={w - lossW - 20} y2={cy} stroke={C.bwd} strokeDasharray="4 4" strokeOpacity={0.5} />
      <g>{els}</g>
      <g pointerEvents="none">{parts}</g>
    </svg>
    {lossNode}
    <div style={{ position: 'absolute', left: left - 40, width: right - left + 40, top: h - chartH - 28, height: chartH }}>
      <GradThroughTime x0={40} xs={xs.map(x => x - left + 40)} compact />
    </div>
    {sim.cacheStale && !playing && !upd && <div className="tip" style={{ left: xs[0] - 30, top: cTop + cH + 86, borderColor: '#6B4A10', color: '#FCD9A0' }}>Stale: weights changed, click Forward</div>}
    {hov && <div className="tip" style={{ left: Math.min(hov.x, w - 260), top: hov.y }}>{hov.text}</div>}
    <Scrubber />
    {updNote ?? <div className="canvasNote">Unrolled view: the same cell (shared weights) copied once per timestep, joined by the hidden state h{lstm ? ' and the cell state c' : ''}. Click a step to open it.</div>}
    <p className="sr">{`${lstm ? 'LSTM' : 'Vanilla RNN'} unrolled over ${T} steps. Input ${s.x.map(k => sim.vocab[k]).join(' ')}. ${c ? `Predictions ${Array.from({ length: T }, (_, t) => pred(t) >= 0 ? sim.classes[pred(t)] : '·').join(' ')}.` : 'Not computed yet.'}`}</p>
  </div>;
}
const SUB = '₀₁₂₃₄₅₆₇₈₉';
export const sub = (n: number) => String(n).split('').map(d => SUB[+d]).join('');

function ViewToggle({ folded, setFolded }: { folded: boolean; setFolded: (v: boolean) => void }) {
  return <div className="seg" style={{ position: 'absolute', left: 14, top: 10, zIndex: 2 }} role="radiogroup" aria-label="RNN view">
    <button role="radio" aria-checked={!folded} className={`btn mini ${!folded ? 'on' : ''}`} onClick={() => setFolded(false)}>Unrolled</button>
    <button role="radio" aria-checked={folded} className={`btn mini ${folded ? 'on' : ''}`} onClick={() => setFolded(true)}>Folded</button>
  </div>;
}

/** View-only time scrubber (§13.3): moves the pinned timestep without changing the debugger state. */
export function Scrubber() {
  const sim = useRnn();
  const T = sim.T, t = sim.scrubT, c = sim.cache, sc = sim.preset.scale;
  return <div className="scrub">
    <label htmlFor="scrub" className="muted">Timestep</label>
    <input id="scrub" type="range" min={1} max={T} step={1} value={t + 1} aria-valuetext={`timestep ${t + 1} of ${T}`} onChange={e => sim.setScrub(+e.target.value - 1)} />
    <span className="mono">t = {t + 1} / {T}</span>
    <span className="seqsw"><span className="muted">Sequence</span>
      <button className="btn mini" aria-label="Previous sequence" disabled={sim.playing || sim.N < 2} onClick={() => sim.switchSample(sim.activeSampleIndex - 1)}>◀</button>
      <span className="mono">{sim.activeSampleIndex + 1} / {sim.N}</span>
      <button className="btn mini" aria-label="Next sequence" disabled={sim.playing || sim.N < 2} onClick={() => sim.switchSample(sim.activeSampleIndex + 1)}>▶</button></span>
    <div className="thumbs" aria-hidden="true">{Array.from({ length: T }, (_, u) => <button key={u} tabIndex={-1} className={`thumb ${u === t ? 'on' : ''}`} onClick={() => sim.setScrub(u)} title={`t = ${u + 1}: ${sim.vocab[sim.sample.x[u]]}`}>
      <span className="tok">{sim.vocab[sim.sample.x[u]]}</span>
      <span className="hs">{Array.from({ length: sim.model.H }, (_, j) => <i key={j} style={{ background: c?.steps[u] ? cellBg(c.steps[u].h[j], sc.activation) : C.zero }} />)}</span>
    </button>)}</div>
  </div>;
}
