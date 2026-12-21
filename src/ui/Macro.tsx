import { useEffect, useRef, useState } from 'react';
import { StageFrame } from './StageFrame.tsx';
import { justUpdated, mlpDelta, mlpMaxDelta, fmtD } from './changes.ts';
import { UpdateNote, ChangeChip, UPD } from './UpdateNote.tsx';
import { stage } from './walk.ts';
import type { KeyboardEvent, ReactElement } from 'react';
import { useSim, Tex, isTyping } from './common.tsx';
import { C, clamp, fmt } from '../notation.ts';
import { sanitizeSvgNum } from '../engine.ts';
import { N } from '../notation.ts';

export const reducedMotion = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
export const edgeWidth = (w: number) => sanitizeSvgNum(clamp(1 + 2.2 * Math.log(1 + Math.abs(w)), 1, 6), 1, 1, 6);
export const nodeOpacity = (a: number) => sanitizeSvgNum(clamp(Math.log(1 + Math.abs(a)) / Math.log(6), 0.12, 0.85), 0.12, 0.12, 0.85);
export const nodeFill = (a: number | undefined) => a === undefined || a === 0 || !Number.isFinite(a) ? C.zero : a > 0 ? C.pos : C.neg;
export const glowOpacity = (g: number) => sanitizeSvgNum(clamp(Math.log10(1 + 100 * Math.abs(g)) / 3, 0, 1), 0, 0, 1);

/** SVG label like a^(l)_i drawn with tspans. */
export function SvgSym({ x, y, base, sup, sub }: { x: number; y: number; base: string; sup: string | number; sub?: string | number }) {
  return <g className="nlabel" style={{ pointerEvents: 'none' }}>
    <text className="nlabel" x={x} y={y}>{base}</text>
    <text className="nlabel" x={x + 8} y={y - 6} style={{ fontSize: 9, fontStyle: 'normal' }}>({sup})</text>
    {sub !== undefined && <text className="nlabel" x={x + 8} y={y + 5} style={{ fontSize: 9, fontStyle: 'normal' }}>{sub}</text>}
  </g>;
}

interface Geo { x: number; ys: number[]; r: number }
export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 800, h: 500 });
  useEffect(() => {
    const el = ref.current; if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el); return () => ro.disconnect();
  }, []);
  return [ref, size] as const;
}

export function Macro({ onOpen, focus, setFocus }: { onOpen: (layer: number, fromX: number) => void; focus: [number, number]; setFocus: (f: [number, number]) => void }) {
  const sim = useSim();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [hov, setHov] = useState<[number, number] | null>(null);
  const [hovLayer, setHovLayer] = useState<number | null>(null);
  const L = sim.layers.length;
  const dims = [sim.inputDim, ...sim.layers.map(l => l.outputDim)];
  const lossW = 250, left = sim.dataset.meta?.columns ? 150 : 90, right = w - lossW - 80, top = 78, bottom = h - 44;
  const geo: Geo[] = dims.map((n, k) => {
    const x = L === 0 ? left : left + (k * (right - left)) / L;
    const sp = Math.min(84, (bottom - top) / Math.max(n, 1));
    const r = clamp(sp * 0.36, 7, 24);
    const mid = (top + bottom) / 2;
    return { x, r, ys: Array.from({ length: n }, (_, i) => mid + (i - (n - 1) / 2) * sp) };
  });
  const c = sim.cache, st = stage(sim);
  const acts: (number[] | undefined)[] = [sim.sample.x, ...sim.layers.map((_, l) => c?.a[l])];
  const zs: (number[] | undefined)[] = [undefined, ...sim.layers.map((_, l) => c?.z[l])];
  const outL = L; const outGeo = geo[L];
  const playing = sim.playing, rm = reducedMotion();
  const showBwd = sim.backwardOverlayEnabled && sim.state === 'BACKWARDED' && sim.grads;
  const showFwd = !rm && (playing || sim.state === 'FORWARDED');
  const totalEdges = sim.layers.reduce((s, l) => s + l.inputDim * l.outputDim, 0);
  const every = Math.max(1, Math.ceil(totalEdges / 160));
  const upd = justUpdated(sim), dMax = upd ? mlpMaxDelta(sim) : 0;
  const changes: ReactElement[] = [], chLabels: ReactElement[] = [];
  // the three biggest changes get a label "old → new" on the edge
  const top3 = new Set<string>();
  if (upd && dMax > 0) sim.layers.flatMap((_, l) => mlpDelta(sim, l)!.dW.flatMap((r, i) => r.map((v, j) => ({ k: `${l}-${i}-${j}`, a: Math.abs(v) })))).sort((a, b) => b.a - a.a).slice(0, 3).forEach(e => top3.add(e.k));

  const onKey = (e: KeyboardEvent<SVGGElement>, k: number, i: number) => {
    if (isTyping()) return;
    let nk = k, ni = i;
    if (e.key === 'ArrowUp') ni = i - 1; else if (e.key === 'ArrowDown') ni = i + 1;
    else if (e.key === 'ArrowLeft') nk = k - 1; else if (e.key === 'ArrowRight') nk = k + 1;
    else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(k, geo[k].x); return; } else return;
    e.preventDefault();
    nk = clamp(nk, 0, L); ni = clamp(ni, 0, dims[nk] - 1);
    setFocus([nk, ni]);
    (document.querySelector(`[data-n="${nk}-${ni}"]`) as SVGGElement | null)?.focus();
  };

  const edges: ReactElement[] = [], glows: ReactElement[] = [], parts: ReactElement[] = [];
  let ei = 0;
  sim.layers.forEach((Ly, l) => {
    const g0 = geo[l], g1 = geo[l + 1];
    Ly.weights.forEach((row, i) => row.forEach((wv, j) => {
      const x1 = g0.x + g0.r, y1 = g0.ys[j], x2 = g1.x - g1.r, y2 = g1.ys[i];
      const focusN = hov && ((hov[0] === l + 1 && hov[1] === i) || (hov[0] === l && hov[1] === j));
      const dimmed = hov && !focusN;
      const du = upd ? mlpDelta(sim, l) : null, dv = du ? du.dW[i][j] : 0, f = dMax > 0 ? Math.abs(dv) / dMax : 0;
      if (du && f > 0.02) changes.push(<line key={`u${l}-${i}-${j}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={UPD} strokeWidth={edgeWidth(wv) + 2 + 5 * f} strokeOpacity={dimmed ? 0.08 : 0.15 + 0.7 * f} strokeLinecap="round" />);
      edges.push(<line key={`e${l}-${i}-${j}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={wv >= 0 ? C.pos : C.neg}
        strokeWidth={edgeWidth(wv)} strokeOpacity={dimmed ? 0.15 : 0.8}>{du && <title>{`w(${l + 1})[${i + 1},${j + 1}]: ${fmtD(du.prevW[i][j])} → ${fmtD(wv)} (Δ ${dv >= 0 ? '+' : ''}${fmtD(dv)})`}</title>}</line>);
      if (du && top3.has(`${l}-${i}-${j}`) && !hov) { const t = 0.5, mx = x1 + (x2 - x1) * t, my = y1 + (y2 - y1) * t;
        chLabels.push(<g key={`ul${l}-${i}-${j}`} pointerEvents="none"><rect x={mx - 62} y={my - 10} width={124} height={19} rx={9} fill="#1E1B04" stroke={UPD} />
          <text x={mx} y={my + 4} textAnchor="middle" style={{ font: '600 10.5px JetBrains Mono', fill: '#FBF5B0' }}>{fmtD(du.prevW[i][j])} → {fmtD(wv)}</text></g>); }
      if (showBwd && sim.grads && sim.grads.dW[l]) {
        const gv = sim.grads.dW[l][i][j];
        glows.push(<line key={`g${l}-${i}-${j}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={C.bwd} strokeWidth={edgeWidth(wv) + 4}
          strokeOpacity={glowOpacity(gv)} filter={totalEdges < 200 ? 'url(#glow)' : undefined} />);
      }
      if ((ei++ % every) === 0 && !rm) {
        const delay = ((i * 7 + j * 3) % 10) / 10;
        if (showFwd) parts.push(<g key={`p${l}-${i}-${j}-${sim.version > 0 && playing ? 'p' : sim.stepCount}`}>
          <circle r={3.2} fill="#fff" stroke={C.surface} strokeWidth={1}><animateMotion dur={playing ? '0.9s' : '0.7s'} begin={`${playing ? delay : l * 0.45}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={`M${x1},${y1} L${x2},${y2}`} /></circle>
          <circle r={1.6} fill={C.fwd}><animateMotion dur={playing ? '0.9s' : '0.7s'} begin={`${playing ? delay : l * 0.45}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={`M${x1},${y1} L${x2},${y2}`} /></circle></g>);
        if (showBwd) parts.push(<g key={`b${l}-${i}-${j}`}>
          <circle r={3.2} fill="#fff" stroke={C.surface} strokeWidth={1}><animateMotion dur="1.1s" begin={`${delay}s`} repeatCount="indefinite" path={`M${x2},${y2} L${x1},${y1}`} /></circle>
          <circle r={1.7} fill={C.bwd}><animateMotion dur="1.1s" begin={`${delay}s`} repeatCount="indefinite" path={`M${x2},${y2} L${x1},${y1}`} /></circle></g>);
      }
    }));
  });

  // loss node position
  const lx = outGeo.x + outGeo.r + 70, ly = outGeo.ys.length ? (outGeo.ys[0] + outGeo.ys[outGeo.ys.length - 1]) / 2 : h / 2;
  const K = sim.layers[L - 1].outputDim;
  const lossTex = sim.lossFunction === 'mse'
    ? (K === 1 ? `L=\\tfrac12\\big(${N.output.katex(outL, '1')}-${N.target.katex(0, '1')}\\big)^2` : `L=\\tfrac{1}{2K}\\sum_k\\big(${N.output.katex(outL, 'k')}-${N.target.katex(0, 'k')}\\big)^2`)
    : `L=-\\tfrac1K\\sum_k\\big[y_k\\ln ${N.output.katex(outL, 'k')} + (1-y_k)\\ln(1-${N.output.katex(outL, 'k')})\\big]`;
  const tipNode = hov ? (() => {
    const [k, i] = hov; const g = geo[k]; if (!g) return null;
    const a = acts[k]?.[i], z = zs[k]?.[i];
    return <div className="tip" style={{ left: g.x + g.r + 10, top: g.ys[i] - 14 }}>
      {k === 0 ? <><Tex>{N.input.katex(0, String(i + 1))}</Tex> = {fmt(a, 4)}</> :
        z === undefined ? <>Press <b>Forward</b> to compute <Tex>{N.z.katex(k, String(i + 1))}</Tex></> :
          <><Tex>{N.z.katex(k, String(i + 1))}</Tex> = {fmt(z, 3)} → <Tex>{N.a.katex(k, String(i + 1))}</Tex> = {fmt(a, 3)}</>}
      {k > 0 && sim.datasetDead[k - 1]?.[i] && <div style={{ color: 'var(--bad)' }}>Dead: z ≤ 0 for every sample, so it outputs 0 and gets zero gradient.</div>}
      {k > 0 && sim.datasetSaturated[k - 1]?.[i] && <div style={{ color: 'var(--prob)' }}>Saturated: |f′(z)| &lt; 0.01 for every sample.</div>}
    </div>;
  })() : null;

  return (
    <div className="macro" ref={ref}>
      <svg role="group" aria-label="Full network">
        <defs>
          <filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3" /></filter>
        </defs>
        {geo.map((g, k) => {
          const bw = Math.max(110, g.r * 2 + 90);
          return <g key={`box${k}`}><rect className={`layerBox ${hovLayer === k ? 'hl' : ''}`} x={g.x - bw / 2} y={top - 50} width={bw} height={bottom - top + 64} rx={12}
            onClick={() => onOpen(k, g.x)} onMouseEnter={() => setHovLayer(k)} onMouseLeave={() => setHovLayer(null)}><title>Click to pin {k === 0 ? 'Layer 0 (Input)' : `Layer ${k}`} to the left edge</title></rect>
            {st && st.view === k && <StageFrame x={g.x - bw / 2} y={top - 50} w={bw} h={bottom - top + 64} color={st.color} text={st.text} tag={'CURRENT LAYER'} />}</g>;
        })}
        <g>{glows}</g>
        <g>{changes}</g>
        <g>{edges}</g>
        <line x1={outGeo.x + outGeo.r} y1={ly} x2={lx} y2={ly} stroke={C.bwd} strokeDasharray="4 4" strokeOpacity={0.6} />
        <g>{parts}</g>
        {upd && sim.layers.map((_, l) => { const du = mlpDelta(sim, l); if (!du) return null; const all = [...du.dW.flat(), ...(sim.lastUpdate[l]?.deltaB ?? [])]; const mx = Math.max(...all.map(Math.abs));
          return <ChangeChip key={`cc${l}`} x={geo[l + 1].x} y={top - 74} c={{ max: mx, rms: Math.sqrt(all.reduce((s2, v) => s2 + v * v, 0) / all.length), n: all.length }} top={dMax} />; })}
        {geo.map((g, k) => g.ys.map((y, i) => {
          const a = acts[k]?.[i], z = zs[k]?.[i];
          const known = a !== undefined;
          const dead = k > 0 && sim.datasetDead[k - 1]?.[i];
          const sat = k > 0 && sim.datasetSaturated[k - 1]?.[i];
          const inactive = k > 0 && z !== undefined && z <= 0 && (sim.layers[k - 1].activation === 'relu' || sim.layers[k - 1].activation === 'leaky_relu') && !dead;
          const focusable = focus[0] === k && focus[1] === i;
          return (
            <g key={`n${k}-${i}`} data-n={`${k}-${i}`} className={`neuron ${hov && hov[0] === k && hov[1] === i ? 'hov' : ''}`} tabIndex={focusable ? 0 : -1} role="button"
              aria-label={`${k === 0 ? N.input.plain(0, String(i + 1)) : N.a.plain(k, String(i + 1))} = ${known ? fmt(a, 4) : 'not computed'}${dead ? ', dead' : ''}${sat ? ', saturated' : ''}`}
              onMouseEnter={() => setHov([k, i])} onMouseLeave={() => setHov(null)} onFocus={() => { setHov([k, i]); setFocus([k, i]); }} onBlur={() => setHov(null)}
              onClick={() => onOpen(k, g.x)} onKeyDown={e => onKey(e, k, i)}>
              <circle cx={g.x} cy={y} r={g.r} fill={C.surface} />
              <circle cx={g.x} cy={y} r={g.r} fill={nodeFill(known ? a : undefined)} fillOpacity={known && a !== 0 ? nodeOpacity(a!) : 1} />
              <circle className="ring" cx={g.x} cy={y} r={g.r} fill="none" stroke={dead ? C.bwd2 : inactive ? '#475569' : '#64748B'} strokeWidth={dead ? 2.5 : 1.3} strokeDasharray={inactive ? '3 3' : undefined} strokeOpacity={sim.cacheStale ? 0.5 : 1} />
              {g.r >= 14 && <text x={g.x} y={y + 4} textAnchor="middle" opacity={sim.cacheStale ? 0.55 : 1}>{known ? fmt(a, 3) : '·'}</text>}
              {g.r >= 10 && <SvgSym x={g.x + g.r + 6} y={y + 4} base="a" sup={k} sub={i + 1} />}
              {k === L && sim.dataset.meta?.classes && <text x={g.x + g.r + 30} y={y + 4} style={{ font: '11px Inter', fill: '#94A3B8' }}>{sim.dataset.meta.classes[i]}</text>}
              {k === 0 && sim.dataset.meta?.columns && g.r >= 10 && <text x={g.x - g.r - 6} y={y + 4} textAnchor="end" style={{ font: '11px Inter', fill: '#94A3B8' }}>{sim.dataset.meta.columns.inputs[i]?.slice(0, 14)}</text>}
              {dead && <g><rect x={g.x - 17} y={y - g.r - 15} width={34} height={13} rx={6} fill={C.bwd2} /><text className="badge" x={g.x} y={y - g.r - 5.5} textAnchor="middle" fill="#fff" style={{ font: '700 9px Inter' }}>DEAD</text></g>}
              {sat && !dead && <g><rect x={g.x - 25} y={y - g.r - 15} width={50} height={13} rx={6} fill={C.prob} /><text x={g.x} y={y - g.r - 5.5} textAnchor="middle" fill="#1a1a1a" style={{ font: '700 9px Inter' }}>SATURATED</text></g>}
            </g>);
        }))}
        <g>{chLabels}</g>
      </svg>
      {geo.map((g, k) => {
        const Ly = sim.layers[k - 1];
        return <div key={`h${k}`} className="lhead" style={{ left: g.x, top: top - 44 }}>
          <b>{k === 0 ? 'Layer 0 · Input' : `Layer ${k} · ${Ly.kind === 'output' ? 'Output' : 'Hidden'} (${({ relu: 'ReLU', leaky_relu: 'Leaky ReLU', sigmoid: 'Sigmoid', tanh: 'Tanh', linear: 'Linear' } as Record<string, string>)[Ly.activation]})`}</b>
          {k === 0 ? <Tex>{`a^{(0)}\\in\\mathbb{R}^{${dims[0]}}`}</Tex> : <Tex>{`a^{(${k})}=${({ relu: '\\mathrm{ReLU}', leaky_relu: '\\mathrm{LReLU}', sigmoid: '\\sigma', tanh: '\\tanh', linear: '\\mathrm{id}' } as Record<string, string>)[Ly.activation]}(z^{(${k})})\\in\\mathbb{R}^{${dims[k]}}`}</Tex>}
        </div>;
      })}
      <div className="lossNode" style={{ left: lx, top: ly }} aria-label="Loss node">
        <h4>Loss · {sim.lossFunction.toUpperCase()}</h4>
        <div style={{ textAlign: 'center', fontSize: 12 }}><Tex>{lossTex}</Tex></div>
        <div className="k"><span>target {K > 1 ? <Tex>{'y'}</Tex> : <Tex>{'y_1'}</Tex>}</span><span className="tchip">{sim.sample.y.map(v => fmt(v, 3)).join(', ')}</span></div>
        <div className="k"><span>sample loss <Tex>{'L'}</Tex></span><span className="mono" style={{ color: sim.sampleLoss !== null ? 'var(--bwd)' : 'var(--dim)' }}>{sim.sampleLoss !== null ? fmt(sim.sampleLoss, 4) : 'press Loss'}</span></div>
        <div style={{ fontSize: 10.5, color: 'var(--dim)', marginTop: 4, textAlign: 'center' }}>the target y lives here, not on a neuron</div>
      </div>
      {upd && <UpdateNote eta={sim.lastUpdate[0]?.learningRate ?? sim.learningRate} max={dMax} what="Yellow = changed weights; brighter means a bigger change. Hover a line for old → new." />}
      {sim.cacheStale && !playing && !upd && <div className="tip" style={{ left: geo[1]?.x - 60, top: bottom + 6, pointerEvents: 'none', borderColor: '#6B4A10', color: '#FCD9A0' }}>Stale — weights changed, click Forward</div>}
      {tipNode}
      {!upd && <div className="canvasNote">Nodes show post-activation values. Hover a node for z → a. Click a layer to pin it to the left edge.</div>}
    </div>
  );
}
