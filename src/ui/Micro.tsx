import { useEffect, useMemo, useState } from 'react';
import { DockX, useDockBlankClick } from './DockClose.tsx';
import { vc, vg } from './walk.ts';
import type { ReactNode } from 'react';
import { useSim, Tex, Matrix, col, Toggle, actLabel, actTex, Cap, ViewPicker } from './common.tsx';
import { N, C, fmt, fmtEq, clamp } from '../notation.ts';
import { act, dact, forward, backward } from '../engine.ts';
import type { ActivationType, DenseLayer } from '../engine.ts';
import { useSize, nodeFill, nodeOpacity, edgeWidth, SvgSym } from './Macro.tsx';
import type { Sim } from '../sim.ts';

type Hover = { kind: 'z' | 'W' | 'aPrev' | 'b' | 'a'; r: number; c: number } | null;

// ---------------- Left Dock (pinned at x = 0)
function Dock({ k, hovN, setHovN, fromX }: { k: number; hovN: number | null; setHovN: (i: number | null) => void; fromX: number }) {
  const blankClose = useDockBlankClick();
  const sim = useSim();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const isInput = k === 0;
  const Ly = sim.layers[k - 1];
  const n = isInput ? sim.inputDim : Ly.outputDim;
  const nPrev = isInput ? 0 : Ly.inputDim;
  const isOut = !isInput && Ly.kind === 'output';
  const H = h - 34;
  const sp = Math.min(isOut ? 120 : 74, (H - 60) / Math.max(n, 1));
  const r = clamp(sp * 0.36, 8, 22);
  const ys = Array.from({ length: n }, (_, i) => H / 2 + (i - (n - 1) / 2) * sp);
  const spP = Math.min(56, (H - 60) / Math.max(nPrev, 1));
  const ysP = Array.from({ length: nPrev }, (_, j) => H / 2 + (j - (nPrev - 1) / 2) * spP);
  const xG = 30, xN = isInput ? w * 0.45 : w * 0.62, rG = clamp(spP * 0.3, 5, 11);
  const a = isInput ? sim.sample.x : vc(sim, k)?.a[k - 1];
  const z = isInput ? undefined : vc(sim, k)?.z[k - 1];
  const aPrev = isInput ? undefined : k === 1 ? sim.sample.x : vc(sim, k)?.a[k - 2];
  const bundleX = (xG + xN) / 2;
  return (
    <aside className="dock" onClick={blankClose} style={{ ['--from' as string]: `${fromX}px` }} aria-label={`Pinned ${isInput ? 'Layer 0 (Input)' : Ly.name}`}>
      <header><span>{isInput ? 'LAYER 0 · INPUT' : `LAYER ${k} · ${isOut ? 'OUTPUT' : 'HIDDEN'} · ${actLabel[Ly.activation]}`}</span><span className="pin">📌 pinned<DockX /></span></header>
      <div ref={ref} style={{ position: 'absolute', inset: '34px 0 0 0' }}>
        <svg key={k} className="xfade" style={{ top: 0, height: '100%' }}>
          {!isInput && <>
            {ysP.map((y, j) => (<g key={`g${j}`} opacity={0.45}>
              <circle cx={xG} cy={y} r={rG} fill={nodeFill(aPrev?.[j])} fillOpacity={aPrev ? nodeOpacity(aPrev[j]) : 1} stroke="#64748B" strokeDasharray="2 2" />
              {/* bundled summary stubs */}
              <line x1={xG + rG} y1={y} x2={bundleX} y2={H / 2} stroke="#475569" strokeOpacity={hovN === null ? 0.5 : 0.15} />
            </g>))}
            <text x={xG} y={(ysP[ysP.length - 1] ?? H / 2) + rG + 18} textAnchor="middle" className="nlabel" style={{ fontSize: 11 }}>ghost a<tspan dy={-5} className="s">({k - 1})</tspan></text>
            {ys.map((y, i) => <line key={`s${i}`} x1={bundleX} y1={H / 2} x2={xN - r} y2={y} stroke="#475569" strokeOpacity={hovN === null ? 0.5 : 0.12} />)}
            {hovN !== null && hovN < n && Ly.weights[hovN]?.map((wv, j) => (
              <line key={`x${j}`} x1={xG + rG} y1={ysP[j]} x2={xN - r} y2={ys[hovN]} stroke={wv >= 0 ? C.pos : C.neg} strokeWidth={edgeWidth(wv)} strokeOpacity={0.9} />
            ))}
          </>}
          {ys.map((y, i) => {
            const v = a?.[i];
            return <g key={`n${i}`} className={`neuron ${hovN === i ? 'hov' : ''}`} onMouseEnter={() => setHovN(i)} onMouseLeave={() => setHovN(null)}
              tabIndex={0} role="button" aria-label={`${isInput ? N.input.plain(0, String(i + 1)) : N.a.plain(k, String(i + 1))} = ${v !== undefined ? fmt(v, 4) : 'not computed'}`}
              onFocus={() => setHovN(i)} onBlur={() => setHovN(null)}>
              <circle cx={xN} cy={y} r={r} fill={C.surface} />
              <circle cx={xN} cy={y} r={r} fill={nodeFill(v)} fillOpacity={v !== undefined && v !== 0 ? nodeOpacity(v) : 1} />
              <circle className="ring" cx={xN} cy={y} r={r} fill="none" stroke={!isInput && sim.datasetDead[k - 1]?.[i] ? C.bwd2 : '#64748B'} strokeWidth={1.3} />
              {r >= 13 && <text x={xN} y={y + 4} textAnchor="middle">{v !== undefined ? fmt(v, 3) : '·'}</text>}
              <SvgSym x={xN + r + 6} y={y + 4} base="a" sup={k} sub={i + 1} />
              {isOut && sim.dataset.meta?.classes && <text x={xN + r + 30} y={y + 4} style={{ font: '11px Inter', fill: '#94A3B8' }}>{sim.dataset.meta.classes[i]}</text>}
              {isOut && <>
                <text x={xN} y={y + r + 15} textAnchor="middle" className="nlabel" style={{ fontSize: 11 }}>z<tspan className="s" dy={-5}>({k})</tspan><tspan className="s" dx={-12} dy={9}>{i + 1}</tspan><tspan dy={-4} style={{ fontStyle: 'normal', fontFamily: 'JetBrains Mono', fontSize: 10.5 }}> = {z ? fmt(z[i], 3) : '·'}</tspan></text>
                <line x1={xN} y1={y + r + 22} x2={xN} y2={y + r + 32} stroke={C.bwd} strokeDasharray="3 3" />
                <rect x={xN - 38} y={y + r + 33} width={76} height={20} rx={5} fill="#1A1406" stroke="#6B4A10" />
                <text x={xN} y={y + r + 47} textAnchor="middle" style={{ font: '12px JetBrains Mono', fill: '#FCD9A0' }}>y{String(i + 1).replace(/\d/g, d => '₀₁₂₃₄₅₆₇₈₉'[+d])} = {fmt(sim.sample.y[i], 3)}</text>
              </>}
            </g>;
          })}
        </svg>
      </div>
    </aside>
  );
}

// ---------------- bounded numeric input
function NumIn({ value, onCommit, label, disabled }: { value: number; onCommit: (v: number) => boolean; label: string; disabled?: boolean }) {
  const [t, setT] = useState(String(value));
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setT(String(+value.toFixed(6))); setErr(null); }, [value]);
  const commit = () => {
    const v = Number(t.trim());
    if (t.trim() === '' || !Number.isFinite(v)) { setErr('Enter a finite number.'); return; }
    if (v < -100 || v > 100) { setErr('Must be between −100 and 100.'); return; }
    setErr(null); if (v !== value) onCommit(v);
  };
  return <span style={{ display: 'inline-flex', flexDirection: 'column' }}>
    <input className="num" aria-label={label} value={t} disabled={disabled} aria-invalid={!!err} onChange={e => setT(e.target.value)} onBlur={commit}
      onKeyDown={e => { if (e.key === 'Enter') commit(); if (e.key === 'Escape') (e.target as HTMLInputElement).blur(); }} />
    {err && <span className="err" role="alert">{err}</span>}
  </span>;
}
const toSlider = (v: number) => Math.sign(v) * Math.log(1 + Math.abs(v)) / Math.log(101);
const fromSlider = (t: number) => { const v = Math.sign(t) * (Math.pow(101, Math.abs(t)) - 1); return Math.abs(v) < 1 ? Math.round(v * 100) / 100 : Math.abs(v) < 10 ? Math.round(v * 10) / 10 : Math.round(v); };

function SampleSwitcher() {
  const sim = useSim();
  const off = sim.playing || sim.state === 'DIVERGED';
  return <span className="row" style={{ gap: 6 }}>
    <span className="muted" style={{ fontSize: 12 }}>Sample</span>
    <button className="btn mini" disabled={off} onClick={() => sim.switchSample(sim.activeSampleIndex - 1)} aria-label="Previous sample">‹</button>
    <span className="mono">{sim.activeSampleIndex + 1} / {sim.N}</span>
    <button className="btn mini" disabled={off} onClick={() => sim.switchSample(sim.activeSampleIndex + 1)} aria-label="Next sample">›</button>
  </span>;
}

function InputInspector() {
  const sim = useSim();
  const PER = 8;
  const [page, setPage] = useState(Math.floor(sim.activeSampleIndex / PER));
  useEffect(() => { setPage(Math.floor(sim.activeSampleIndex / PER)); }, [sim.activeSampleIndex]);
  const pages = Math.ceil(sim.N / PER), pg = Math.min(page, pages - 1);
  const meta = sim.dataset.meta;
  const x = sim.sample.x, L = sim.layers.length;
  const off = sim.playing || sim.state === 'DIVERGED';
  return <div className="mods">
    <section className="mod">
      <h3>INPUT · ACTIVATION VECTOR <Tex>{'a^{(0)}'}</Tex></h3>
      <div className="eq"><Tex>{`a^{(0)}=[\\,${x.map((_, j) => N.input.katex(0, String(j + 1))).join(',')}\\,]^\\top=[\\,${x.map(v => fmt(v, 3)).join(',\\ ')}\\,]^\\top`}</Tex></div>
      <Cap>No calculation here: Layer 0 just holds this sample’s numbers.</Cap>
      {x.map((v, j) => <div className="slide" key={j} title={meta?.columns?.inputs[j]}>
        <span><Tex>{N.input.katex(0, String(j + 1))}</Tex>{meta?.columns && <div className="muted" style={{ fontSize: 10.5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{meta.columns.inputs[j]}</div>}</span>
        <input type="range" min={-1} max={1} step={0.001} value={toSlider(v)} disabled={off} aria-label={`a(0) ${j + 1}`} aria-valuetext={String(v)}
          onChange={e => sim.editInput(j, fromSlider(+e.target.value))} />
        <NumIn value={v} label={`a(0) ${j + 1} value`} disabled={off} onCommit={nv => sim.editInput(j, nv)} />
      </div>)}
      <p>Bounded to [−100, 100] (the slider is logarithmic so small values are easy to set). Editing switches to a custom dataset and runs a fresh forward pass.</p>
    </section>
    <section className="mod">
      <h3 className="b">TARGET <Tex>{'y'}</Tex> FOR THIS SAMPLE</h3>
      <div className="row" style={{ flexWrap: 'wrap' }}>
        {sim.sample.y.map((v, kk) => <span key={kk} className="row" style={{ gap: 6 }}><Tex>{N.target.katex(0, String(kk + 1))}</Tex> <NumIn value={v} label={`y ${kk + 1}`} disabled={off} onCommit={nv => sim.editTarget(kk, nv)} /></span>)}
      </div>
      <p>Compared with the output <Tex>{`a^{(${L})}`}</Tex> in the Loss node, never written on a neuron.</p>
      <SampleSwitcher />
    </section>
    <section className="mod wide">
      <h3>DATASET · {sim.dataset.name.toUpperCase()} · {sim.N} SAMPLES {sim.dataset.id === 'custom' && <span className="state">custom</span>}</h3>
      <div className="strip">
        {sim.dataset.samples.slice(pg * PER, pg * PER + PER).map((s, ii) => { const i = pg * PER + ii; return <button key={i} className={`sample ${i === sim.activeSampleIndex ? 'on' : ''}`} disabled={off} onClick={() => sim.switchSample(i)}>
          <span className="muted" style={{ fontSize: 11 }}>#{i + 1}</span> <Tex>{`a^{(0)}=[${s.x.map(v => fmt(v, 2)).join(',')}]`}</Tex><br /><Tex>{meta?.classes ? `y=\\text{${meta.classes[s.y.indexOf(1)] ?? '?'}}` : `y=${s.y.map(v => fmt(v, 2)).join(',')}`}</Tex>
        </button>; })}
      </div>
      {pages > 1 && <div className="pager"><button className="btn mini" disabled={pg === 0} onClick={() => setPage(pg - 1)}>‹ Previous page</button>
        <span>Samples {pg * PER + 1}–{Math.min(sim.N, pg * PER + PER)} of {sim.N}</span>
        <button className="btn mini" disabled={pg >= pages - 1} onClick={() => setPage(pg + 1)}>Next page ›</button></div>}
      {meta?.columns && <p>Columns: inputs {meta.columns.inputs.map((c, j) => `a${j + 1} = ${c}`).join(', ')}; {meta.classes ? `target "${meta.columns.targets.join(', ')}" one-hot encoded as y1…y${meta.classes.length}` : `targets ${meta.columns.targets.map((c, k) => `y${k + 1} = ${c}`).join(', ')}`}.</p>}
      {meta?.scaling?.inputs && <p>Inputs were min–max scaled to [0, 1]: {meta.scaling.inputs.map(([lo, hi], j) => `a${j + 1}: [${fmt(lo, 3)}, ${fmt(hi, 3)}]`).join(', ')}.</p>}
      {meta?.scaling?.targets && <p>Targets were min–max scaled to [0, 1]: {meta.scaling.targets.map(([lo, hi], k) => `y${k + 1}: [${fmt(lo, 3)}, ${fmt(hi, 3)}]`).join(', ')}.</p>}
      <p>In the exported JSON these fields are stored as <code>x</code> and <code>y</code>; every label, equation and code variable here uses <Tex>{'a^{(0)}'}</Tex>.</p>
    </section>
  </div>;
}

// ---------------- Module A: activation plot
function ActPlot({ k, hovN }: { k: number; hovN: number | null }) {
  const sim = useSim();
  const Ly = sim.layers[k - 1];
  const [ref, { w }] = useSize<HTMLDivElement>();
  const z = vc(sim, k)?.z[k - 1];
  const zr = clamp(Math.max(4, ...(z ?? [0]).map(v => Math.abs(v) * 1.15)), 4, 12);
  const H = 170, pad = 24, W = Math.max(200, w);
  const fx = (v: number) => pad + ((v + zr) / (2 * zr)) * (W - 2 * pad);
  const ys = Array.from({ length: 161 }, (_, i) => -zr + (i / 160) * 2 * zr);
  const fv = ys.map(v => act(Ly.activation, v)), dv = ys.map(v => dact(Ly.activation, v));
  const lo = Math.min(-0.2, ...fv, ...dv), hi = Math.max(1.1, ...fv.filter(v => v < zr * 1.2), ...dv);
  const fy = (v: number) => H - pad - ((clamp(v, lo, hi) - lo) / (hi - lo)) * (H - 2 * pad);
  const path = (arr: number[]) => arr.map((v, i) => `${i ? 'L' : 'M'}${fx(ys[i]).toFixed(1)},${fy(v).toFixed(1)}`).join('');
  const dead = sim.datasetDead[k - 1] ?? [], sat = sim.datasetSaturated[k - 1] ?? [];
  return <div ref={ref}>
    <Cap>The activation function bends the weighted sum: a = f(z). The dashed curve is its slope f′(z), which backpropagation uses.</Cap>
    <div className="row" style={{ marginBottom: 6 }}>
      <label className="muted" style={{ fontSize: 12 }}>Activation <select className="num" style={{ width: 'auto', textAlign: 'left' }} value={Ly.activation} disabled={sim.playing}
        onChange={e => sim.setActivation(k - 1, e.target.value as ActivationType)}>
        {['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear'].map(f => <option key={f} value={f}>{actLabel[f]}</option>)}</select></label>
      <span className="legend"><i /> <Tex>{`f(z)`}</Tex></span><span className="legend"><i style={{ background: C.bwd }} /> <Tex>{`f'(z)`}</Tex></span>
    </div>
    <svg width={W} height={H} role="img" aria-label={`${actLabel[Ly.activation]} and its derivative with each neuron's z`}>
      <line x1={pad} x2={W - pad} y1={fy(0)} y2={fy(0)} stroke="#334155" /><line x1={fx(0)} x2={fx(0)} y1={pad / 2} y2={H - pad} stroke="#334155" />
      <text x={W - pad} y={fy(0) + 14} fill="#64748B" fontSize={10} textAnchor="end">z = {zr.toFixed(0)}</text>
      <text x={pad} y={fy(0) + 14} fill="#64748B" fontSize={10}>−{zr.toFixed(0)}</text>
      <path d={path(dv)} fill="none" stroke={C.bwd} strokeWidth={1.6} strokeDasharray="5 4" />
      <path d={path(fv)} fill="none" stroke={C.fwd} strokeWidth={2} />
      {z?.map((v, i) => <g key={i} opacity={hovN === null || hovN === i ? 1 : 0.35}>
        <circle cx={fx(v)} cy={fy(act(Ly.activation, v))} r={hovN === i ? 6 : 4.5} fill={nodeFill(act(Ly.activation, v))} stroke="#fff" strokeWidth={1.2} />
        <text x={fx(v) + 6} y={fy(act(Ly.activation, v)) - 6} fill="#CBD5E1" fontSize={10}>{i + 1}</text>
      </g>)}
    </svg>
    {!z && <p>Press <b>Forward</b> to plot each neuron's operating point.</p>}
    <p>Derivative convention: ReLU′(0) = 0, Leaky ReLU′(0) = 0.01 (α = 0.01). {dead.some(Boolean) && <b style={{ color: 'var(--bad)' }}>Dead (z ≤ 0 on every sample): neuron {dead.map((d, i) => d ? i + 1 : 0).filter(Boolean).join(', ')}. </b>}
      {sat.some(Boolean) && <b style={{ color: 'var(--prob)' }}>Saturated (|f′(z)| &lt; 0.01): neuron {sat.map((d, i) => d ? i + 1 : 0).filter(Boolean).join(', ')}.</b>}</p>
  </div>;
}

// ---------------- Module B: math
function MathMod({ k, sel }: { k: number; sel: number }) {
  const sim = useSim();
  const Ly = sim.layers[k - 1], m = Ly.outputDim, n = Ly.inputDim;
  const c = vc(sim, k), aPrev = k === 1 ? sim.sample.x : c?.a[k - 2];
  const f = actTex[Ly.activation];
  const isOut = Ly.kind === 'output';
  let detail: ReactNode = <div className="empty">Press <b>Forward</b> to see the weighted sum with live numbers.</div>;
  if (c && aPrev) {
    const i = Math.min(sel, m - 1), I = String(i + 1);
    const terms = Ly.weights[i].map((w, j) => `(${fmtEq(w)})(${fmtEq(aPrev[j])})`);
    const shown = terms.length > 6 ? [...terms.slice(0, 4), '\\cdots', terms[terms.length - 1]] : terms;
    detail = <>
      <div className="muted" style={{ fontSize: 12.5, margin: '8px 0 2px' }}>Neuron {i + 1} (hover a neuron or a matrix cell to switch):</div>
      <div className="eq"><Tex>{`${N.z.katex(k, I)}=\\sum_{j=1}^{${n}} ${N.W.katex(k, `${I}j`)}\\,${N.aPrev.katex(k, 'j')}+${N.b.katex(k, I)}`}</Tex></div>
      <Cap>Calculated as a weighted sum: each of the {n} inputs times its weight, added up, plus the bias.</Cap>
      <div className="eq"><Tex>{`=${shown.join('+')}+(${fmtEq(Ly.biases[i])})=\\mathbf{${fmtEq(c.z[k - 1][i])}}`}</Tex></div>
      <Cap>The same sum with this sample’s numbers plugged in.</Cap>
      <div className="eq"><Tex>{`${isOut ? N.output.katex(k, I) : N.a.katex(k, I)}=${f}(${N.z.katex(k, I)})=${f}(${fmtEq(c.z[k - 1][i])})=\\mathbf{${fmtEq(c.a[k - 1][i])}}`}</Tex></div>
      <Cap>The activation function {actLabel[Ly.activation]} turns z into the neuron’s output a.</Cap>
      <p>{isOut ? 'This is the value shown in the output node; the Loss view compares it with the target y.' : 'The node in the pinned dock shows this post-activation value.'}</p>
    </>;
  }
  return <>
    {sim.cacheStale && <div className="warn" style={{ marginTop: 0, marginBottom: 8, borderColor: '#6B4A10', color: '#FCD9A0', background: '#1A1406' }}>Stale: z and a below were computed before the last weight update. Press <b>Forward</b> to recompute them with the current weights.</div>}
    <div className="eq"><Tex>{`${N.z.katex(k)}=${N.W.katex(k)}\\,${N.aPrev.katex(k)}+${N.b.katex(k)},\\qquad ${N.a.katex(k)}=${f}(${N.z.katex(k)})`}</Tex></div>
    <Cap>The whole layer at once: weight matrix × input vector + bias vector, then {actLabel[Ly.activation]} on every value.</Cap>
    <div className="eq" style={{ fontSize: 12 }}><Tex>{`${N.W.katex(k)}\\in\\mathbb{R}^{${m}\\times${n}},\\ ${N.aPrev.katex(k)}\\in\\mathbb{R}^{${n}},\\ ${N.b.katex(k)}\\in\\mathbb{R}^{${m}},\\ ${N.z.katex(k)},${N.a.katex(k)}\\in\\mathbb{R}^{${m}}`}</Tex></div>
    <Cap>Sizes: W has one row per neuron ({m}) and one column per input ({n}).</Cap>
    {detail}
  </>;
}

// ---------------- Module C: matrix multiplication
function MatrixMod({ k, hover, setHover, setHovN }: { k: number; hover: Hover; setHover: (h: Hover) => void; setHovN: (i: number | null) => void }) {
  const sim = useSim();
  const Ly = sim.layers[k - 1];
  const c = vc(sim, k), aPrev = k === 1 ? sim.sample.x : c?.a[k - 2];
  const compact = Math.max(Ly.inputDim, Ly.outputDim) > 8;
  let zi = hover?.kind === 'z' || hover?.kind === 'a' || hover?.kind === 'b' ? hover.r : hover?.kind === 'W' ? hover.r : null;
  let aj = hover?.kind === 'W' ? hover.c : hover?.kind === 'aPrev' ? hover.r : null;
  if (zi !== null && zi >= Ly.outputDim) zi = null; // stale hover from another layer
  if (aj !== null && aj >= Ly.inputDim) aj = null;
  const H = (kind: NonNullable<Hover>['kind']) => (cell: { r: number; c: number } | null) => {
    setHover(cell ? { kind, ...cell } : null);
    setHovN(cell ? (kind === 'aPrev' ? null : cell.r) : null);
  };
  return <>
    {sim.cacheStale && <div className="warn" style={{ marginTop: 0, marginBottom: 8, borderColor: '#6B4A10', color: '#FCD9A0', background: '#1A1406' }}>Stale: z and a below were computed before the last weight update. Press <b>Forward</b> to recompute them with the current weights.</div>}
    <Cap>Calculated as one matrix multiplication: row i of W times the input vector, plus bias i, gives z for neuron i; then {actLabel[Ly.activation]} gives a.</Cap>
    <div className={compact ? 'scrollm' : ''}><div className="mrow">
      <Matrix name={`W(${k})`} data={Ly.weights} compact={compact} caption={<Tex>{N.W.katex(k)}</Tex>} dims={`${Ly.outputDim}×${Ly.inputDim}`} onHover={H('W')} focusable
        hl={(r, cc) => (hover?.kind === 'W' && hover.r === r && hover.c === cc)} hl2={(r, cc) => zi === r || (hover?.kind === 'aPrev' && aj === cc)} />
      <span className="op">·</span>
      {aPrev ? <Matrix name={`a(${k - 1})`} data={col(aPrev)} compact={compact} caption={<Tex>{N.aPrev.katex(k)}</Tex>} dims={`${Ly.inputDim}×1`} onHover={H('aPrev')}
        hl={r => aj === r} hl2={() => zi !== null} /> : <span className="empty">Forward</span>}
      <span className="op">+</span>
      <Matrix name={`b(${k})`} data={col(Ly.biases)} compact={compact} caption={<Tex>{N.b.katex(k)}</Tex>} dims={`${Ly.outputDim}×1`} onHover={H('b')} hl={r => zi === r} />
      <span className="op">=</span>
      {c ? <>
        <Matrix name={`z(${k})`} data={col(c.z[k - 1])} compact={compact} caption={<Tex>{N.z.katex(k)}</Tex>} dims={`${Ly.outputDim}×1`} onHover={H('z')} focusable hl={r => zi === r} />
        <span className="op">→<Tex>{actTex[Ly.activation]}</Tex>→</span>
        <Matrix name={`a(${k})`} data={col(c.a[k - 1])} compact={compact} caption={<Tex>{N.a.katex(k)}</Tex>} dims={`${Ly.outputDim}×1`} onHover={H('a')} hl={r => zi === r} />
      </> : <span className="empty">Press Forward</span>}
    </div></div>
    <div style={{ minHeight: 40, marginTop: 8 }}>
      {zi !== null && c && aPrev ? <div className="eq"><Tex>{`${N.z.katex(k, String(zi + 1))}=\\sum_j ${N.W.katex(k, `${zi + 1}j`)}${N.aPrev.katex(k, 'j')}+${N.b.katex(k, String(zi + 1))}=${Ly.weights[zi].map((w, j) => `${aj === j ? '\\boxed{' : ''}(${fmt(w, 3)})(${fmt(aPrev[j], 3)})${aj === j ? '}' : ''}`).join('+')}+(${fmt(Ly.biases[zi], 3)})=${fmt(c.z[k - 1][zi], 4)}`}</Tex></div>
        : <p>Hover (or focus and use the arrow keys) on a cell of <Tex>{N.z.katex(k)}</Tex> to highlight row i of <Tex>{N.W.katex(k)}</Tex>, the vector <Tex>{N.aPrev.katex(k)}</Tex> and neuron i in the pinned dock.</p>}
    </div>
  </>;
}

// ---------------- Module D: gradients
function GradMod({ k }: { k: number }) {
  const sim = useSim();
  const Ly = sim.layers[k - 1], l = k - 1, g = vg(sim, k), c = vc(sim, k), eta = sim.learningRate;
  const compact = Math.max(Ly.inputDim, Ly.outputDim) > 8;
  const isOut = Ly.kind === 'output';
  const lu = sim.lastUpdate[l];
  const warn = sim.warnings.filter(w => w.layer === k);
  const de = sim.deadEvent && sim.deadEvent.layer === k ? sim.deadEvent : null;
  const simpleBce = isOut && sim.lossFunction === 'bce' && Ly.activation === 'sigmoid';
  return <>
    {g && c ? <>
      <div className="stage"><span>1</span><div>
        <div className="eq"><Tex>{`\\text{Upstream: } ${N.da.katex(k)}${isOut ? (sim.lossFunction === 'mse' ? `=\\tfrac1K(${N.output.katex(k)}-y)` : '') : `=(W^{(${k + 1})})^\\top\\delta^{(${k + 1})}`}`}</Tex></div>
        <Cap>{isOut ? 'How the loss changes when this layer’s output changes (from the Loss).' : 'How the loss changes with this layer’s outputs, sent back from the next layer.'}</Cap>
        <div className="mrow"><Matrix name="dL/da" data={col(g.da[l])} compact={compact} caption={<Tex>{N.da.katex(k)}</Tex>} decimals={4} /></div></div></div>
      <div className="stage"><span>2</span><div>
        <div className="eq"><Tex>{simpleBce ? `\\delta^{(${k})}=\\tfrac1K(${N.output.katex(k)}-y)\\quad\\text{(sigmoid + BCE simplifies)}` : `${N.delta.katex(k)}=\\tfrac{\\partial L}{\\partial z^{(${k})}}=${N.da.katex(k)}\\odot ${actTex[Ly.activation]}'(${N.z.katex(k)})`}</Tex></div>
        <Cap>The error signal δ: {simpleBce ? 'with sigmoid and BCE it is simply output minus target.' : `the upstream gradient times the slope of ${actLabel[Ly.activation]} at z.`}</Cap>
        <div className="mrow">
          {!simpleBce && <><Matrix name="dL/da" data={col(g.da[l])} compact={compact} caption={<Tex>{N.da.katex(k)}</Tex>} decimals={4} /><span className="op">⊙</span>
            <Matrix name="f'(z)" data={col(c.z[l].map(v => dact(Ly.activation, v)))} compact={compact} caption={<Tex>{`${actTex[Ly.activation]}'(z^{(${k})})`}</Tex>} /><span className="op">=</span></>}
          <Matrix name={`delta(${k})`} data={col(g.dz[l])} compact={compact} caption={<Tex>{N.delta.katex(k)}</Tex>} decimals={4} />
        </div></div></div>
      <div className="stage"><span>3</span><div>
        <div className="eq"><Tex>{`${N.dW.katex(k)}=${N.delta.katex(k)}\\,(${N.aPrev.katex(k)})^\\top,\\qquad ${N.db.katex(k)}=${N.delta.katex(k)}`}</Tex></div>
        <Cap>Each weight’s gradient = δ of its neuron × the input it multiplied. Each bias’s gradient = δ.</Cap>
        <div className={compact ? 'scrollm' : ''}><div className="mrow">
          <Matrix name={`dW(${k})`} data={g.dW[l]} compact={compact} caption={<Tex>{N.dW.katex(k)}</Tex>} dims={`${Ly.outputDim}×${Ly.inputDim}`} decimals={4} />
          <Matrix name={`db(${k})`} data={col(g.db[l])} compact={compact} caption={<Tex>{N.db.katex(k)}</Tex>} decimals={4} />
        </div></div></div></div>
      <div className="stage"><span>4</span><div>
        <div className="eq"><Tex>{`\\text{Downstream: } ${N.da.katex(k - 1)}=(${N.W.katex(k)})^\\top ${N.delta.katex(k)}`}</Tex></div>
        <Cap>Sent back to the previous layer through the same weights, so it can compute its own gradients.</Cap>
        <div className="mrow"><Matrix name="downstream" data={col(g.daPrev[l])} compact={compact} caption={<Tex>{N.da.katex(k - 1)}</Tex>} decimals={4} />
          {k === 1 && <p style={{ maxWidth: 260 }}>Layer 0 has no weights, so this gradient is not used for an update.</p>}</div></div></div>
      <div className="note" style={{ marginTop: 10 }}>Update preview (η = {eta}): <Tex>{`W_{new}=W_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial W},\\ b_{new}=b_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial b}`}</Tex></div>
      <Cap>New value = old value − learning rate × gradient: each weight takes a small step that lowers the loss.</Cap>
      <div className={compact ? 'scrollm' : ''}><div className="mrow">
        <Matrix name="W old" data={Ly.weights} compact={compact} caption={<Tex>{`W^{(${k})}_{old}`}</Tex>} /><span className="op">→</span>
        <Matrix name="W new" data={Ly.weights.map((r, i) => r.map((w, j) => w - eta * g.dW[l][i][j]))} compact={compact} caption={<Tex>{`W^{(${k})}_{new}`}</Tex>} />
        <Matrix name="b old" data={col(Ly.biases)} compact={compact} caption={<Tex>{`b^{(${k})}_{old}`}</Tex>} /><span className="op">→</span>
        <Matrix name="b new" data={col(Ly.biases.map((b, i) => b - eta * g.db[l][i]))} compact={compact} caption={<Tex>{`b^{(${k})}_{new}`}</Tex>} />
      </div></div>
    </> : <div className="empty">{sim.state === 'LOSS_COMPUTED' ? <>Press <b>Backward</b> to run the 4-stage chain rule for this layer.</> : sim.state === 'PLAYING' ? 'Gradients are computed and applied every step while playing; Pause to inspect the last update.' : <>Run <b>Forward → Loss → Backward</b> to see gradients for this layer.</>}</div>}
    {!g && lu && <div style={{ marginTop: 12 }}>
      <div className="note">Retained last update: step #{lu.stepCount}, sample {lu.sampleIndex + 1}, η = {lu.learningRate}. <Tex>{`\\Delta W=-\\eta\\,\\tfrac{\\partial L}{\\partial W}`}</Tex></div>
      <div className={compact ? 'scrollm' : ''}><div className="mrow">
        <Matrix name="ΔW" data={lu.deltaW} compact={compact} caption={<Tex>{`\\Delta W^{(${k})}`}</Tex>} decimals={4} />
        <Matrix name="Δb" data={col(lu.deltaB)} compact={compact} caption={<Tex>{`\\Delta b^{(${k})}`}</Tex>} decimals={4} />
        <Matrix name="W prev" data={lu.prevW} compact={compact} caption={<Tex>{`W^{(${k})}_{prev}`}</Tex>} /><span className="op">→</span>
        <Matrix name="W current" data={Ly.weights} compact={compact} caption={<Tex>{`W^{(${k})}_{current}`}</Tex>} />
      </div></div>
    </div>}
    {de && <div style={{ marginTop: 12 }}>
      <div className="note" style={{ borderColor: 'var(--bwd2)' }}><b>{sim.lastEventNote}.</b> Its pre-activation <Tex>{N.z.katex(k, String(de.neuron))}</Tex> on every sample, before → after the killing step:</div>
      <table className="arch" style={{ maxWidth: 420 }}><thead><tr><th>Sample</th><th>before</th><th>after</th></tr></thead>
        <tbody>{de.zBefore.map((b, s) => <tr key={s}><td>{s + 1}</td><td className="mono">{fmt(b, 4)}</td><td className="mono" style={{ color: de.zAfter[s] <= 0 ? 'var(--bad)' : undefined }}>{fmt(de.zAfter[s], 4)}</td></tr>)}</tbody></table>
      <p>Every z is now ≤ 0, so ReLU outputs 0 for every input and its derivative is 0: no gradient can flow back to revive this neuron. The large η made one update push its bias and weights too far negative.</p>
    </div>}
    <div aria-live="polite">{warn.map((w, i) => <div className="warn" key={i}>{w.text}</div>)}</div>
  </>;
}

// ---------------- Loss card (output layer)
function LossCard({ k }: { k: number }) {
  const sim = useSim();
  const Ly = sim.layers[k - 1], K = Ly.outputDim, c = vc(sim, k);
  const off = sim.playing || sim.state === 'DIVERGED';
  const out = c?.a[k - 1];
  return <>
    <div className="eq"><Tex>{sim.lossFunction === 'mse' ? `L(${N.output.katex(k)},y)=\\tfrac{1}{2K}\\sum_{k=1}^{K}(${N.output.katex(k, 'k')}-y_k)^2` : `L(${N.output.katex(k)},y)=-\\tfrac1K\\sum_k\\big[y_k\\ln\\hat a_k+(1-y_k)\\ln(1-\\hat a_k)\\big],\\ \\hat a_k=\\mathrm{clip}(a_k,10^{-7},1-10^{-7})`}</Tex></div>
    <Cap>{sim.lossFunction === 'mse' ? 'Calculated as the squared difference between output and target, averaged (the ½ makes the gradient simpler).' : 'Binary cross-entropy: small when the output is close to the 0 or 1 target, large when it is far.'}</Cap>
    {out ? <>
      <div className="eq"><Tex>{sim.lossFunction === 'mse' ? `=\\tfrac{1}{${2 * K}}\\big[${out.map((a, i) => `(${fmtEq(a)}-${fmtEq(sim.sample.y[i])})^2`).join('+')}\\big]${sim.sampleLoss !== null ? `=\\mathbf{${fmtEq(sim.sampleLoss)}}` : ''}` : sim.sampleLoss !== null ? `=\\mathbf{${fmtEq(sim.sampleLoss)}}` : ''}</Tex></div>
      <Cap>The same loss with this sample’s output and target plugged in.</Cap>
      {sim.sampleLoss === null && <p>Press <b>Loss</b> to compute the value.</p>}
      <div className="eq"><Tex>{`\\tfrac{\\partial L}{\\partial ${N.output.katex(k, 'k')}}${sim.lossFunction === 'mse' ? `=\\tfrac1K(${N.output.katex(k, 'k')}-y_k)` : `=\\tfrac{${N.output.katex(k, 'k')}-y_k}{K\\,${N.output.katex(k, 'k')}(1-${N.output.katex(k, 'k')})}`}=[${out.map((a, i) => fmtEq(sim.lossFunction === 'mse' ? (a - sim.sample.y[i]) / K : (a - sim.sample.y[i]) / (K * a * (1 - a)))).join(',')}]`}</Tex></div>
      <Cap>How the loss changes when the output changes: this is where backpropagation starts.</Cap>
    </> : <div className="empty">Press <b>Forward</b> to get the output <Tex>{N.output.katex(k)}</Tex>.</div>}
    <div className="row" style={{ marginTop: 8, flexWrap: 'wrap' }}>
      <span className="muted" style={{ fontSize: 12 }}>Target vector</span>
      {sim.sample.y.map((v, i) => <span key={i} className="row" style={{ gap: 6 }}><Tex>{`y_{${i + 1}}`}</Tex><NumIn value={v} label={`y ${i + 1}`} disabled={off} onCommit={nv => sim.editTarget(i, nv)} /></span>)}
      <SampleSwitcher />
    </div>
  </>;
}

// ---------------- Module E: code
function codeFor(sim: Sim, k: number, lang: 'torch' | 'numpy') {
  const Ly = sim.layers[k - 1], l = k - 1;
  const c = forward(sim.layers, sim.sample.x), g = backward(sim.layers, c, sim.sample.y, sim.lossFunction);
  const arr = (v: number[]) => `[${v.map(x => +x.toFixed(6)).join(', ')}]`;
  const mat = (m: number[][]) => `[${m.map(arr).join(',\n      ')}]`;
  const ap = `a${k - 1}`, z = `z${k}`, a = `a${k}`, W = `W${k}`, b = `b${k}`;
  const isOut = Ly.kind === 'output';
  const aPrevVal = k === 1 ? sim.sample.x : c.a[k - 2];
  const actT: Record<string, string> = { relu: `torch.relu(${z})`, leaky_relu: `F.leaky_relu(${z}, 0.01)`, sigmoid: `torch.sigmoid(${z})`, tanh: `torch.tanh(${z})`, linear: z };
  const actN: Record<string, string> = { relu: `np.maximum(${z}, 0)`, leaky_relu: `np.where(${z} > 0, ${z}, 0.01 * ${z})`, sigmoid: `1 / (1 + np.exp(-${z}))`, tanh: `np.tanh(${z})`, linear: z };
  const dN: Record<string, string> = { relu: `(${z} > 0)`, leaky_relu: `np.where(${z} > 0, 1.0, 0.01)`, sigmoid: `${a} * (1 - ${a})`, tanh: `(1 - ${a}**2)`, linear: '1.0' };
  const head = `# ${Ly.name} · ${isOut ? 'Output' : 'Hidden'} (${actLabel[Ly.activation]}): ${ap} ∈ R^${Ly.inputDim} → ${a} ∈ R^${Ly.outputDim}`;
  const sc = sim.dataset.meta?.scaling?.inputs;
  const src = k === 1 ? `  # ${ap} = sample.x${sc ? ` (min-max scaled: ${sc.map(([lo, hi]) => `[${+lo.toFixed(4)}, ${+hi.toFixed(4)}]`).join(', ')})` : ''}` : `  # from ${sim.layers[k - 2].name}`;
  if (lang === 'torch') return `import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\ntorch.set_default_dtype(torch.float64)\n${head}\n${ap} = torch.tensor(${arr(aPrevVal)})${src}\n${W} = torch.tensor(${mat(Ly.weights)}, requires_grad=True)\n${b} = torch.tensor(${arr(Ly.biases)}, requires_grad=True)\n\n# forward\n${z} = ${W} @ ${ap} + ${b}\n${a} = ${actT[Ly.activation]}\n\n# backward\n` +
    (isOut ? (sim.lossFunction === 'mse' ? `y = torch.tensor(${arr(sim.sample.y)})\nL = 0.5 * nn.MSELoss(reduction='mean')(${a}, y)\nL.backward()` : `y = torch.tensor(${arr(sim.sample.y)})\nL = nn.BCELoss(reduction='mean')(${a}, y)\nL.backward()`)
      : `da${k} = torch.tensor(${arr(g.da[l])})  # upstream dL/d${a} from ${sim.layers[k].name}\n${a}.backward(gradient=da${k})`) +
    `\ndW${k}, db${k} = ${W}.grad, ${b}.grad\n\n# plain gradient descent\neta = ${sim.learningRate}\nwith torch.no_grad():\n    ${W} -= eta * dW${k}\n    ${b} -= eta * db${k}`;
  return `import numpy as np\n${head}\n${ap} = np.array(${arr(aPrevVal)})${src}\n${W} = np.array(${mat(Ly.weights)})\n${b} = np.array(${arr(Ly.biases)})\n\n# forward\n${z} = ${W} @ ${ap} + ${b}\n${a} = ${actN[Ly.activation]}\n\n# manual backward\n` +
    (isOut ? `y = np.array(${arr(sim.sample.y)})\nK = ${Ly.outputDim}\n` + (sim.lossFunction === 'mse' ? `L = np.sum((${a} - y)**2) / (2 * K)\nda${k} = (${a} - y) / K\ndelta${k} = da${k} * ${dN[Ly.activation]}` : `ac = np.clip(${a}, 1e-7, 1 - 1e-7)\nL = -np.mean(y * np.log(ac) + (1 - y) * np.log(1 - ac))\n` + (Ly.activation === 'sigmoid' ? `delta${k} = (${a} - y) / K   # sigmoid + BCE simplifies` : `da${k} = (${a} - y) / (K * ${a} * (1 - ${a}))\ndelta${k} = da${k} * ${dN[Ly.activation]}`))
      : `da${k} = np.array(${arr(g.da[l])})  # upstream dL/d${a}\ndelta${k} = da${k} * ${dN[Ly.activation]}`) +
    `\ndW${k} = np.outer(delta${k}, ${ap})\ndb${k} = delta${k}\nda${k - 1} = ${W}.T @ delta${k}   # passed to the previous layer\n\n# plain gradient descent\neta = ${sim.learningRate}\n${W} -= eta * dW${k}\n${b} -= eta * db${k}`;
}
export function hl(code: string) {
  const esc = code.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return esc.split('\n').map(line => {
    const i = line.indexOf('#');
    const [body, cm] = i >= 0 ? [line.slice(0, i), line.slice(i)] : [line, ''];
    return body.replace(/\b(import|from|as|with|def|return)\b/g, '<span class="k">$1</span>').replace(/(-?\b\d+\.?\d*(e-?\d+)?\b)/g, '<span class="n">$1</span>').replace(/('[^']*')/g, '<span class="s">$1</span>') + (cm ? `<span class="c">${cm}</span>` : '');
  }).join('\n');
}
function CodeMod({ k }: { k: number }) {
  const sim = useSim();
  const [lang, setLang] = useState<'torch' | 'numpy'>('torch');
  const [copied, setCopied] = useState(false);
  const code = useMemo(() => codeFor(sim, k, lang), [sim, sim.version, k, lang]);
  return <>
    <div className="tabs">
      <div className="seg"><button className={`btn mini ${lang === 'torch' ? 'on' : ''}`} onClick={() => setLang('torch')}>PyTorch</button><button className={`btn mini ${lang === 'numpy' ? 'on' : ''}`} onClick={() => setLang('numpy')}>Pure NumPy</button></div>
      <span className="grow" style={{ flex: 1 }} />
      <button className="btn mini" onClick={async () => { try { await navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { setCopied(false); } }}>{copied ? 'Copied' : 'Copy'}</button>
    </div>
    <pre className="code" dangerouslySetInnerHTML={{ __html: hl(code) }} />
  </>;
}

// ---------------- the micro view
const MODS = ['A', 'B', 'C', 'D', 'L', 'E'] as const;
type ModId = typeof MODS[number];
const MOD_CARD: Record<ModId, { card: string; desc: string; b?: boolean }> = {
  B: { card: 'Forward math', desc: 'How one neuron’s value is calculated' },
  L: { card: 'Loss', desc: 'How wrong the output is for this sample', b: true },
  C: { card: 'Matrix view', desc: 'The whole layer at once: W · a + b' },
  A: { card: 'Activation function', desc: 'The curve that turns z into a' },
  D: { card: 'Gradients', desc: 'How backpropagation changes the weights', b: true },
  E: { card: 'Code', desc: 'The same layer in PyTorch and NumPy' },
};
const MOD_TITLE: Record<ModId, string> = { A: 'A · ACTIVATION FUNCTION', B: 'B · MATHEMATICAL OPERATIONS (FORWARD)', C: 'C · MATRIX MULTIPLICATION', D: 'D · GRADIENTS & BACKPROPAGATION', L: 'LOSS', E: 'E · CODE VIEW' };

export function Micro({ k, setK, fromX }: { k: number; setK: (k: number) => void; fromX: number }) {
  const sim = useSim();
  const [hovN, setHovN] = useState<number | null>(null);
  const [hover, setHover] = useState<Hover>(null);
  const [all, setAll] = useState(false);
  const [focusMod, setFocusMod] = useState<ModId>('B');
  const L = sim.layers.length;
  const Ly = sim.layers[k - 1];
  useEffect(() => { setHovN(null); setHover(null); }, [k]);
  // after Backward (or when opened from the "see the math" banner), bring Module D into view
  const st = sim.state;
  useEffect(() => {
    if (k === 0 || !(st === 'BACKWARDED' || (st === 'UPDATED' && sim.deadEvent))) return;
    const t = setTimeout(() => {
      setFocusMod('D');
      const el = document.querySelector<HTMLElement>('[data-mod="D"]');
      const box = el?.closest<HTMLElement>('.deep');
      if (el && box) box.scrollTo({ top: all ? box.scrollTop + el.getBoundingClientRect().top - box.getBoundingClientRect().top - 8 : 0, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }, 380);
    return () => clearTimeout(t);
  }, [st, k]); // eslint-disable-line react-hooks/exhaustive-deps
  const sel = hovN ?? 0;
  const mods: ModId[] = k === 0 ? [] : (Ly.kind === 'output' ? ['B', 'L', 'C', 'A', 'D', 'E'] : ['B', 'C', 'A', 'D', 'E']);
  const cur: ModId = mods.includes(focusMod) ? focusMod : 'B';
  const body = (m: ModId) => m === 'A' ? <ActPlot k={k} hovN={hovN} /> : m === 'B' ? <MathMod k={k} sel={sel} /> : m === 'C' ? <MatrixMod k={k} hover={hover} setHover={setHover} setHovN={setHovN} />
    : m === 'D' ? <GradMod k={k} /> : m === 'L' ? <LossCard k={k} /> : <CodeMod k={k} />;
  const name = (i: number) => i === 0 ? 'Layer 0 (Input)' : `Layer ${i} (${sim.layers[i - 1].kind === 'output' ? 'Output' : 'Hidden'})`;
  return <div className="micro">
    <Dock k={k} hovN={hovN} setHovN={i => { setHovN(i); setHover(i === null ? null : { kind: 'z', r: i, c: 0 }); }} fromX={fromX} />
    <div className="deep" key={k}>
      <div className="dhead">
        <h2>{k === 0 ? 'Layer 0 · Input Inspector' : `Layer ${k} · ${Ly.kind === 'output' ? 'Output' : 'Hidden'}`}</h2>
        <span className="sub">{k === 0 ? <><Tex>{`a^{(0)}\\in\\mathbb{R}^{${sim.inputDim}}`}</Tex> · no weights, biases or activation</>
          : Ly.kind === 'output' ? <>{actLabel[Ly.activation]} · output <Tex>{`a^{(${k})}\\in\\mathbb{R}^{${Ly.outputDim}}`}</Tex> · target <Tex>{'y'}</Tex></>
            : <>{actLabel[Ly.activation]} · input <Tex>{`a^{(${k - 1})}\\in\\mathbb{R}^{${Ly.inputDim}}`}</Tex> → output <Tex>{`a^{(${k})}\\in\\mathbb{R}^{${Ly.outputDim}}`}</Tex></>}</span>
        <span className={`state ${sim.state}`}>{sim.state}</span>
        <span style={{ flex: 1 }} />
        <button className="btn" disabled={k === 0} onClick={() => setK(k - 1)}>◀ {k > 0 ? name(k - 1) : 'Previous'}</button>
        <button className="btn" disabled={k === L} onClick={() => setK(k + 1)}>{k < L ? name(k + 1) : 'Next'} ▶</button>
      </div>
      {k > 0 && <ViewPicker items={mods.map(m => ({ id: m, ...MOD_CARD[m] }))} value={cur} onPick={id => setFocusMod(id as ModId)} all={all} setAll={setAll} />}
      {k === 0 ? <InputInspector /> : all ? <div className="mods">
        {mods.map(m => <section key={m} data-mod={m} className={`mod ${m === 'C' || m === 'D' || m === 'E' ? 'wide' : ''}`} aria-label={MOD_TITLE[m]}>
          <h3 className={m === 'D' || m === 'L' ? 'b' : ''}>{MOD_TITLE[m]}</h3>{body(m)}</section>)}
      </div> : <div className="mods focused"><section className="mod" data-mod={cur} role="tabpanel" aria-label={MOD_TITLE[cur]}><h3 className={cur === 'D' || cur === 'L' ? 'b' : ''}>{MOD_TITLE[cur]}</h3>{body(cur)}</section></div>}
    </div>
  </div>;
}
export type { DenseLayer };
