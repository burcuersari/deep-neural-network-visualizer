// Transformer L0 (§14.3, Figure 9): Tokens → X⁽⁰⁾ → Block (LN → Attention → (+) → LN → MLP → (+)) → Final LN → p.
// One column per op; every row is one token travelling through the network. Skip arcs draw the residual stream.
import { useState } from 'react';
import type { KeyboardEvent, ReactElement } from 'react';
import { useTf, Tex } from '../common.tsx';
import { useSize, reducedMotion, glowOpacity } from '../Macro.tsx';
import { StageFrame } from '../StageFrame.tsx';
import { stage } from '../walk.ts';
import { justUpdated, unitChanges } from '../changes.ts';
import { UpdateNote, ChangeChip, UPD } from '../UpdateNote.tsx';
import { C, cellBg, clamp, fmt } from '../../notation.ts';
import { probBg } from '../cnn/tensor.tsx';
import type { TfOp } from '../../tf/engine.ts';
import type { TfSim } from '../../tf/sim.ts';

const texNum = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
export const rms2 = (M: number[][] | undefined) => { if (!M?.length) return 0; let s = 0, n = 0; M.forEach(r => r.forEach(v => { s += v * v; n++; })); return Math.sqrt(s / Math.max(1, n)); };
/** KaTeX symbol for op k's output (Notation Registry, §14.2). X⁽ᵇ⁾ is the residual stream after block b. */
export function opSym(ops: TfOp[], k: number): string {
  const op = ops[k], nb = Math.max(1, ...ops.map(o => o.block + 1));
  const stream = (b: number, half: boolean) => nb === 1 ? (half ? "X'" : 'X^{(1)}') : (half ? `X'^{(${b + 1})}` : `X^{(${b + 1})}`);
  switch (op.kind) {
    case 'embed': return 'X^{(0)}';
    case 'ln1': case 'ln2': return op.kind === 'ln1' ? '\\mathrm{LN}(X)' : `\\mathrm{LN}(${stream(op.block, true)})`;
    case 'attn': return 'O\\,W_O';
    case 'add1': return stream(op.block, true);
    case 'mlp': return '\\mathrm{MLP}';
    case 'add2': return stream(op.block, false);
    case 'lnf': return '\\mathrm{LN}_f';
    default: return 'p';
  }
}
export const opShape = (sim: TfSim, k: number) => { const op = sim.ops[k], m = sim.model; return op.kind === 'out' ? [sim.T, m.V] : op.kind === 'mlp' ? [sim.T, m.dff] : op.kind === 'attn' ? [m.heads, sim.T, sim.T] : [sim.T, m.d]; };
const SHORT: Record<TfOp['kind'], string> = { embed: 'Embed', ln1: 'LN 1', attn: 'Attn', add1: 'Add (+)', ln2: 'LN 2', mlp: 'MLP', add2: 'Add (+)', lnf: 'Final LN', out: 'Output' };
export const opDesc: Record<TfOp['kind'], string> = {
  embed: 'token + position vectors', ln1: 'rescale each token', attn: 'tokens look back', add1: 'skip + attention', ln2: 'rescale each token',
  mlp: 'per-token MLP (GELU)', add2: 'skip + MLP', lnf: 'rescale each token', out: 'next-token probabilities',
};

export function TfMacro({ onOpen }: { onOpen: (k: number) => void }) {
  const sim = useTf();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [hov, setHov] = useState<{ text: string; x: number; y: number } | null>(null);
  const [hovCol, setHovCol] = useState<number | null>(null);
  const ops = sim.ops, n = ops.length, c = sim.cache, g = sim.grads, m = sim.model, s = sim.sample, T = s.x.length, sc = sim.preset.scale;
  const st = stage(sim);
  const upd = justUpdated(sim), chg = unitChanges(sim), cMax = Math.max(0, ...[...chg.values()].map(c => c.max));
  const lossW = 220, left = 92, right = w - lossW - 40, top = 112, bottom = h - 70;
  const colW = (right - left) / n, bw = clamp(colW - 14, 56, 150);
  const xs = ops.map((_, k) => left + colW * (k + 0.5));
  const rowH = clamp(Math.floor((bottom - top - 40) / T), 10, 44), y0 = top + 26;
  const rowY = (t: number) => y0 + t * rowH;
  const playing = sim.playing, rm = reducedMotion();
  const showBwd = sim.backwardOverlayEnabled && sim.state === 'BACKWARDED' && !!g;
  const P = c?.ops[n - 1]?.p;
  const pred = (t: number) => P ? P[t].indexOf(Math.max(...P[t])) : -1;
  const ns = s.mask.filter(Boolean).length;
  const onKey = (e: KeyboardEvent, k: number) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(k); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); const u = clamp(k + (e.key === 'ArrowRight' ? 1 : -1), 0, n - 1); (document.querySelector(`[data-col="${u}"]`) as HTMLElement | null)?.focus(); }
  };
  const cols: ReactElement[] = [], body: ReactElement[] = [], arcs: ReactElement[] = [], parts: ReactElement[] = [];
  const bx = (k: number) => xs[k] - bw / 2;
  const nb = m.blocks.length, narrow = bw < 100;

  ops.forEach((op, k) => {
    const x = xs[k], oc = c?.ops[k], inner = bw - 14, x0 = x - inner / 2;
    const outer = body, colBody: ReactElement[] = [];
    { const body = colBody;
    cols.push(<g key={`col${k}`}>
      <rect data-col={k} className={`layerBox ${hovCol === k ? 'hl' : ''}`} x={bx(k)} y={top - 62} width={bw} height={bottom - top + 92} rx={12} tabIndex={0} role="button"
        aria-label={`${op.name}, shape [${opShape(sim, k).join(', ')}]. Press Enter to open it.`} onClick={() => onOpen(k)} onKeyDown={e => onKey(e, k)}
        onMouseEnter={() => setHovCol(k)} onMouseLeave={() => setHovCol(null)} onFocus={() => setHovCol(k)} onBlur={() => setHovCol(null)}><title>Click to open {op.name}</title></rect>
      {st && st.view === k && <StageFrame x={bx(k)} y={top - 62} w={bw} h={bottom - top + 92} color={st.color} rx={12} />}
      {upd && chg.get(k) && <><rect x={bx(k)} y={top - 62} width={bw} height={bottom - top + 92} rx={12} fill="none" stroke={UPD} strokeOpacity={0.3 + 0.6 * chg.get(k)!.max / Math.max(1e-12, cMax)} strokeWidth={2} pointerEvents="none" /><ChangeChip x={xs[k]} y={bottom + 6} c={chg.get(k)!} top={cMax} w={Math.min(112, bw - 6)} /></>}
    </g>);
    if (showBwd && g!.dOut[k]) cols.push(<rect key={`gb${k}`} x={bx(k) + 6} y={bottom + 12} width={bw - 12} height={8} rx={4} fill={C.bwd} fillOpacity={0.12 + 0.8 * glowOpacity(rms2(g!.dOut[k]))} pointerEvents="none"><title>{`Backward: RMS(∂L/∂ ${op.name}) = ${fmt(rms2(g!.dOut[k]), 4)}`}</title></rect>);
    // tensor rows
    for (let t = 0; t < T; t++) {
      const yy = rowY(t), hh = rowH - 3, focus = t === sim.focusT;
      if (op.kind === 'attn') {
        const H = m.heads, gw = (inner - (H - 1) * 4) / H, cw = gw / T;
        for (let hd = 0; hd < H; hd++) {
          const A = oc?.attn?.A[hd];
          for (let j = 0; j < T; j++) {
            const masked = j > t, v = A?.[t][j];
            body.push(<rect key={`a${k}-${hd}-${t}-${j}`} x={x0 + hd * (gw + 4) + j * cw} y={yy} width={Math.max(1, cw - 0.6)} height={hh} fill={masked ? 'url(#hatch)' : v === undefined ? C.zero : probBg(Math.max(v, 0.04))}
              onMouseEnter={() => setHov({ text: masked ? `Head ${hd + 1}: token ${t + 1} cannot look at token ${j + 1} (future, masked)` : `Head ${hd + 1}: token ${t + 1} (${sim.vocab[s.x[t]]}) attends to token ${j + 1} (${sim.vocab[s.x[j]]}) with weight ${v === undefined ? 'not computed' : fmt(v, 3)}`, x: x + bw / 2, y: yy })} onMouseLeave={() => setHov(null)} />);
          }
        }
      } else if (op.kind === 'out') {
        const V = m.V, cw = Math.min(16, (inner - 22) / V), p = oc?.p?.[t];
        for (let v = 0; v < V; v++) body.push(<rect key={`o${t}-${v}`} x={x0 + v * cw} y={yy} width={cw - 1} height={hh} rx={1.5} fill={p ? probBg(Math.max(p[v], 0.05)) : C.zero}
          stroke={v === s.y[t] && s.mask[t] ? C.bwd : undefined} strokeWidth={1.2}
          onMouseEnter={() => setHov({ text: `p(next = ${sim.vocab[v]} | tokens 1…${t + 1}) = ${p ? fmt(p[v], 4) : 'not computed'}${v === s.y[t] ? (s.mask[t] ? ' · target' : ' · target, not scored') : ''}`, x: x + bw / 2, y: yy })} onMouseLeave={() => setHov(null)} />);
        if (p && hh >= 9) body.push(<text key={`pr${t}`} x={x0 + V * cw + 4} y={yy + hh / 2 + 4} style={{ font: '700 11px JetBrains Mono', fill: pred(t) === s.y[t] ? '#E2E8F0' : '#94A3B8' }}>{sim.vocab[pred(t)]}</text>);
      } else {
        const M = op.kind === 'mlp' ? oc?.mlp?.hact : oc?.out, D = op.kind === 'mlp' ? m.dff : m.d, cw = inner / D;
        const scale = op.kind === 'mlp' ? 1 : sc.activation;
        for (let j = 0; j < D; j++) { const v = M?.[t][j];
          body.push(<rect key={`m${k}-${t}-${j}`} x={x0 + j * cw} y={yy} width={Math.max(0.8, cw - (cw > 3 ? 0.6 : 0))} height={hh} fill={v === undefined ? C.zero : cellBg(v, scale)}
            onMouseEnter={() => setHov({ text: `${op.name}: token ${t + 1} (${sim.vocab[s.x[t]]}), ${op.kind === 'mlp' ? 'hidden unit' : 'dimension'} ${j + 1} = ${v === undefined ? 'not computed' : fmt(v, 4)}`, x: x + bw / 2, y: yy })} onMouseLeave={() => setHov(null)} />); }
      }
      if (focus) body.push(<rect key={`f${k}-${t}`} x={x0 - 3} y={yy - 2} width={inner + 6} height={hh + 4} rx={3} fill="none" stroke="#E2E8F0" strokeOpacity={0.55} strokeWidth={1} pointerEvents="none" />);
    }
    }
    outer.push(<g key={`cb${k}`} style={{ cursor: 'zoom-in' }} onClick={() => onOpen(k)}>{colBody}</g>);
    // forward particles between columns
    if (k < n - 1) {
      const xa = x + bw / 2 + 1, xb = xs[k + 1] - bw / 2 - 1, my = rowY(sim.focusT) + rowH / 2;
      body.push(<path key={`ar${k}`} d={`M${xa},${my - 5} L${xb - 1},${my} L${xa},${my + 5}`} fill="none" stroke="#64748B" strokeWidth={1.2} pointerEvents="none" />);
      if (!rm && (playing || sim.state === 'FORWARDED')) parts.push(<circle key={`pf${k}`} r={3.5} fill={C.fwd}><animateMotion dur="0.6s" begin={`${playing ? 0 : k * 0.2}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={`M${xa},${my} L${xb},${my}`} /></circle>);
      if (showBwd && !rm) parts.push(<circle key={`pb${k}`} r={3.5} fill={C.bwd}><animateMotion dur="0.8s" repeatCount="indefinite" path={`M${xb},${my + 3} L${xa},${my + 3}`} /></circle>);
    }
  });
  // residual skip arcs: the stream before LN1 jumps to Add (+), and again from Add to the second Add
  ops.forEach((op, k) => {
    if (op.kind !== 'add1' && op.kind !== 'add2') return;
    const from = k - 3, xa = xs[from], xb = xs[k], ya = top - 66, peak = ya - 22;
    arcs.push(<g key={`sk${k}`} pointerEvents="none">
      <path d={`M${xa},${ya} C${xa},${peak} ${xb},${peak} ${xb},${ya - 4}`} fill="none" stroke={C.fwd} strokeOpacity={0.6} strokeWidth={2} markerEnd="url(#tfarr)" />
      <text x={(xa + xb) / 2} y={peak + 2} textAnchor="middle" style={{ font: '10.5px Inter', fill: '#7D8DA6' }}>residual (skip)</text>
      {showBwd && g!.dOut[k] && <path d={`M${xb},${ya} C${xb},${peak + 6} ${xa},${peak + 6} ${xa},${ya}`} fill="none" stroke={C.bwd} strokeOpacity={0.25 + 0.6 * glowOpacity(rms2(g!.dOut[k]))} strokeWidth={2} strokeDasharray="4 3"><title>The gradient splits: it flows back through the skip unchanged and through the branch</title></path>}
    </g>);
  });
  const lastX = xs[n - 1] + bw / 2;
  return <div className="macro" ref={ref}>
    <svg role="group" aria-label={`Transformer: ${n} ops over ${T} tokens`}>
      <defs>
        <pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="#141C2E" /><line x1="0" y1="0" x2="0" y2="5" stroke="#334155" strokeWidth="2" /></pattern>
        <marker id="tfarr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={C.fwd} /></marker>
      </defs>
      <g>{cols}</g>
      <g>{arcs}</g>
      {/* token chips: one row per position */}
      {Array.from({ length: T }, (_, t) => <g key={`tk${t}`} style={{ cursor: 'pointer' }} onClick={() => sim.setFocus(t)}>
        <text x={18} y={rowY(t) + rowH / 2 + 2} textAnchor="middle" style={{ font: '10px JetBrains Mono', fill: '#64748B' }}>{t + 1}</text>
        <rect x={30} y={rowY(t)} width={30} height={rowH - 3} rx={5} fill={t === sim.focusT ? '#1B3050' : '#1E293B'} stroke={t === sim.focusT ? C.fwd : '#475569'} />
        <text x={45} y={rowY(t) + rowH / 2 + 3} textAnchor="middle" style={{ font: '700 12px JetBrains Mono', fill: '#E2E8F0' }}>{sim.vocab[s.x[t]]}</text>
        <title>{`Token ${t + 1}: ${sim.vocab[s.x[t]]}. Click to follow this token.`}</title>
      </g>)}
      <text x={45} y={y0 - 10} textAnchor="middle" style={{ font: '11px Inter', fill: '#94A3B8' }}>tokens</text>
      <g>{body}</g>
      <line x1={lastX + 4} y1={rowY(sim.focusT) + rowH / 2} x2={w - lossW - 22} y2={rowY(sim.focusT) + rowH / 2} stroke={C.bwd} strokeDasharray="4 4" strokeOpacity={0.5} />
      <g pointerEvents="none">{parts}</g>
    </svg>
    {ops.map((op, k) => <div key={`h${k}`} className={`lhead ${narrow ? 'tfnarrow' : ''}`} style={{ left: xs[k], top: top - 56, width: bw - 6 }}>
      <b title={op.name}>{narrow ? SHORT[op.kind] : op.name}</b>
      <span><Tex>{opSym(ops, k)}</Tex>{!narrow && <> <span className="shape">[{opShape(sim, k).join(', ')}]</span></>}</span>
      {!narrow && <span className="ldesc">{opDesc[op.kind]}</span>}
    </div>)}
    {nb > 1 && m.blocks.map((_, b) => { const ks = ops.map((o, k) => o.block === b ? k : -1).filter(k => k >= 0), xa = bx(ks[0]), xb = bx(ks[ks.length - 1]) + bw;
      return <div key={`blk${b}`} className="blocklabel" style={{ left: xa, width: xb - xa, top: top - 104 }}><span>Block {b + 1}</span></div>; })}
    <div className="lossNode" style={{ left: w - lossW - 16, top: rowY(Math.min(sim.focusT, T - 1)) + rowH / 2 }} aria-label="Loss node">
      <h4>Loss · cce</h4>
      <div style={{ textAlign: 'center', fontSize: 12 }}><Tex>{`L=-\\tfrac{1}{${ns}}\\sum_{t\\in\\text{mask}}\\ln p_{t,y_t}${sim.sampleLoss !== null ? `=${texNum(sim.sampleLoss)}` : ''}`}</Tex></div>
      <div className="k"><span>targets <Tex>{'y_t'}</Tex> (next token)</span></div>
      <div className="tftargets">{s.y.map((y, t) => <span key={t} className={`${s.mask[t] ? 'scored' : ''} ${t === sim.focusT ? 'on' : ''}`} title={s.mask[t] ? `position ${t + 1}: target ${sim.vocab[y]} (scored)` : `position ${t + 1}: target ${sim.vocab[y]}, not scored`}>{sim.vocab[y]}</span>)}</div>
      <div className="k"><span>scored positions</span><span className="tchip">{ns} of {T}</span></div>
      <div className="k"><span>sample loss <Tex>{'L'}</Tex></span><span className="mono" style={{ color: sim.sampleLoss !== null ? 'var(--bwd)' : 'var(--dim)' }}>{sim.sampleLoss !== null ? fmt(sim.sampleLoss, 4) : 'press Loss'}</span></div>
      <div style={{ fontSize: 10.5, color: 'var(--dim)', marginTop: 4, textAlign: 'center' }}>orange outline in the Output column = the target; dashed tokens are not scored</div>
    </div>
    <div className="scrub tfseq">
      <span className="muted">Following token</span><span className="mono">{sim.focusT + 1} ({sim.vocab[s.x[sim.focusT]]})</span>
      <span className="seqsw"><span className="muted">Sequence</span>
        <button className="btn mini" aria-label="Previous sequence" disabled={sim.playing || sim.N < 2} onClick={() => sim.switchSample(sim.activeSampleIndex - 1)}>◀</button>
        <span className="mono">{sim.activeSampleIndex + 1} / {sim.N}</span>
        <button className="btn mini" aria-label="Next sequence" disabled={sim.playing || sim.N < 2} onClick={() => sim.switchSample(sim.activeSampleIndex + 1)}>▶</button></span>
    </div>
    {sim.cacheStale && !playing && !upd && <div className="tip" style={{ left: left, top: bottom + 26, borderColor: '#6B4A10', color: '#FCD9A0' }}>Stale: weights changed, click Forward</div>}
    {hov && <div className="tip" style={{ left: Math.min(hov.x, w - 280), top: hov.y }}>{hov.text}</div>}
    {upd ? <UpdateNote eta={sim.learningRate} max={cMax} what="Yellow chips show how far each op's weights moved." /> : <div className="canvasNote">Each column is one step of the calculation; each row is one token. Attention columns show where each token looks (hatched = the future, masked). Click a column to open it, a token to follow it.</div>}
    <p className="sr">{`Transformer with ${m.blocks.length} block(s), ${m.heads} heads, d = ${m.d}. Input ${s.x.map(k => sim.vocab[k]).join(' ')}. ${P ? `Predictions ${Array.from({ length: T }, (_, t) => sim.vocab[pred(t)]).join(' ')}.` : 'Not computed yet.'}`}</p>
  </div>;
}
