// CNN L0: feature-map stack pipeline (§12.2).
import { StageFrame } from '../StageFrame.tsx';
import { stage } from '../walk.ts';
import { justUpdated, unitChanges } from '../changes.ts';
import { UpdateNote, ChangeChip, UPD } from '../UpdateNote.tsx';
import { useState } from 'react';
import type { KeyboardEvent, ReactElement } from 'react';
import { useCnn, Tex, actLabel } from '../common.tsx';
import { useSize, reducedMotion, glowOpacity } from '../Macro.tsx';
import { C, cellBg, clamp, fmt } from '../../notation.ts';
import { opParams, is3 } from '../../cnn/engine.ts';
import type { CnnOp, Map3, Val } from '../../cnn/engine.ts';
import { probBg } from './tensor.tsx';

export const opTitle = (op: CnnOp) => op.kind === 'input' ? 'Input' : op.kind === 'conv2d' ? `${op.name} · ${actLabel[op.activation]}`
  : op.kind === 'maxpool2d' ? `MaxPool 2×2` : op.kind === 'avgpool2d' ? 'AvgPool 2×2' : op.kind === 'flatten' ? 'Flatten' : op.kind === 'dense' && op.softmax ? `${op.name} + Softmax` : op.kind === 'dense' ? `${op.name} · ${actLabel[op.activation]}` : op.name;
/** KaTeX symbol(s) for op l's output (Notation Registry, §12.3). */
export const opSym = (op: CnnOp, l: number) => op.kind === 'input' ? 'a^{(0)}' : op.kind === 'conv2d' || (op.kind === 'dense' && !op.softmax) ? `z^{(${l})}\\!\\to a^{(${l})}` : op.kind === 'dense' ? `z^{(${l})}\\!\\to p` : `a^{(${l})}`;
const texNum = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
export const rms = (v: Val | null | undefined) => { if (!v) return 0; const f = is3(v) ? (v as Map3).flat(2) : v as number[]; return Math.sqrt(f.reduce((s, x) => s + x * x, 0) / Math.max(1, f.length)); };

interface Box { x0: number; x1: number; y0: number; y1: number }
export function CnnMacro({ onOpen }: { onOpen: (l: number, x: number) => void }) {
  const sim = useCnn();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [hov, setHov] = useState<{ l: number; f: number; r?: number; c?: number; x: number; y: number } | null>(null);
  const [hovCol, setHovCol] = useState<number | null>(null);
  const ops = sim.ops, n = ops.length, sh = sim.shapes, c = sim.cache, sc = sim.preset.scale;
  const st = stage(sim);
  const upd = justUpdated(sim), chg = unitChanges(sim), cTop = Math.max(0, ...[...chg.values()].map(c => c.max));
  const lossW = 220, left = 100, right = w - lossW - 170, top = 96, bottom = h - 60;
  const xs = ops.map((_, l) => left + (l * (right - left)) / Math.max(1, n - 1));
  const colW = (right - left) / Math.max(1, n - 1);
  const vals: (Val | undefined)[] = ops.map((_, l) => l === 0 ? sim.sample.x : c?.a[l]);
  const boxes: Box[] = []; const content: ReactElement[] = [];
  const playing = sim.playing, rm = reducedMotion();
  const mid = (top + bottom) / 2;

  ops.forEach((op, l) => {
    const s = sh[l], x = xs[l], v = vals[l];
    if (s.length === 3) {
      const [Cn, H, W] = s, gap = 24;
      const th = Math.min((bottom - top - (Cn - 1) * gap) / Cn, colW * 0.62, 170);
      const cs = clamp(Math.floor(th / Math.max(H, W)), 2, 22);
      const bh = cs * H, bw = cs * W, total = Cn * bh + (Cn - 1) * gap;
      const y0 = mid - total / 2;
      boxes.push({ x0: x - bw / 2, x1: x + bw / 2, y0, y1: y0 + total });
      for (let f = 0; f < Cn; f++) {
        const yy = y0 + f * (bh + gap), m = v ? (v as Map3)[f] : null;
        const dead = op.kind === 'conv2d' && sim.datasetDead[l]?.[f];
        content.push(<g key={`m${l}-${f}`} onMouseLeave={() => setHov(null)} opacity={sim.cacheStale && l > 0 ? 0.55 : 1}>
          {Array.from({ length: H }, (_, r) => Array.from({ length: W }, (_, cc) => {
            const val = m ? m[r][cc] : 0;
            return <rect key={`${r}-${cc}`} x={x - bw / 2 + cc * cs} y={yy + r * cs} width={cs - (cs > 4 ? 1 : 0)} height={cs - (cs > 4 ? 1 : 0)} fill={m ? cellBg(val, l === 0 ? 1 : sc.activation) : C.zero}
              onMouseEnter={() => setHov({ l, f, r, c: cc, x: x + bw / 2 + 8, y: yy + r * cs })} />;
          }))}
          <rect x={x - bw / 2 - 2} y={yy - 2} width={bw + 3} height={bh + 3} rx={3} fill="none" stroke={dead ? C.bwd2 : '#475569'} strokeWidth={dead ? 2 : 1} strokeDasharray={dead ? '4 3' : undefined} pointerEvents="none" />
          {Cn > 1 && <text x={x} y={yy + bh + 13} textAnchor="middle" style={{ font: '10.5px Inter', fill: '#94A3B8' }}>{op.kind === 'input' ? `channel ${f + 1}` : `filter ${f + 1}`}{dead ? ' · DEAD' : ''}</text>}
        </g>);
      }
    } else {
      const vec = v as number[] | undefined, K = s[0];
      const isOut = op.kind === 'dense' && op.softmax;
      const colsN = K <= 16 ? 1 : Math.ceil(K / 16), R = Math.ceil(K / colsN);
      const ch = clamp(Math.floor((bottom - top) / R), 4, 24), cw = colsN === 1 ? 50 : clamp(Math.floor(colW * 0.6 / colsN), 4, 30);
      const total = R * ch, y0 = mid - total / 2;
      const groups: { vv?: number[]; dx: number; prob: boolean; sym: string }[] = isOut ? [{ vv: vec, dx: -30, prob: false, sym: 'z' }, { vv: c?.p, dx: 30, prob: true, sym: 'p' }] : [{ vv: vec, dx: 0, prob: false, sym: op.kind === 'flatten' ? 'a' : 'a' }];
      const bw = colsN * cw;
      boxes.push({ x0: x + groups[0].dx - bw / 2, x1: x + groups[groups.length - 1].dx + bw / 2, y0, y1: y0 + total });
      groups.forEach((g, gi) => content.push(<g key={`v${l}-${gi}`} opacity={sim.cacheStale ? 0.55 : 1}>
        {Array.from({ length: K }, (_, i) => {
          const cc = Math.floor(i / R), r = i % R, val = g.vv?.[i];
          const xx = x + g.dx - bw / 2 + cc * cw, yy = y0 + r * ch;
          return <g key={i} onMouseEnter={() => setHov({ l, f: gi, r: i, x: x + g.dx + bw / 2 + 8, y: yy })} onMouseLeave={() => setHov(null)}>
            <rect x={xx} y={yy} width={cw - 1} height={ch - 1} rx={2} fill={val === undefined ? C.zero : g.prob ? probBg(val) : cellBg(val, op.kind === 'dense' ? sc.logit : sc.activation)} />
            {ch >= 16 && cw >= 40 && <text x={xx + cw / 2} y={yy + ch / 2 + 3.5} textAnchor="middle" style={{ font: '10px JetBrains Mono', fill: g.prob && (val ?? 0) > 0.3 ? '#1E1B04' : '#F1F5F9' }}>{val === undefined ? '·' : fmt(val, 3)}</text>}
            {isOut && gi === 1 && ch >= 12 && <text x={xx + cw + 5} y={yy + ch / 2 + 3.5} style={{ font: '10.5px Inter', fill: i === sim.sample.y ? '#FCD9A0' : '#94A3B8' }}>{sim.classes[i]}</text>}
          </g>;
        })}
        {isOut && <text x={x + g.dx} y={y0 + total + 14} textAnchor="middle" className="nlabel" style={{ fontSize: 12 }}>{g.sym}{g.sym === 'z' && <tspan className="s" dy={-5}>({l})</tspan>}</text>}
      </g>));
    }
    const b = boxes[l];
    content.push(<g key={`badge${l}`}>
      <rect x={b.x0 - 6} y={b.y1 + 20} width={b.x1 - b.x0 + 12} height={15} rx={7} fill="#162036" stroke="#2A3854" />
      <text x={(b.x0 + b.x1) / 2} y={b.y1 + 31} textAnchor="middle" style={{ font: '10px Inter', fill: '#94A3B8' }}>{opParams(op)} params</text>
    </g>);
  });

  // bands between stacks
  const bands: ReactElement[] = [], parts: ReactElement[] = [];
  const showFwd = !rm && (playing || sim.state === 'FORWARDED');
  const showBwd = sim.backwardOverlayEnabled && sim.state === 'BACKWARDED' && !!sim.grads;
  for (let l = 0; l < n - 1; l++) {
    const a = boxes[l], b = boxes[l + 1];
    const xa = a.x1 + 8, xb = b.x0 - 8; if (xb - xa < 10) continue;
    const ha = Math.min(a.y1 - a.y0, 120) / 2, hb = Math.min(b.y1 - b.y0, 80) / 2;
    const d = `M${xa},${mid - ha} L${xb},${mid - hb} L${xb},${mid + hb} L${xa},${mid + ha} Z`;
    bands.push(<path key={`b${l}`} d={d} fill="#1E3A5F" fillOpacity={hovCol === l + 1 ? 0.55 : 0.35} />);
    if (showBwd && sim.grads!.da[l + 1]) bands.push(<path key={`g${l}`} d={d} fill={C.bwd} fillOpacity={0.08 + 0.4 * glowOpacity(rms(sim.grads!.da[l + 1]))}><title>{`Backward: RMS(∂L/∂a(${l + 1})) = ${fmt(rms(sim.grads!.da[l + 1]), 4)}`}</title></path>);
    const p = `M${xa},${mid} L${xb},${mid}`;
    if (showFwd) parts.push(<g key={`p${l}`}><circle r={4} fill="#fff" stroke={C.surface}><animateMotion dur="0.9s" begin={`${playing ? 0 : l * 0.4}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={p} /></circle><circle r={2} fill={C.fwd}><animateMotion dur="0.9s" begin={`${playing ? 0 : l * 0.4}s`} repeatCount={playing ? 'indefinite' : 1} fill="remove" path={p} /></circle></g>);
    if (showBwd && !rm) parts.push(<g key={`q${l}`}><circle r={4} fill="#fff" stroke={C.surface}><animateMotion dur="1.1s" repeatCount="indefinite" path={`M${xb},${mid} L${xa},${mid}`} /></circle><circle r={2} fill={C.bwd}><animateMotion dur="1.1s" repeatCount="indefinite" path={`M${xb},${mid} L${xa},${mid}`} /></circle></g>);
  }
  const last = boxes[n - 1];
  const lx = Math.min((last?.x1 ?? right) + 120, w - lossW - 12);
  const onKey = (e: KeyboardEvent, l: number) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(l, xs[l]); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); const t = clamp(l + (e.key === 'ArrowRight' ? 1 : -1), 0, n - 1); (document.querySelector(`[data-col="${t}"]`) as HTMLElement | null)?.focus(); }
  };
  const y = sim.sample.y, py = c?.p && y >= 0 ? c.p[y] : null;
  const pred = c?.p ? c.p.indexOf(Math.max(...c.p)) : -1;
  const tipV = hov ? (() => {
    const v = vals[hov.l]; const op = ops[hov.l];
    if (sh[hov.l].length === 3) { const m = v ? (v as Map3)[hov.f] : null; return m && hov.r !== undefined ? `${op.kind === 'input' ? 'a(0)' : `a(${hov.l})`} filter ${hov.f + 1} [${hov.r! + 1},${hov.c! + 1}] = ${fmt(m[hov.r!][hov.c!], 4)}` : 'not computed'; }
    const vv = hov.f === 1 ? c?.p : v as number[] | undefined;
    return vv ? `${hov.f === 1 ? 'p' : op.kind === 'dense' && op.softmax ? `z(${hov.l})` : `a(${hov.l})`}[${hov.r! + 1}] = ${fmt(vv[hov.r!], 4)}` : 'not computed';
  })() : null;

  return <div className="macro" ref={ref}>
    <svg role="group" aria-label="CNN feature-map pipeline">
      <defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3" /></filter></defs>
      {ops.map((_, l) => { const b = boxes[l]; if (!b) return null; const bw = Math.max(b.x1 - b.x0 + 40, 110);
        return <g key={`col${l}`}><rect data-col={l} className={`layerBox ${hovCol === l ? 'hl' : ''}`} x={(b.x0 + b.x1) / 2 - bw / 2} y={top - 56} width={bw} height={bottom - top + 100} rx={12}
          tabIndex={0} role="button" aria-label={`${opTitle(ops[l])}, shape [${sh[l].join(', ')}]. Press Enter to pin it.`}
          onClick={() => onOpen(l, xs[l])} onKeyDown={e => onKey(e, l)} onMouseEnter={() => setHovCol(l)} onMouseLeave={() => setHovCol(null)} onFocus={() => setHovCol(l)} onBlur={() => setHovCol(null)}><title>Click to pin {opTitle(ops[l])} to the left edge</title></rect>{st && st.view === l && <StageFrame x={(b.x0 + b.x1) / 2 - bw / 2} y={top - 56} w={bw} h={bottom - top + 100} color={st.color} text={st.text} tag={'CURRENT LAYER'} />}
          {upd && chg.get(l) && <><rect x={(b.x0 + b.x1) / 2 - bw / 2} y={top - 56} width={bw} height={bottom - top + 100} rx={12} fill="none" stroke={UPD} strokeOpacity={0.3 + 0.6 * chg.get(l)!.max / Math.max(1e-12, cTop)} strokeWidth={2} pointerEvents="none" /><ChangeChip x={(b.x0 + b.x1) / 2} y={top - 80} c={chg.get(l)!} top={cTop} /></>}</g>; })}
      <g>{bands}</g>
      {last && <line x1={last.x1 + 4} y1={mid} x2={lx} y2={mid} stroke={C.bwd} strokeDasharray="4 4" strokeOpacity={0.6} />}
      <g>{content}</g>
      <g pointerEvents="none">{parts}</g>
    </svg>
    {ops.map((op, l) => <div key={`h${l}`} className="lhead" style={{ left: (boxes[l].x0 + boxes[l].x1) / 2, top: top - 50 }}>
      <b>{opTitle(op)}</b>
      <span><Tex>{opSym(op, l)}</Tex> <span className="shape">[{sh[l].join(', ')}]</span></span>
    </div>)}
    {sim.trainable ? <div className="lossNode" style={{ left: lx, top: mid }} aria-label="Loss node">
      <h4>Loss · cce</h4>
      <div style={{ textAlign: 'center', fontSize: 12 }}><Tex>{py !== null && sim.sampleLoss !== null ? `L=-\\ln p_y=-\\ln ${texNum(py)}=${texNum(sim.sampleLoss)}` : 'L=-\\ln p_y'}</Tex></div>
      <div className="k"><span>class label <Tex>{'y'}</Tex></span><span className="tchip">{y}</span></div>
      <div style={{ textAlign: 'right', fontSize: 11.5, color: '#FCD9A0' }}>“{sim.classes[y]}”</div>
      <div className="k"><span>sample loss <Tex>{'L'}</Tex></span><span className="mono" style={{ color: sim.sampleLoss !== null ? 'var(--bwd)' : 'var(--dim)' }}>{sim.sampleLoss !== null ? fmt(sim.sampleLoss, 4) : 'press Loss'}</span></div>
      <div style={{ fontSize: 10.5, color: 'var(--dim)', marginTop: 4, textAlign: 'center' }}>the target is a label on the Loss node, not an output cell</div>
    </div> : <div className="lossNode" style={{ left: lx, top: mid, borderColor: '#6B6410', background: 'rgba(240,228,66,.05)' }} aria-label="Prediction">
      <h4 style={{ color: 'var(--prob)' }}>Prediction</h4>
      <div style={{ textAlign: 'center', fontSize: 26, fontWeight: 700 }}>{pred >= 0 ? sim.classes[pred] : '·'}</div>
      <div className="k"><span><Tex>{'\\max_k p_k'}</Tex></span><span className="mono">{c?.p ? fmt(c.p[pred], 3) : '—'}</span></div>
      {y >= 0 && <div className="k"><span>gallery label</span><span className="tchip">{sim.classes[y]}</span></div>}
      <div style={{ fontSize: 10.5, color: 'var(--dim)', marginTop: 4, textAlign: 'center' }}>pretrained · inference only (no loss or training)</div>
    </div>}
    {sim.cacheStale && !playing && !upd && <div className="tip" style={{ left: xs[1] - 60, top: bottom + 40, borderColor: '#6B4A10', color: '#FCD9A0' }}>Stale — weights changed, click Forward</div>}
    {hov && tipV && <div className="tip" style={{ left: Math.min(hov.x, w - 260), top: hov.y }}>{tipV}</div>}
    {upd ? <UpdateNote eta={sim.learningRate} max={cTop} what="Yellow chips show how far each layer's weights moved." /> : <div className="canvasNote">Layers are feature-map stacks joined by bands. Hover a pixel for its value. Click a layer to pin it to the left edge.</div>}
    <p className="sr">{`CNN with ${n} operations: ${ops.map((op, l) => `${opTitle(op)} [${sh[l].join('×')}]`).join(', then ')}. ${c?.p ? `Predicted class ${sim.classes[pred]} with probability ${fmt(c.p[pred], 3)}.` : 'Not computed yet.'}`}</p>
  </div>;
}
