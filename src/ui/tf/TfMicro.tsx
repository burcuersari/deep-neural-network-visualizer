// Transformer L1–L3 (§14.3): one op pinned in the Left Dock, a view picker (v3.7) and the op's math with captions.
import { useEffect, useMemo, useState } from 'react';
import { DockX, useDockBlankClick } from '../DockClose.tsx';
import type { ReactNode } from 'react';
import { useTf, Tex, Matrix, col, Cap, ViewPicker } from '../common.tsx';
import { useSize } from '../Macro.tsx';
import { hl } from '../Micro.tsx';
import { vc, vg } from '../walk.ts';
import { C, cellBg, clamp, fmt } from '../../notation.ts';
import { probBg, VecGrid } from '../cnn/tensor.tsx';
import { gelu, dgelu, EPS } from '../../tf/engine.ts';
import type { TfOp, OpCache } from '../../tf/engine.ts';
import { samplingDist } from '../../tf/sim.ts';
import type { TfSim } from '../../tf/sim.ts';
import { opSym, opShape, rms2 } from './TfMacro.tsx';
import { TF_SNIPPET_TORCH } from '../../tf/upload.ts';

const tex4 = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
const sub = (n: number) => String(n).split('').map(d => '₀₁₂₃₄₅₆₇₈₉'[+d]).join('');

/** A [T × n] tensor with one row per token (token chips on the left); the focused token's row is outlined. */
export function TokMat({ M, label, scale = 2, prob = false, cs = 0, maxW = 420, onRow, decimals = 2, mask }: { M: number[][]; label: string; scale?: number; prob?: boolean; cs?: number; maxW?: number; onRow?: boolean; decimals?: number; mask?: (i: number, j: number) => boolean }) {
  const sim = useTf();
  const T = M.length, n = M[0]?.length ?? 0, s = sim.sample;
  const w = cs || clamp(Math.floor(maxW / Math.max(1, n)), 4, 40), hh = Math.max(14, Math.min(26, w));
  const nums = w >= 30;
  return <div className="tokmat" role="grid" aria-label={`${label}, shape [${T}, ${n}]`}>
    {M.map((r, i) => <div key={i} className={`tmrow ${i === sim.focusT ? 'on' : ''}`} onClick={onRow === false ? undefined : () => sim.setFocus(i)}>
      <span className="tmtok" title={`token ${i + 1}`}>{sim.vocab[s.x[i]] ?? i + 1}</span>
      {r.map((v, j) => { const mk = mask?.(i, j);
        return <i key={j} role="gridcell" className={mk ? 'masked' : ''} title={mk ? `${label}[${i + 1},${j + 1}]: masked (future)` : `${label}[${i + 1},${j + 1}] = ${fmt(v, 4)}`} aria-label={mk ? 'masked' : fmt(v, 4)}
          style={{ width: w, height: hh, background: mk ? undefined : prob ? probBg(Math.max(v, 0.03)) : cellBg(v, scale), color: prob && v > 0.3 ? '#1E1B04' : undefined }}>{nums ? (mk ? '' : fmt(v, decimals)) : ''}</i>; })}
    </div>)}
    <div className="cap">{label} <span className="mono" style={{ color: 'var(--dim)' }}>[{T}×{n}]</span></div>
  </div>;
}
const empty = (sim: TfSim, what = 'see the numbers') => <div className="empty">Press <b>Forward</b>{sim.playSpeed === 'layer' ? ' (or Next ▶ until this op is reached)' : ''} to {what}.</div>;
const emptyG = (sim: TfSim) => <div className="empty">{sim.state === 'LOSS_COMPUTED' ? <>Press <b>Backward</b> to compute the gradients.</> : <>Run <b>Forward → Loss → Backward</b> to see the gradients.</>}</div>;
const inputOf = (c: { ops: OpCache[] }, k: number, op: TfOp) => op.kind === 'add1' || op.kind === 'add2' ? c.ops[k - 3]?.out : c.ops[k - 1]?.out;

// ---------------- Left Dock
function TfDock({ k }: { k: number }) {
  const blankClose = useDockBlankClick();
  const sim = useTf();
  const op = sim.ops[k], c = vc(sim, k), oc = c?.ops[k], s = sim.sample, t = sim.focusT, sc = sim.preset.scale;
  return <aside className="dock cdock" onClick={blankClose} aria-label={`Pinned op ${op.name}`}>
    <header><span>{op.name.toUpperCase()}{op.block >= 0 && sim.model.blocks.length === 1 ? ' · BLOCK 1' : ''}</span><span className="pin">📌 pinned<DockX /></span></header>
    <div className="dockbody">
      <div className="dshape"><Tex>{opSym(sim.ops, k)}</Tex> <span className="shape">[{opShape(sim, k).join(', ')}]</span></div>
      <div className="row" style={{ gap: 4, flexWrap: 'wrap' }} role="radiogroup" aria-label="Focused token">
        {s.x.map((x, i) => <button key={i} role="radio" aria-checked={i === t} className={`btn mini tokbtn ${i === t ? 'on' : ''}`} onClick={() => sim.setFocus(i)} title={`Follow token ${i + 1}`}>{sim.vocab[x]}<sub>{i + 1}</sub></button>)}
      </div>
      {!oc ? <div className="empty">Not computed yet.</div> : op.kind === 'attn' ? <TokMat M={oc.attn!.A[Math.max(0, sim.head)]} label={`A (head ${Math.max(0, sim.head) + 1})`} prob cs={Math.min(24, Math.floor(200 / sim.T))} mask={(i, j) => j > i} />
        : op.kind === 'out' ? <TokMat M={oc.p!} label="p" prob cs={Math.min(26, Math.floor(200 / sim.model.V))} />
          : <TokMat M={op.kind === 'mlp' ? oc.mlp!.hact : oc.out} label={op.kind === 'mlp' ? 'GELU(h)' : 'output'} scale={op.kind === 'mlp' ? 1 : sc.activation} cs={op.kind === 'mlp' ? 3 : Math.min(14, Math.floor(220 / sim.model.d))} />}
      <label className="muted tokedit">Change token {t + 1} <select aria-label={`Token at position ${t + 1}`} value={s.x[t]} disabled={sim.playing || sim.state === 'DIVERGED'} onChange={e => sim.editToken(t, +e.target.value)}>
        {sim.vocab.map((v, i) => <option key={i} value={i}>{v}</option>)}</select></label>
      {op.kind === 'out' && oc?.p && <>
        <div className="dshape">token {t + 1}: next = <b style={{ color: s.mask[t] ? '#FCD9A0' : '#64748B' }}>{sim.vocab[s.y[t]]}</b>{s.mask[t] ? '' : ' (not scored)'}</div>
        <div className="pbars">{oc.p[t].map((p, i) => <div key={i} className={i === s.y[t] && s.mask[t] ? 'tgt' : ''}><span>{sim.vocab[i]}</span><i style={{ width: `${Math.max(2, p * 100)}%`, background: probBg(Math.max(p, 0.12)) }} /><em>{fmt(p, 3)}</em></div>)}</div>
      </>}
    </div>
  </aside>;
}

// ---------------- Embedding
function EmbedView({ k }: { k: number }) {
  const sim = useTf();
  const c = vc(sim, k), oc = c?.ops[k], s = sim.sample, t = sim.focusT, m = sim.model, tok = s.x[t];
  return <>
    <div className="eq"><Tex>{'X^{(0)}_t = E[x_t] + P[t]'}</Tex></div>
    <Cap>Calculated by a table lookup, not a multiplication: each token picks its own row of the embedding matrix E, each position picks its row of P, and the two vectors are added.</Cap>
    {!oc ? empty(sim) : <>
      <p>Token <b>{t + 1}</b> is <b>{sim.vocab[tok]}</b>, so it takes row “{sim.vocab[tok]}” of <Tex>{'E'}</Tex> and row {t + 1} of <Tex>{'P'}</Tex> (click another token in the dock to switch).</p>
      <div className="scrollm"><div className="mrow">
        <Matrix name="E[x_t]" data={col(oc.tok![t])} compact caption={<Tex>{`E[\\text{${sim.vocab[tok]}}]`}</Tex>} decimals={2} /><span className="op">+</span>
        <Matrix name="P[t]" data={col(oc.pos![t])} compact caption={<Tex>{`P[${t + 1}]`}</Tex>} decimals={2} /><span className="op">=</span>
        <Matrix name="X0_t" data={col(oc.out[t])} compact caption={<Tex>{`X^{(0)}_{${t + 1}}`}</Tex>} decimals={2} />
      </div></div>
      <Cap>Each vector has d = {m.d} numbers. The token part says what the token is; the position part says where it is. Attention alone cannot tell positions apart, so P is what lets the model count.</Cap>
      <div className="mrow" style={{ alignItems: 'flex-start' }}>
        <TokMat M={oc.tok!} label="token rows E[x]" maxW={200} /><span className="op">+</span><TokMat M={oc.pos!} label="position rows P" maxW={200} /><span className="op">=</span><TokMat M={oc.out} label="X⁽⁰⁾" maxW={200} />
      </div>
    </>}
  </>;
}
function EmbedMatrices() {
  const sim = useTf();
  const m = sim.model, s = sim.sample, used = new Set(s.x);
  return <>
    <Cap>The two learned tables. Highlighted rows are the ones this sequence uses: only those rows receive gradient in this training step (a sparse update).</Cap>
    <div className="scrollm"><div className="mrow" style={{ alignItems: 'flex-start' }}>
      <div><Matrix name="E" data={m.E} compact caption={<Tex>{'E'}</Tex>} dims={`${m.V}×${m.d}`} hl={r => used.has(r)} decimals={2} /><div className="muted" style={{ fontSize: 11 }}>rows: {sim.vocab.join(' ')}</div></div>
      <Matrix name="P" data={m.P} compact caption={<Tex>{'P'}</Tex>} dims={`${m.Tmax}×${m.d}`} hl={r => r < sim.T} decimals={2} />
    </div></div>
    <p className="muted">E is used twice: here to turn tokens into vectors, and at the output (tied unembedding) to turn vectors back into token scores.</p>
  </>;
}

// ---------------- LayerNorm
function LnView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], c = vc(sim, k), oc = c?.ops[k], t = sim.focusT;
  const p = op.kind === 'lnf' ? sim.model.lnf : op.kind === 'ln1' ? sim.model.blocks[op.block].ln1 : sim.model.blocks[op.block].ln2;
  const x = c ? inputOf(c, k, op)?.[t] : undefined;
  return <>
    <div className="eq"><Tex>{'\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sqrt{\\sigma^2+\\varepsilon}}+\\beta,\\qquad \\mu=\\tfrac1d\\sum_j x_j,\\quad \\sigma^2=\\tfrac1d\\sum_j (x_j-\\mu)^2'}</Tex></div>
    <Cap>Calculated per token, across its {sim.model.d} numbers: subtract the mean, divide by the standard deviation, then apply a learned scale γ and shift β. It keeps the numbers in a steady range so training stays stable.</Cap>
    {!oc || !x ? empty(sim) : <>
      <div className="eq"><Tex>{`\\mu_{${t + 1}}=${tex4(oc.ln!.mu[t])},\\quad \\sigma^2_{${t + 1}}=${tex4(oc.ln!.v[t])},\\quad \\sqrt{\\sigma^2+10^{-5}}=${tex4(Math.sqrt(oc.ln!.v[t] + EPS))}`}</Tex></div>
      <Cap>The exact mean and variance of token {t + 1}’s vector (variance with 1/d, as in PyTorch; ε = 10⁻⁵ avoids dividing by zero).</Cap>
      <div className="scrollm"><div className="mrow">
        <Matrix name="x" data={col(x)} compact caption={<Tex>{'x'}</Tex>} decimals={2} /><span className="op">→</span>
        <Matrix name="xhat" data={col(oc.ln!.xhat[t])} compact caption={<Tex>{'\\hat x'}</Tex>} decimals={2} /><span className="op">⊙</span>
        <Matrix name="gamma" data={col(p.g)} compact caption={<Tex>{'\\gamma'}</Tex>} decimals={2} /><span className="op">+</span>
        <Matrix name="beta" data={col(p.b)} compact caption={<Tex>{'\\beta'}</Tex>} decimals={2} /><span className="op">=</span>
        <Matrix name="y" data={col(oc.out[t])} compact caption={<Tex>{'\\mathrm{LN}(x)'}</Tex>} decimals={2} />
      </div></div>
      <Cap>x̂ has mean 0 and variance 1. γ starts at 1 and β at 0; training adjusts them.</Cap>
      <div className="mrow" style={{ alignItems: 'flex-start' }}><TokMat M={inputOf(c!, k, op)!} label="input" maxW={260} /><span className="op">→</span><TokMat M={oc.out} label="LN output" maxW={260} /></div>
    </>}
  </>;
}

// ---------------- Attention
function HeadPicker() {
  const sim = useTf();
  return <div className="seg" role="radiogroup" aria-label="Attention head" style={{ marginBottom: 8 }}>
    {Array.from({ length: sim.model.heads }, (_, h) => <button key={h} role="radio" aria-checked={sim.head === h} className={`btn mini ${sim.head === h ? 'on' : ''}`} onClick={() => sim.setHead(h)}>Head {h + 1}</button>)}
    <button role="radio" aria-checked={sim.head === -1} className={`btn mini ${sim.head === -1 ? 'on' : ''}`} onClick={() => { sim.head = -1; sim.emit(); }}>mean</button>
  </div>;
}
function AttnPattern({ k }: { k: number }) {
  const sim = useTf();
  const c = vc(sim, k), a = c?.ops[k]?.attn, T = sim.T, H = sim.model.heads, dh = sim.model.d / H, s = sim.sample;
  const [cell, setCell] = useState<[number, number] | null>(null);
  const hd = sim.head;
  const A = a ? (hd < 0 ? a.A[0].map((r, i) => r.map((_, j) => a.A.reduce((q, Ah) => q + Ah[i][j], 0) / H)) : a.A[hd]) : null;
  const S = a && hd >= 0 ? a.S[hd] : null;
  const cs = clamp(Math.floor(300 / T), 22, 40);
  const grid = (M: number[][], prob: boolean, name: string) => <div className="tokmat" role="grid" aria-label={name}>
    <div className="tmrow head"><span className="tmtok" />{s.x.map((x, j) => <b key={j} style={{ width: cs }}>{sim.vocab[x]}</b>)}</div>
    {M.map((r, i) => <div key={i} className={`tmrow ${i === sim.focusT ? 'on' : ''}`}>
      <span className="tmtok">{sim.vocab[s.x[i]]}</span>
      {r.map((v, j) => j > i ? <i key={j} className="masked" style={{ width: cs, height: 24 }} title="masked: the future">{prob ? '0' : '−∞'}</i>
        : <i key={j} style={{ width: cs, height: 24, background: prob ? probBg(Math.max(v, 0.03)) : cellBg(v, 4), color: prob && v > 0.3 ? '#1E1B04' : undefined, outline: cell && cell[0] === i && cell[1] === j ? '2px solid #fff' : undefined }}
          onMouseEnter={() => setCell([i, j])} onFocus={() => setCell([i, j])} tabIndex={-1} title={`${name}[${i + 1},${j + 1}] = ${fmt(v, 4)}`}>{fmt(v, 2)}</i>)}
      {prob && <em className="rowsum">Σ = {fmt(r.reduce((q, v) => q + v, 0), 3)}</em>}
    </div>)}
    <div className="cap">{name} <span className="mono" style={{ color: 'var(--dim)' }}>[{T}×{T}]</span> · rows: the token looking · columns: the token looked at</div>
  </div>;
  return <>
    <HeadPicker />
    <div className="eq"><Tex>{'S=\\frac{QK^\\top}{\\sqrt{d_h}},\\qquad A=\\mathrm{softmax}(\\mathrm{mask}(S)),\\qquad O=AV'}</Tex></div>
    <Cap>Calculated by comparing every token’s query with every earlier token’s key (a dot product, divided by √d_h = √{dh}). The causal mask sets future scores to −∞, so after Softmax they get exactly 0. Each row of A sums to 1.</Cap>
    {!a || !A ? empty(sim, 'see where each token looks') : <>
      <div className="mrow" style={{ alignItems: 'flex-start', flexWrap: 'wrap' }}>
        {S && grid(S, false, `S (head ${hd + 1})`)}
        {grid(A, true, hd < 0 ? 'A (mean over heads)' : `A (head ${hd + 1})`)}
      </div>
      {cell && hd >= 0 && cell[1] <= cell[0] && (() => { const [i, j] = cell, o = hd * dh; const q = a.Q[i].slice(o, o + dh), kk = a.K[j].slice(o, o + dh);
        return <><div className="eq"><Tex>{`S_{${i + 1},${j + 1}}=\\frac{Q_{${i + 1}}\\cdot K_{${j + 1}}}{\\sqrt{${dh}}}=\\frac{${q.map((v, x) => `${tex4(v)}\\cdot${tex4(kk[x])}`).slice(0, 3).join('+')}+\\dots}{${tex4(Math.sqrt(dh))}}=${tex4(a.S[hd][i][j])}`}</Tex></div>
          <Cap>How strongly token {i + 1} ({sim.vocab[s.x[i]]}) matches token {j + 1} ({sim.vocab[s.x[j]]}) in head {hd + 1}: the dot product of its {dh}-number query and the other token’s key.</Cap></>; })()}
      <p className="muted">Hover a score to see its dot product. Bright cells in a row show which earlier tokens that position copies from. In this task the next token equals the token two places back, so trained heads learn to look there.</p>
    </>}
  </>;
}
function QkvView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], B = sim.model.blocks[op.block], c = vc(sim, k), a = c?.ops[k]?.attn, X = c?.ops[k - 1]?.out, H = sim.model.heads, d = sim.model.d, dh = d / H;
  const hd = Math.max(0, sim.head);
  return <>
    <HeadPicker />
    <div className="eq"><Tex>{'Q=XW_Q+b_Q,\\quad K=XW_K+b_K,\\quad V=XW_V+b_V \\;\\to\\; \\text{split into heads }[H,T,d_h]'}</Tex></div>
    <Cap>Calculated by three ordinary matrix multiplications of the normalised tokens X [{sim.T}×{d}] with W_Q, W_K, W_V [{d}×{d}]. Columns {hd * dh + 1}–{(hd + 1) * dh} belong to head {hd + 1} (each head gets d_h = {dh} columns).</Cap>
    {!a || !X ? empty(sim) : <>
      <div className="mrow" style={{ alignItems: 'flex-start', flexWrap: 'wrap', gap: 10 }}>
        <TokMat M={X} label="X = LN(stream)" maxW={180} /><span className="op">→</span>
        {(['Q', 'K', 'V'] as const).map(n => <TokMat key={n} M={a[n].map(r => r.slice(hd * dh, (hd + 1) * dh))} label={`${n} (head ${hd + 1})`} maxW={150} />)}
      </div>
      <Cap>Q asks “what am I looking for?”, K answers “what do I contain?”, V is “what I pass on if chosen”. Only the {dh} columns of head {hd + 1} are shown.</Cap>
      <div className="scrollm"><div className="mrow"><Matrix name="W_Q" data={B.Wq.map(r => r.slice(hd * dh, (hd + 1) * dh))} compact caption={<Tex>{`W_Q\\text{ (head ${hd + 1})}`}</Tex>} dims={`${d}×${dh}`} decimals={2} />
        <Matrix name="W_K" data={B.Wk.map(r => r.slice(hd * dh, (hd + 1) * dh))} compact caption={<Tex>{`W_K\\text{ (head ${hd + 1})}`}</Tex>} dims={`${d}×${dh}`} decimals={2} /></div></div>
    </>}
  </>;
}
function MixView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], B = sim.model.blocks[op.block], c = vc(sim, k), oc = c?.ops[k], a = oc?.attn, i = sim.focusT, H = sim.model.heads, dh = sim.model.d / H, s = sim.sample;
  const hd = Math.max(0, sim.head);
  return <>
    <HeadPicker />
    <div className="eq"><Tex>{'O_i=\\sum_{j\\le i}A_{ij}V_j,\\qquad Y=\\mathrm{concat}(O^{(1)},\\dots,O^{(H)})\\,W_O+b_O'}</Tex></div>
    <Cap>Calculated as a weighted average: token {i + 1} takes every earlier token’s value vector V_j, weighted by its attention A_ij (which sum to 1). The heads’ results are placed side by side and mixed by W_O.</Cap>
    {!a || !oc ? empty(sim) : <>
      <div className="scrollm"><div className="mrow">
        {Array.from({ length: i + 1 }, (_, j) => <span key={j} className="mixterm"><span className="mono" style={{ color: '#F0E442' }}>{fmt(a.A[hd][i][j], 2)}</span>×<Matrix name={`V_${j + 1}`} data={col(a.V[j].slice(hd * dh, (hd + 1) * dh))} compact caption={<Tex>{`V_{${j + 1}}\\,(\\text{${sim.vocab[s.x[j]]}})`}</Tex>} decimals={2} />{j < i && <span className="op">+</span>}</span>)}
        <span className="op">=</span><Matrix name="O_i" data={col(a.O[i].slice(hd * dh, (hd + 1) * dh))} compact caption={<Tex>{`O_{${i + 1}}^{(${hd + 1})}`}</Tex>} decimals={2} />
      </div></div>
      <Cap>Head {hd + 1} for token {i + 1}: future tokens are not in the sum at all (masked).</Cap>
      <div className="scrollm"><div className="mrow">
        <Matrix name="O concat" data={[a.O[i]]} compact caption={<Tex>{`\\mathrm{concat}(O_{${i + 1}})`}</Tex>} decimals={2} /><span className="op">·</span>
        <Matrix name="W_O" data={B.Wo} compact caption={<Tex>{'W_O'}</Tex>} dims={`${sim.model.d}×${sim.model.d}`} decimals={2} /><span className="op">+ b_O =</span>
        <Matrix name="Y_i" data={[oc.out[i]]} compact caption={<Tex>{`Y_{${i + 1}}`}</Tex>} decimals={2} />
      </div></div>
      <Cap>The output projection turns the {H} heads’ {dh}-number results into one {sim.model.d}-number update that is added to the residual stream next.</Cap>
    </>}
  </>;
}

// ---------------- Residual add
function AddView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], c = vc(sim, k), oc = c?.ops[k], t = sim.focusT;
  const skip = c?.ops[k - 3]?.out, branch = c?.ops[k - 1]?.out, what = op.kind === 'add1' ? 'attention' : 'MLP';
  return <>
    <div className="eq"><Tex>{op.kind === 'add1' ? "X' = X + \\mathrm{Attention}(\\mathrm{LN}(X))" : "X^{\\text{new}} = X' + \\mathrm{MLP}(\\mathrm{LN}(X'))"}</Tex></div>
    <Cap>Calculated by adding two vectors number by number: the stream that skipped around the sub-layer, and the {what} sub-layer’s output. The sub-layer only has to learn a change to the stream, not a whole new one.</Cap>
    {!oc || !skip || !branch ? empty(sim) : <>
      <div className="scrollm"><div className="mrow">
        <Matrix name="skip" data={col(skip[t])} compact caption={<Tex>{'\\text{skip}'}</Tex>} decimals={2} /><span className="op">+</span>
        <Matrix name="branch" data={col(branch[t])} compact caption={<Tex>{`\\text{${what}}`}</Tex>} decimals={2} /><span className="op">=</span>
        <Matrix name="sum" data={col(oc.out[t])} compact caption={<Tex>{opSym(sim.ops, k)}</Tex>} decimals={2} />
      </div></div>
      <Cap>Token {t + 1}: each output number is just skip + branch. This running sum through the whole model is called the residual stream.</Cap>
      <div className="mrow" style={{ alignItems: 'flex-start' }}><TokMat M={skip} label="skip" maxW={200} /><span className="op">+</span><TokMat M={branch} label={what} maxW={200} /><span className="op">=</span><TokMat M={oc.out} label="stream" maxW={200} /></div>
    </>}
  </>;
}

// ---------------- MLP
function MlpView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], c = vc(sim, k), oc = c?.ops[k], t = sim.focusT, m = sim.model;
  const x = c?.ops[k - 1]?.out[t];
  return <>
    <div className="eq"><Tex>{'h=xW_1+b_1,\\qquad a=\\mathrm{GELU}(h),\\qquad \\mathrm{MLP}(x)=aW_2+b_2'}</Tex></div>
    <Cap>Calculated per token, with no mixing between tokens: expand the {m.d} numbers to {m.dff} with W_1, bend them with GELU, then project back to {m.d} with W_2. Attention moves information between tokens; the MLP processes it inside each token.</Cap>
    {!oc || !x ? empty(sim) : <>
      <div className="scrollm"><div className="mrow" style={{ alignItems: 'flex-start' }}>
        <VecGrid v={x} scale={sim.preset.scale.activation} label="x" cs={22} decimals={2} /><span className="op">·W₁+b₁→</span>
        <VecGrid v={oc.mlp!.hpre[t]} scale={2} label="h" cs={20} decimals={1} /><span className="op">GELU→</span>
        <VecGrid v={oc.mlp!.hact[t]} scale={1} label="a" cs={20} decimals={1} /><span className="op">·W₂+b₂→</span>
        <VecGrid v={oc.out[t]} scale={sim.preset.scale.activation} label="MLP(x)" cs={22} decimals={2} />
      </div></div>
      <Cap>Token {t + 1}: {m.d} → {m.dff} → {m.d}. Units with a negative h come out of GELU close to 0 (switched off for this token).</Cap>
      <p className="muted">Units of {op.name} that are near zero for every token of every sequence (h &lt; −3): {sim.datasetDead[op.block]?.length ? sim.datasetDead[op.block].map(j => j + 1).join(', ') : 'none'}.</p>
    </>}
  </>;
}
function GeluPlot({ k }: { k: number }) {
  const sim = useTf();
  const [ref, { w }] = useSize<HTMLDivElement>();
  const oc = vc(sim, k)?.ops[k], t = sim.focusT;
  const pts = oc?.mlp ? oc.mlp.hpre[t] : [], all = oc?.mlp ? oc.mlp.hpre.flat() : [];
  const zr = clamp(Math.max(3, ...all.map(v => Math.abs(v) * 1.1)), 3, 8);
  const H = 190, pad = 24, W = Math.max(260, w);
  const fx = (v: number) => pad + ((v + zr) / (2 * zr)) * (W - 2 * pad), fy = (v: number) => H - pad - ((v + 0.5) / (zr + 0.5)) * (H - 2 * pad);
  const xs = Array.from({ length: 161 }, (_, i) => -zr + (i / 160) * 2 * zr);
  const bins = 30, hist = new Array(bins).fill(0); all.forEach(v => { hist[clamp(Math.floor(((v + zr) / (2 * zr)) * bins), 0, bins - 1)]++; });
  const hm = Math.max(1, ...hist);
  return <div ref={ref}>
    <div className="eq"><Tex>{'\\mathrm{GELU}(x)=\\tfrac12x\\left(1+\\tanh\\!\\left(\\sqrt{2/\\pi}\\,(x+0.044715x^3)\\right)\\right)'}</Tex></div>
    <Cap>GELU is a smooth ReLU: large positive inputs pass through, large negative ones become almost 0, and near 0 it curves gently (so the gradient never jumps). Dots: token {t + 1}’s {sim.model.dff} hidden units; grey bars: all tokens.</Cap>
    <svg width={W} height={H} role="img" aria-label={`GELU curve with the operating points of token ${t + 1}`}>
      {hist.map((v, i) => <rect key={i} x={pad + (i * (W - 2 * pad)) / bins} y={H - pad - (v / hm) * 50} width={(W - 2 * pad) / bins - 1} height={(v / hm) * 50} fill="#334155" />)}
      <line x1={pad} x2={W - pad} y1={fy(0)} y2={fy(0)} stroke="#475569" /><line x1={fx(0)} x2={fx(0)} y1={pad / 2} y2={H - pad} stroke="#475569" />
      <path d={xs.map((v, i) => `${i ? 'L' : 'M'}${fx(v).toFixed(1)},${fy(gelu(v)).toFixed(1)}`).join('')} fill="none" stroke={C.fwd} strokeWidth={2} />
      {pts.map((v, i) => <circle key={i} cx={fx(v)} cy={fy(gelu(v))} r={3.2} fill={C.fwd} stroke="#fff" strokeWidth={0.7}><title>{`unit ${i + 1}: h = ${fmt(v, 3)}, GELU = ${fmt(gelu(v), 3)}, slope ${fmt(dgelu(v), 3)}`}</title></circle>)}
    </svg>
    {!oc && empty(sim, 'plot the operating points')}
  </div>;
}

// ---------------- Output
function OutView({ k }: { k: number }) {
  const sim = useTf();
  const c = vc(sim, k), oc = c?.ops[k], s = sim.sample, t = sim.focusT, n = s.mask.filter(Boolean).length;
  const F = c?.ops[k - 1]?.out;
  return <>
    <div className="eq"><Tex>{'z_t=\\mathrm{LN}_f(X_t)\\,E^\\top,\\qquad p_t=\\mathrm{softmax}(z_t),\\qquad L=-\\frac{1}{|\\text{mask}|}\\sum_{t\\in\\text{mask}}\\ln p_{t,y_t}'}</Tex></div>
    <Cap>Calculated with the same embedding matrix E as the input (tied unembedding): the dot product of the token’s final vector with every token’s embedding gives one score per possible next token; Softmax turns the scores into probabilities.</Cap>
    {!oc || !F ? empty(sim) : <>
      <div className="mrow">
        <Matrix name="z" data={col(oc.out[t])} caption={<Tex>{`z_{${t + 1}}`}</Tex>} decimals={3} /><span className="op">→ softmax →</span>
        <div className="pbars wide">{oc.p![t].map((p, i) => <div key={i} className={i === s.y[t] && s.mask[t] ? 'tgt' : ''}><span>{sim.vocab[i]}</span><i style={{ width: `${Math.max(2, p * 100)}%`, background: probBg(Math.max(p, 0.12)) }} /><em>{fmt(p, 4)}</em></div>)}</div>
      </div>
      <Cap>After reading tokens 1…{t + 1}, the model’s guess for token {t + 2}. The correct next token is {sim.vocab[s.y[t]]}{s.mask[t] ? '' : ' (not scored: too early to know the pattern)'}.</Cap>
      <table className="arch"><thead><tr><th>position</th><th>input</th><th>target</th><th>scored</th><th>p(target)</th><th>−ln p / {n}</th></tr></thead>
        <tbody>{s.x.map((x, u) => <tr key={u} className={u === t ? 'on' : ''} onClick={() => sim.setFocus(u)}><td>{u + 1}</td><td className="mono">{sim.vocab[x]}</td><td className="mono">{sim.vocab[s.y[u]]}</td><td>{s.mask[u] ? 'yes' : 'no'}</td><td className="mono">{fmt(oc.p![u][s.y[u]], 4)}</td><td className="mono">{s.mask[u] ? fmt(-Math.log(oc.p![u][s.y[u]]) / n, 4) : '—'}</td></tr>)}</tbody></table>
      <Cap>The sample loss is the sum of the last column: the mean −ln(probability of the right token) over the {n} scored positions.</Cap>
    </>}
  </>;
}
function SamplingView({ k }: { k: number }) {
  const sim = useTf();
  const oc = vc(sim, k)?.ops[k], t = sim.focusT, S = sim.sampling;
  const d = oc ? samplingDist(oc.out[t], S) : null;
  return <>
    <div className="eq"><Tex>{'p_i=\\mathrm{softmax}(z_i/\\tau)\\;\\to\\;\\text{keep top-}k\\text{ (or the top-}p\\text{ nucleus)}\\;\\to\\;\\text{renormalise and draw}'}</Tex></div>
    <Cap>To generate text, the model draws the next token from p. The temperature τ sharpens (τ &lt; 1) or flattens (τ &gt; 1) the distribution; top-k keeps only the k most likely tokens, top-p the smallest set that reaches probability p.</Cap>
    <div className="row" style={{ gap: 14, flexWrap: 'wrap', margin: '6px 0' }}>
      <label className="muted">τ <input type="range" min={0.1} max={2} step={0.05} value={S.temperature} disabled={S.greedy} onChange={e => sim.setSampling({ temperature: +e.target.value })} aria-valuetext={`temperature ${S.temperature}`} /> <span className="mono">{S.temperature.toFixed(2)}</span></label>
      <label className="muted"><input type="checkbox" checked={S.greedy} onChange={e => sim.setSampling({ greedy: e.target.checked })} /> Greedy (argmax)</label>
      <div className="seg" role="radiogroup" aria-label="Filter">{(['topk', 'topp'] as const).map(md => <button key={md} role="radio" aria-checked={S.mode === md} disabled={S.greedy} className={`btn mini ${S.mode === md ? 'on' : ''}`} onClick={() => sim.setSampling({ mode: md })}>{md === 'topk' ? 'Top-k' : 'Top-p'}</button>)}</div>
      {S.mode === 'topk' ? <label className="muted">k <input type="range" min={1} max={sim.model.V} step={1} value={Math.min(S.k, sim.model.V)} disabled={S.greedy} onChange={e => sim.setSampling({ k: +e.target.value })} /> <span className="mono">{Math.min(S.k, sim.model.V)}</span></label>
        : <label className="muted">p <input type="range" min={0.1} max={1} step={0.05} value={S.p} disabled={S.greedy} onChange={e => sim.setSampling({ p: +e.target.value })} /> <span className="mono">{S.p.toFixed(2)}</span></label>}
      <label className="muted">seed <input className="num" type="number" min={1} value={S.seed} onChange={e => sim.setSampling({ seed: Math.max(1, Math.floor(+e.target.value || 1)) })} /></label>
    </div>
    {!d ? empty(sim, 'get a distribution to sample from') : <>
      <div className="sampbars">{d.base.map((b, i) => <div key={i} className={d.kept[i] ? '' : 'cut'}>
        <span className="mono">{sim.vocab[i]}</span>
        <div className="track"><i className="base" style={{ width: `${b * 100}%` }} title={`τ = 1: ${fmt(b, 4)}`} /><i className="now" style={{ width: `${d.final[i] * 100}%`, background: d.kept[i] ? probBg(Math.max(d.final[i], 0.15)) : undefined }} title={`after τ and the filter: ${fmt(d.final[i], 4)}`} /></div>
        <em className="mono">{fmt(d.base[i], 3)} → {d.kept[i] ? fmt(d.final[i], 3) : 'cut'}</em></div>)}</div>
      <Cap>Outline: p at τ = 1. Filled: the distribution actually used. Greyed tokens were filtered out.</Cap>
      <div className="row" style={{ gap: 8 }}>
        <button className="btn" onClick={() => sim.sampleNext(t)}>{sim.sampled ? 'Resample' : 'Sample'} the next token after position {t + 1}</button>
        {sim.sampled && sim.sampled.t === t && <span>Drew <b className="mono" style={{ fontSize: 15 }}>{sim.vocab[sim.sampled.tok]}</b> (draw {sim.sampled.draw + 1}, seed {S.seed}).</span>}
      </div>
      <p className="muted">Sampling does not change the model or the training data. The GPT-2 Small Explorer (Phase 5b) uses the same controls on a real language model.</p>
    </>}
  </>;
}

// ---------------- Gradients (every op)
function GradView({ k }: { k: number }) {
  const sim = useTf();
  const op = sim.ops[k], g = vg(sim, k), c = vc(sim, k), m = sim.model, t = sim.focusT, eta = sim.learningRate, sc = sim.preset.scale.gradient;
  if (!g || !g.dOut[k] || !c) return emptyG(sim);
  const G = g.params, gb = op.block >= 0 ? G.blocks[op.block] : null, B = op.block >= 0 ? m.blocks[op.block] : null;
  const upd = (name: string, W: number[][], dW: number[][]) => <>
    <div className="note" style={{ marginTop: 10 }}>Update preview (η = {eta}): <Tex>{`${name}_{new}=${name}_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial ${name}}`}</Tex></div>
    <div className="scrollm"><div className="mrow"><Matrix name={`${name} grad`} data={dW} compact caption={<Tex>{`\\partial L/\\partial ${name}`}</Tex>} decimals={3} /><span className="op">→</span>
      <Matrix name={`${name} new`} data={W.map((r, i) => r.map((w, j) => w - eta * dW[i][j]))} compact caption={<Tex>{`${name}^{new}`}</Tex>} decimals={3} /></div></div></>;
  const dOut = <><div className="mrow" style={{ alignItems: 'flex-start' }}><TokMat M={g.dOut[k]} label={`∂L/∂(${op.name})`} scale={sc} maxW={300} /><span className="muted" style={{ fontSize: 12 }}>RMS = {fmt(rms2(g.dOut[k]), 4)}</span></div>
    <Cap>How much the loss changes with each number this op produced, for every token. Rows of unscored positions get gradient only through later tokens that attended to them.</Cap></>;
  let body: ReactNode = null;
  if (op.kind === 'embed') body = <>
    <div className="eq"><Tex>{'\\frac{\\partial L}{\\partial E[x_t]}\\mathrel{+}=\\frac{\\partial L}{\\partial X^{(0)}_t},\\qquad \\frac{\\partial L}{\\partial P[t]}\\mathrel{+}=\\frac{\\partial L}{\\partial X^{(0)}_t}'}</Tex></div>
    <Cap>A sparse scatter-add: each token’s gradient goes to its own row of E (and its position’s row of P). Rows of tokens that are not in this sequence get no gradient from the input side.</Cap>
    {upd('E', m.E, G.E)}
    <p className="muted">E also gets gradient from the output (tied unembedding), so every row can change.</p></>;
  else if (op.kind === 'ln1' || op.kind === 'ln2' || op.kind === 'lnf') {
    const p = op.kind === 'lnf' ? m.lnf : op.kind === 'ln1' ? B!.ln1 : B!.ln2, dp = op.kind === 'lnf' ? G.lnf : op.kind === 'ln1' ? gb!.ln1 : gb!.ln2;
    body = <>
      <div className="eq"><Tex>{'\\frac{\\partial L}{\\partial\\gamma}=\\sum_t \\delta_t\\odot\\hat x_t,\\quad \\frac{\\partial L}{\\partial\\beta}=\\sum_t\\delta_t,\\quad \\frac{\\partial L}{\\partial x}=\\frac{1}{\\sigma}\\left(\\hat\\delta-\\overline{\\hat\\delta}-\\hat x\\,\\overline{\\hat\\delta\\odot\\hat x}\\right),\\ \\hat\\delta=\\delta\\odot\\gamma'}</Tex></div>
      <Cap>γ and β collect the gradient of every token. The gradient to the input has its mean removed (and its part along x̂), because shifting or scaling the input does not change the normalised output.</Cap>
      <div className="scrollm"><div className="mrow"><Matrix name="dgamma" data={col(dp.g)} compact caption={<Tex>{'\\partial L/\\partial\\gamma'}</Tex>} decimals={3} /><Matrix name="dbeta" data={col(dp.b)} compact caption={<Tex>{'\\partial L/\\partial\\beta'}</Tex>} decimals={3} />
        <Matrix name="gamma new" data={col(p.g.map((v, j) => v - eta * dp.g[j]))} compact caption={<Tex>{'\\gamma^{new}'}</Tex>} decimals={3} /></div></div></>;
  } else if (op.kind === 'attn') {
    const a = g.attn[op.block], hd = Math.max(0, sim.head), T = sim.T, dS = a.dS[hd];
    body = <>
      <HeadPicker />
      <div className="eq"><Tex>{'dV=A^\\top dO,\\quad dA=dO\\,V^\\top,\\quad dS=A\\odot\\big(dA-\\mathrm{rowsum}(dA\\odot A)\\big),\\quad dQ=\\frac{dS\\,K}{\\sqrt{d_h}},\\quad dK=\\frac{dS^\\top Q}{\\sqrt{d_h}}'}</Tex></div>
      <Cap>The chain rule through the weighted sum, the Softmax and the dot products, per head. Masked (future) entries had A = 0, so their score gradient is exactly 0: the future gets no blame.</Cap>
      <TokMat M={dS} label={`dS (head ${hd + 1})`} scale={Math.max(1e-6, ...dS.flat().map(Math.abs))} cs={Math.max(30, Math.min(48, Math.floor(400 / T)))} decimals={3} mask={(i, j) => j > i} />
      {upd('W_O', B!.Wo, gb!.Wo)}</>;
  } else if (op.kind === 'add1' || op.kind === 'add2') body = <>
    <div className="eq"><Tex>{'\\frac{\\partial L}{\\partial\\,\\text{skip}}=\\frac{\\partial L}{\\partial\\,\\text{branch}}=\\frac{\\partial L}{\\partial\\,\\text{sum}}'}</Tex></div>
    <Cap>Addition copies the gradient to both inputs unchanged. The skip path is why gradients reach the embeddings without shrinking, even through many blocks.</Cap>
    <div className="mrow"><VecGrid v={g.dOut[k][t]} scale={sc} label={`dL/dsum token ${t + 1}`} cs={26} decimals={3} /><span className="op">→ skip and branch</span></div></>;
  else if (op.kind === 'mlp') { const mg = g.mlp[op.block]; body = <>
    <div className="eq"><Tex>{'\\frac{\\partial L}{\\partial a}=\\delta W_2^\\top,\\quad \\frac{\\partial L}{\\partial h}=\\frac{\\partial L}{\\partial a}\\odot\\mathrm{GELU}\'(h),\\quad \\frac{\\partial L}{\\partial W_1}=\\sum_t x_t^\\top\\frac{\\partial L}{\\partial h_t}'}</Tex></div>
    <Cap>Like a Dense layer (module D of the MLP family): back through W_2, then through GELU’s slope, then into W_1. Units switched off by GELU (slope ≈ 0) pass almost no gradient.</Cap>
    <div className="scrollm"><div className="mrow"><VecGrid v={mg.dhact[t]} scale={sc} label="dL/da" cs={20} decimals={2} /><span className="op">⊙ GELU′ =</span><VecGrid v={mg.dhpre[t]} scale={sc} label="dL/dh" cs={20} decimals={2} /></div></div>
    {upd('W_2', B!.W2.slice(0, 16), gb!.W2.slice(0, 16))}<p className="muted">(first 16 rows of W₂ shown)</p></>; }
  else if (op.kind === 'out') { const s = sim.sample, n = s.mask.filter(Boolean).length; body = <>
    <div className="eq"><Tex>{'\\frac{\\partial L}{\\partial z_t}=\\frac{p_t-\\mathbf{1}_{y_t}}{|\\text{mask}|}\\ (\\text{scored }t),\\qquad 0\\ (\\text{otherwise})'}</Tex></div>
    <Cap>Softmax with cross-entropy has the simplest gradient: the probabilities minus 1 at the correct token, divided by the {n} scored positions. Unscored positions start no gradient.</Cap>
    <div className="mrow"><VecGrid v={g.dOut[k][t]} scale={sc} label={`dL/dz token ${t + 1}`} cs={30} decimals={4} /><span className="muted">target {sim.vocab[s.y[t]]}{s.mask[t] ? '' : ' (not scored → all 0)'}</span></div></>; }
  else body = null;
  return <>{dOut}{body}</>;
}

// ---------------- Code
function npCode(sim: TfSim) {
  const m = sim.model, s = sim.sample;
  return `import json, numpy as np
# Save Export / Import as model.json first. ${m.blocks.length} block(s), d = ${m.d}, ${m.heads} heads, MLP ${m.d}->${m.dff}->${m.d}
m = json.load(open("model.json"))["model"]; A = lambda k, M=m: np.array(M[k])
x = ${JSON.stringify(s.x)}            # ${s.x.map(k => sim.vocab[k]).join(' ')}
T, d, H = len(x), ${m.d}, ${m.heads}; dh = d // H

def ln(X, p):                                   # LayerNorm (variance with 1/d)
    mu = X.mean(-1, keepdims=True); var = X.var(-1, keepdims=True)
    return np.array(p["g"]) * (X - mu) / np.sqrt(var + 1e-5) + np.array(p["b"])
gelu = lambda h: 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h**3)))

X = A("E")[x] + A("P")[:T]                      # Embedding: lookup + position
for B in m["blocks"]:
    a = ln(X, B["ln1"])                         # LayerNorm 1
    Q, K, V = (a @ np.array(B[w]) + np.array(B[b]) for w, b in (("Wq","bq"), ("Wk","bk"), ("Wv","bv")))
    O = np.zeros((T, d))
    for h in range(H):                          # Attention, one head at a time
        c = slice(h * dh, (h + 1) * dh)
        S = Q[:, c] @ K[:, c].T / np.sqrt(dh)
        S[np.triu_indices(T, 1)] = -np.inf      # causal mask: no looking ahead
        Aw = np.exp(S - S.max(1, keepdims=True)); Aw /= Aw.sum(1, keepdims=True)
        O[:, c] = Aw @ V[:, c]
    X = X + O @ np.array(B["Wo"]) + np.array(B["bo"])            # Add (+)
    a = ln(X, B["ln2"])                                           # LayerNorm 2
    X = X + gelu(a @ np.array(B["W1"]) + np.array(B["b1"])) @ np.array(B["W2"]) + np.array(B["b2"])  # MLP, Add (+)
z = ln(X, m["lnf"]) @ A("E").T                  # Final LayerNorm, tied unembedding
p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
print(p.argmax(1))                              # predicted next tokens`;
}
function CodeView() {
  const sim = useTf();
  const [lang, setLang] = useState<'torch' | 'numpy'>('numpy');
  const code = useMemo(() => lang === 'numpy' ? npCode(sim) : `${TF_SNIPPET_TORCH}\n\n# train it like this app does: one sequence per update, plain SGD\nmodel = TinyGPT(V=${sim.model.V}, d=${sim.model.d}, heads=${sim.model.heads}, dff=${sim.model.dff}, context=${sim.model.Tmax}, n_blocks=${sim.model.blocks.length}).double()\nopt = torch.optim.SGD(model.parameters(), lr=${sim.learningRate})\nx = torch.tensor(${JSON.stringify(sim.sample.x)}); y = torch.tensor(${JSON.stringify(sim.sample.y)})\nmask = torch.tensor(${JSON.stringify(sim.sample.mask)})\nloss = F.cross_entropy(model(x)[mask], y[mask])\nopt.zero_grad(); loss.backward(); opt.step()`, [sim, sim.version, lang]); // eslint-disable-line react-hooks/exhaustive-deps
  return <>
    <Cap>The same model in code. The NumPy version runs the forward pass op by op, exactly as the columns on the canvas; the PyTorch version defines the model and does one training step.</Cap>
    <div className="tabs"><div className="seg"><button className={`btn mini ${lang === 'numpy' ? 'on' : ''}`} onClick={() => setLang('numpy')}>NumPy (forward pass)</button><button className={`btn mini ${lang === 'torch' ? 'on' : ''}`} onClick={() => setLang('torch')}>PyTorch (model + one step)</button></div>
      <button className="btn mini" onClick={() => navigator.clipboard?.writeText(code)}>Copy</button></div>
    <pre className="code" dangerouslySetInnerHTML={{ __html: hl(code) }} />
  </>;
}

type Mod = { id: string; card: string; desc: string; title: string; b?: boolean; body: ReactNode };
export function TfMicro({ k, setK }: { k: number; setK: (k: number) => void }) {
  const sim = useTf();
  const ops = sim.ops, op = ops[k], n = ops.length;
  const [view, setView] = useState<Record<string, string>>({});
  const [all, setAll] = useState(false);
  const st = sim.state;
  const grad: Mod = { id: 'D', card: 'Gradients', desc: 'Backpropagation through this op', title: `D · GRADIENTS · ${op.name.toUpperCase()}`, b: true, body: <GradView k={k} /> };
  const code: Mod = { id: 'E', card: 'Code', desc: 'The model in NumPy and PyTorch', title: 'E · CODE VIEW', body: <CodeView /> };
  const mods: Mod[] = op.kind === 'embed' ? [
    { id: 'B', card: 'Embedding lookup', desc: 'Token row + position row', title: 'EMBEDDING · LOOKUP AND SUM', body: <EmbedView k={k} /> },
    { id: 'M', card: 'Embedding tables', desc: 'The learned matrices E and P', title: 'EMBEDDING · MATRICES E AND P', body: <EmbedMatrices /> }, grad, code]
    : op.kind === 'ln1' || op.kind === 'ln2' || op.kind === 'lnf' ? [{ id: 'B', card: 'LayerNorm math', desc: 'Mean, variance, γ and β', title: `${op.name.toUpperCase()} · MATH`, body: <LnView k={k} /> }, grad, code]
      : op.kind === 'attn' ? [
        { id: 'B', card: 'Attention pattern', desc: 'Scores, causal mask, Softmax', title: 'ATTENTION · SCORES AND WEIGHTS', body: <AttnPattern k={k} /> },
        { id: 'Q', card: 'Q, K, V', desc: 'Three projections, split into heads', title: 'ATTENTION · QKV PROJECTION', body: <QkvView k={k} /> },
        { id: 'O', card: 'Weighted sum', desc: 'A·V, concat, output projection', title: 'ATTENTION · WEIGHTED SUM AND OUTPUT', body: <MixView k={k} /> }, grad, code]
        : op.kind === 'add1' || op.kind === 'add2' ? [{ id: 'B', card: 'Residual add', desc: 'Skip + branch', title: 'RESIDUAL ADD', body: <AddView k={k} /> }, grad, code]
          : op.kind === 'mlp' ? [
            { id: 'B', card: 'MLP math', desc: `Expand ${sim.model.d} → ${sim.model.dff}, GELU, project back`, title: 'MLP SUB-LAYER · MATH', body: <MlpView k={k} /> },
            { id: 'A', card: 'GELU', desc: 'The activation and its operating points', title: 'A · ACTIVATION FUNCTION (GELU)', body: <GeluPlot k={k} /> }, grad, code]
            : [{ id: 'B', card: 'Output & loss', desc: 'Scores, probabilities, the loss', title: 'OUTPUT · LOGITS, SOFTMAX AND LOSS', b: true, body: <OutView k={k} /> },
              { id: 'S', card: 'Sampling', desc: 'Temperature, top-k, top-p', title: 'OUTPUT · SAMPLING THE NEXT TOKEN', body: <SamplingView k={k} /> }, grad, code];
  const cur = mods.find(m => m.id === view[op.kind]) ?? mods[0];
  useEffect(() => { if (st === 'BACKWARDED') setView(v => ({ ...v, [op.kind]: 'D' })); }, [st, op.kind]);
  return <div className="micro">
    <TfDock k={k} />
    <div className="deep" key={`d${k}`}>
      <div className="dhead">
        <h2>{op.name}</h2>
        <span className="sub"><Tex>{opSym(ops, k)}</Tex> · {op.block >= 0 ? `block ${op.block + 1} of ${sim.model.blocks.length} · ` : ''}token {sim.focusT + 1} ({sim.vocab[sim.sample.x[sim.focusT]]}) in focus</span>
        <span className={`state ${sim.state}`}>{sim.state}</span>
        <span style={{ flex: 1 }} />
        <button className="btn" disabled={k === 0} onClick={() => setK(k - 1)}>◀ {k > 0 ? ops[k - 1].name : ''}</button>
        <button className="btn" disabled={k === n - 1} onClick={() => setK(k + 1)}>{k < n - 1 ? ops[k + 1].name : ''} ▶</button>
      </div>
      <ViewPicker items={mods} value={cur.id} onPick={id => setView(v => ({ ...v, [op.kind]: id }))} all={all} setAll={setAll} />
      <div className={`mods ${all ? '' : 'focused'}`}>
        {(all ? mods : [cur]).map(m => <section key={m.id} data-mod={m.id} className="mod wide" role={all ? undefined : 'tabpanel'} aria-label={m.title}><h3 className={m.b ? 'b' : ''}>{m.title}</h3>{m.body}</section>)}
      </div>
    </div>
  </div>;
}
export { sub };
