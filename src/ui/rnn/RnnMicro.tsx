// RNN L1–L3 (§13.3): one timestep pinned in the Left Dock, a view picker (v3.7) and the cell math with captions.
import { vc, vg } from '../walk.ts';
import { DockX, useDockBlankClick } from '../DockClose.tsx';
import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { useRnn, Tex, Matrix, col, Cap, ViewPicker } from '../common.tsx';
import { useSize } from '../Macro.tsx';
import { hl } from '../Micro.tsx';
import { C, cellBg, clamp, fmt } from '../../notation.ts';
import { probBg, VecGrid } from '../cnn/tensor.tsx';
import { GATES, sigmoid } from '../../rnn/engine.ts';
import type { Affine, Gate, StepCache } from '../../rnn/engine.ts';
import type { RnnSim } from '../../rnn/sim.ts';
import { GradThroughTime } from './RnnParts.tsx';
import { sub } from './RnnMacro.tsx';

const tex4 = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
const par = (v: number) => v < 0 ? `(${tex4(v)})` : tex4(v);
const GATE_NAME: Record<Gate, string> = { f: 'forget gate', i: 'input gate', g: 'candidate', o: 'output gate' };
const GATE_DESC: Record<Gate, string> = { f: 'how much of the old cell state c to keep', i: 'how much of the new candidate to write', g: 'the new content that could be written (tanh)', o: 'how much of the cell state to show as h' };
const rmsv = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0) / Math.max(1, v.length));

// ---------------- Left Dock: timestep t, with ghosted x_t and h_{t-1} (a two-input op, §10.2)
function RnnDock({ t, j, setJ }: { t: number; j: number; setJ: (j: number) => void }) {
  const blankClose = useDockBlankClick();
  const sim = useRnn();
  const s = sim.sample, c = vc(sim, t), st = c?.steps[t], sc = sim.preset.scale, lstm = sim.cell === 'lstm';
  const hp = c ? (t === 0 ? c.h0 : c.steps[t - 1].h) : null;
  const cs = sim.model.H > 10 ? 22 : 30;
  return <aside className="dock cdock" onClick={blankClose} aria-label={`Pinned timestep ${t + 1}`}>
    <header><span>TIMESTEP {t + 1} OF {sim.T} · {lstm ? 'LSTM' : 'TANH'} CELL</span><span className="pin">📌 pinned<DockX /></span></header>
    <div className="dockbody">
      <div className="row" style={{ gap: 10, alignItems: 'flex-start' }}>
        <div className="ghost" title="ghosted input"><span className="tokchip">{sim.vocab[s.x[t]]}</span><span>ghost <Tex>{`x_{${t + 1}}`}</Tex></span></div>
        <div className="ghost" title="ghosted previous hidden state">{hp ? <VecGrid v={hp} scale={sc.activation} label={`h(${t})`} cs={14} /> : <div className="empty">·</div>}<span>ghost <Tex>{`h_{${t}}`}</Tex>{t === 0 ? ' = 0' : ''}</span></div>
      </div>
      <div className="dshape"><Tex>{`h_{${t + 1}}`}</Tex> <span className="shape">[{sim.model.H}]</span>{lstm && <> · <Tex>{`c_{${t + 1}}`}</Tex></>}</div>
      <div className="row" style={{ gap: 8, alignItems: 'flex-start' }}>
        {st ? <VecGrid v={st.h} scale={sc.activation} label={`h(${t + 1})`} cs={cs} mark={i => i === j ? 'hl' : ''} onCell={i => i !== null && setJ(i)} /> : <div className="empty">Press Forward</div>}
        {lstm && st?.c && <VecGrid v={st.c} scale={2} label={`c(${t + 1})`} cs={cs} mark={i => i === j ? 'hl' : ''} onCell={i => i !== null && setJ(i)} />}
      </div>
      <label className="muted tokedit">Change <Tex>{`x_{${t + 1}}`}</Tex> <select aria-label={`Token at timestep ${t + 1}`} value={s.x[t]} disabled={sim.playing || sim.state === 'DIVERGED'} onChange={e => sim.editToken(t, +e.target.value)}>
        {sim.vocab.map((v, k) => <option key={k} value={k}>{v}</option>)}</select></label>
      {st && <>
        <div className="dshape"><Tex>{`p_{${t + 1}}`}</Tex> · target <b style={{ color: s.mask[t] ? '#FCD9A0' : '#64748B' }}>{sim.classes[s.y[t]]}</b>{s.mask[t] ? '' : ' (not scored)'}</div>
        <div className="pbars">{st.p.map((p, k) => <div key={k} className={k === s.y[t] && s.mask[t] ? 'tgt' : ''}><span>{sim.classes[k]}</span><i style={{ width: `${Math.max(2, p * 100)}%`, background: probBg(Math.max(p, 0.12)) }} /><em>{fmt(p, 3)}</em></div>)}</div>
      </>}
    </div>
  </aside>;
}

// ---------------- B′ forward math
function ForwardMath({ t, j }: { t: number; j: number }) {
  const sim = useRnn();
  const m = sim.model, s = sim.sample, c = vc(sim, t), st = c?.steps[t], k = s.x[t], T1 = t + 1;
  const hp = c ? (t === 0 ? c.h0 : c.steps[t - 1].h) : null;
  const sum = (A: Affine, q: string) => {
    const terms = hp!.map((h, m2) => h === 0 ? null : `${par(A.Wh[j][m2])}(${tex4(h)})`).filter(Boolean) as string[];
    const shown = terms.length > 6 ? [...terms.slice(0, 5), `\\dots(${terms.length - 5}\\text{ more})`] : terms;
    return `z^{${q}}_{${T1},${j + 1}}=\\underbrace{${tex4(A.Wx[j][k])}}_{W_{xh}[${j + 1},${sim.vocab[k]}]}+${shown.length ? shown.join('+') : '0'}+${par(A.b[j])}`;
  };
  if (m.cell === 'rnn') {
    const gen = `z_t=W_{xh}x_t+W_{hh}h_{t-1}+b_h,\\qquad h_t=\\tanh(z_t),\\qquad p_t=\\mathrm{softmax}(W_{hy}h_t+b_y)`;
    return <>
      <div className="eq"><Tex>{gen}</Tex></div>
      <Cap>Calculated in three steps: mix the input token and the previous hidden state with weights, squash with tanh to get the new hidden state, then turn it into probabilities for the output.</Cap>
      {!st || !hp ? <div className="empty">Press <b>Forward</b> to substitute numbers.</div> : <>
        <p>Hidden unit <b>j = {j + 1}</b> at step <b>t = {T1}</b> (click a cell of <Tex>{`h_{${T1}}`}</Tex> in the dock to switch). The input token is <b>{sim.vocab[k]}</b>.</p>
        <div className="eq"><Tex>{`${sum(m.rnn!, '')}=${tex4(st.z[j])}`.replace('z^{}', 'z')}</Tex></div>
        <Cap>Because x_t is one-hot, W_xh x_t just picks column “{sim.vocab[k]}” of W_xh. Then each previous hidden value times its recurrent weight is added{hp.some(v => v === 0) ? ' (zeros left out)' : ''}, plus the bias.</Cap>
        <div className="eq"><Tex>{`h_{${T1},${j + 1}}=\\tanh(${tex4(st.z[j])})=\\mathbf{${tex4(st.h[j])}}`}</Tex></div>
        <Cap>tanh squashes z into (−1, 1). This number is passed to the next timestep as part of h_{T1}.</Cap>
      </>}
    </>;
  }
  const gen = `\\begin{aligned}f_t&=\\sigma(W_f[x_t;h_{t-1}]+b_f), & i_t&=\\sigma(W_i[\\cdot]+b_i), & g_t&=\\tanh(W_g[\\cdot]+b_g), & o_t&=\\sigma(W_o[\\cdot]+b_o)\\\\ c_t&=f_t\\odot c_{t-1}+i_t\\odot g_t, & h_t&=o_t\\odot\\tanh(c_t)\\end{aligned}`;
  const cp = c ? (t === 0 ? c.c0 : c.steps[t - 1].c!) : null;
  return <>
    <div className="eq"><Tex>{gen}</Tex></div>
    <Cap>Calculated by four small layers (gates) over the same input [x_t; h_t−1]. Three gates (σ, between 0 and 1) decide what to forget, what to write and what to show; g is the new content.</Cap>
    {!st || !cp || !hp ? <div className="empty">Press <b>Forward</b> to substitute numbers.</div> : <>
      <p>Hidden unit <b>j = {j + 1}</b> at step <b>t = {T1}</b>; input token <b>{sim.vocab[k]}</b>.</p>
      {GATES.map(q => <div key={q}>
        <div className="eq"><Tex>{`${q}_{${T1},${j + 1}}=${q === 'g' ? '\\tanh' : '\\sigma'}(${tex4(st.zg![q][j])})=\\mathbf{${tex4(st.gates![q][j])}}`}</Tex></div>
      </div>)}
      <Cap>Each gate is its own weighted sum (column “{sim.vocab[k]}” of its W_x, plus W_h · h_t−1, plus its bias), squashed by σ (gates) or tanh (candidate g).</Cap>
      <div className="eq"><Tex>{`c_{${T1},${j + 1}}=\\underbrace{${tex4(st.gates!.f[j])}}_{f}\\cdot\\underbrace{${tex4(cp[j])}}_{c_{${t}}}+\\underbrace{${tex4(st.gates!.i[j])}}_{i}\\cdot\\underbrace{${tex4(st.gates!.g[j])}}_{g}=\\mathbf{${tex4(st.c![j])}}`}</Tex></div>
      <Cap>New cell state = keep part of the old one (forget gate) + write part of the candidate (input gate). This sum is why memory can survive many steps.</Cap>
      <div className="eq"><Tex>{`h_{${T1},${j + 1}}=${tex4(st.gates!.o[j])}\\cdot\\tanh(${tex4(st.c![j])})=\\mathbf{${tex4(st.h[j])}}`}</Tex></div>
      <Cap>The output gate decides how much of the (squashed) cell state is shown as the hidden state h.</Cap>
    </>}
  </>;
}

// ---------------- C′ recurrent matrix multiplication
function MatrixView({ t, j, setJ }: { t: number; j: number; setJ: (j: number) => void }) {
  const sim = useRnn();
  const m = sim.model, s = sim.sample, c = vc(sim, t), st = c?.steps[t], k = s.x[t];
  const [gate, setGate] = useState<Gate>('f');
  const A = m.cell === 'rnn' ? m.rnn! : m.lstm![gate];
  const hp = c ? (t === 0 ? c.h0 : c.steps[t - 1].h) : null;
  const V = m.V, H = m.H;
  const cat = A.Wx.map((r, i) => [...r, ...A.Wh[i]]);
  const xin = [...Array.from({ length: V }, (_, v) => v === k ? 1 : 0), ...(hp ?? new Array(H).fill(0))];
  const z = m.cell === 'rnn' ? st?.z : st?.zg![gate];
  const a = m.cell === 'rnn' ? st?.h : st?.gates![gate];
  const big = V + H > 14;
  return <>
    {m.cell === 'lstm' && <div className="seg" style={{ marginBottom: 8 }}>{GATES.map(q => <button key={q} className={`btn mini ${gate === q ? 'on' : ''}`} aria-pressed={gate === q} onClick={() => setGate(q)}>{q} · {GATE_NAME[q]}</button>)}</div>}
    <div className="eq"><Tex>{m.cell === 'rnn' ? `z_t=\\begin{bmatrix}W_{xh}&W_{hh}\\end{bmatrix}\\begin{bmatrix}x_t\\\\h_{t-1}\\end{bmatrix}+b_h` : `z^{${gate}}_t=W_${gate}\\begin{bmatrix}x_t\\\\h_{t-1}\\end{bmatrix}+b_${gate}`}</Tex></div>
    <Cap>One recurrent step is the same matrix multiplication as a dense layer: the input is the token and the previous hidden state stacked into one vector. The one-hot x_t picks column “{sim.vocab[k]}” (outlined).</Cap>
    <div className={big ? 'scrollm' : ''}><div className="mrow">
      <Matrix name={m.cell === 'rnn' ? '[W_xh W_hh]' : `W_${gate}`} data={cat} compact={big} caption={<Tex>{m.cell === 'rnn' ? '[W_{xh}\\ W_{hh}]' : `W_${gate}`}</Tex>} dims={`${H}×${V + H}`}
        hl={(r, cc) => r === j && (cc === k || cc >= V)} hl2={(_, cc) => cc === k} onHover={h => h && setJ(h.r)} decimals={2} />
      <span className="op">·</span>
      <Matrix name="[x_t; h_t-1]" data={col(xin)} compact={big} caption={<Tex>{`[x_{${t + 1}};h_{${t}}]`}</Tex>} dims={`${V + H}×1`} hl={r => r === k} decimals={2} />
      <span className="op">+</span>
      <Matrix name="b" data={col(A.b)} compact={big} caption={<Tex>{m.cell === 'rnn' ? 'b_h' : `b_${gate}`}</Tex>} hl={r => r === j} decimals={2} />
      <span className="op">=</span>
      {z ? <Matrix name="z" data={col(z)} compact={big} caption={<Tex>{m.cell === 'rnn' ? `z_{${t + 1}}` : `z^{${gate}}_{${t + 1}}`}</Tex>} hl={r => r === j} onHover={h => h && setJ(h.r)} decimals={3} /> : <span className="empty">Forward</span>}
      {a && <><span className="op">→<Tex>{m.cell === 'rnn' || gate === 'g' ? '\\tanh' : '\\sigma'}</Tex>→</span>
        <Matrix name="a" data={col(a)} compact={big} caption={<Tex>{m.cell === 'rnn' ? `h_{${t + 1}}` : `${gate}_{${t + 1}}`}</Tex>} hl={r => r === j} decimals={3} /></>}
    </div></div>
    <p>Rows: one per hidden unit ({H}). Columns: {V} token columns (<Tex>{'W_{xh}'}</Tex>), then {H} recurrent columns (<Tex>{'W_{hh}'}</Tex>). Hover a row to follow unit j; the same matrix is reused at every one of the {sim.T} timesteps.</p>
  </>;
}

// ---------------- A activation plot
function ActPlot({ t }: { t: number }) {
  const sim = useRnn();
  const [ref, { w }] = useSize<HTMLDivElement>();
  const st = vc(sim, t)?.steps[t], lstm = sim.cell === 'lstm';
  const series: { name: string; f: (v: number) => number; pts: number[]; color: string }[] = lstm
    ? [{ name: 'σ (gates f, i, o)', f: sigmoid, pts: st ? [...st.zg!.f, ...st.zg!.i, ...st.zg!.o] : [], color: C.prob }, { name: 'tanh (candidate g)', f: Math.tanh, pts: st ? st.zg!.g : [], color: C.fwd }]
    : [{ name: 'tanh', f: Math.tanh, pts: st ? st.z : [], color: C.fwd }];
  const zr = clamp(Math.max(3, ...series.flatMap(s2 => s2.pts.map(v => Math.abs(v) * 1.15))), 3, 10);
  const H = 170, pad = 22, W = Math.max(240, w);
  const fx = (v: number) => pad + ((v + zr) / (2 * zr)) * (W - 2 * pad), fy = (v: number) => H - pad - ((v + 1.1) / 2.2) * (H - 2 * pad);
  const xs = Array.from({ length: 121 }, (_, i) => -zr + (i / 120) * 2 * zr);
  return <div ref={ref}>
    <Cap>{lstm ? 'The gates use σ (0 = closed, 1 = open); the candidate uses tanh. Dots are this step’s values for every hidden unit.' : 'tanh squashes every z into (−1, 1). Dots are this step’s hidden units; dots on the flat ends are saturated and pass almost no gradient back.'}</Cap>
    <div className="row" style={{ gap: 12, marginBottom: 4 }}>{series.map(s2 => <span key={s2.name} className="legend"><i style={{ background: s2.color }} /> {s2.name}</span>)}</div>
    <svg width={W} height={H} role="img" aria-label={`Activation functions with the operating points at timestep ${t + 1}`}>
      <line x1={pad} x2={W - pad} y1={fy(0)} y2={fy(0)} stroke="#334155" /><line x1={fx(0)} x2={fx(0)} y1={pad / 2} y2={H - pad} stroke="#334155" />
      {series.map(s2 => <g key={s2.name}><path d={xs.map((v, i) => `${i ? 'L' : 'M'}${fx(v).toFixed(1)},${fy(s2.f(v)).toFixed(1)}`).join('')} fill="none" stroke={s2.color} strokeWidth={2} />
        {s2.pts.map((v, i) => <circle key={i} cx={fx(v)} cy={fy(s2.f(v))} r={3.5} fill={s2.color} stroke="#fff" strokeWidth={0.8} />)}</g>)}
    </svg>
    {!st && <p>Press <b>Forward</b> to plot the operating points.</p>}
    <p>Saturated units (|tanh′(z)| &lt; 0.01 at every step for every sequence): {sim.datasetSaturated.some(Boolean) ? sim.datasetSaturated.map((v, i) => v ? i + 1 : null).filter(Boolean).join(', ') : 'none'}. There is no Dead badge for tanh.</p>
  </div>;
}

// ---------------- L2 LSTM gate view
function GateView({ t }: { t: number }) {
  const sim = useRnn();
  const c = vc(sim, t), st = c?.steps[t];
  if (!st || !c) return <div className="empty">Press <b>Forward</b> to open the gates.</div>;
  const cp = t === 0 ? c.c0 : c.steps[t - 1].c!;
  const lab = (v: number) => v < 0.1 ? '≈ closed' : v > 0.9 ? '≈ open' : '';
  return <>
    <Cap>Each gate is a number between 0 and 1 for every hidden unit: near 0 the gate is closed, near 1 it is open. The cell update keeps f × the old memory and writes i × the candidate.</Cap>
    <div className="gates">{GATES.map(q => <div key={q} className="gate">
      <h4>{q} · {GATE_NAME[q]}</h4><div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>{GATE_DESC[q]}</div>
      {st.gates![q].map((v, j) => <div key={j} className="gbar"><span>{j + 1}</span><i style={{ width: `${q === 'g' ? Math.abs(v) * 50 : v * 100}%`, marginLeft: q === 'g' && v < 0 ? `${50 - Math.abs(v) * 50}%` : q === 'g' ? '50%' : 0, background: q === 'g' ? (v >= 0 ? C.pos : C.neg) : probBg(Math.max(v, 0.08)) }} /><em>{fmt(v, 2)}</em><b>{q === 'g' ? '' : lab(v)}</b></div>)}
    </div>)}</div>
    <h4 style={{ margin: '12px 0 4px', fontSize: 12, color: 'var(--fwd)' }}>Cell update at t = {t + 1}</h4>
    <div className="mrow">
      <Matrix name="c_t-1" data={col(cp)} caption={<Tex>{`c_{${t}}`}</Tex>} decimals={2} /><span className="op">⊙</span>
      <Matrix name="f" data={col(st.gates!.f)} caption={<Tex>{'f_t'}</Tex>} decimals={2} /><span className="op">+</span>
      <Matrix name="i" data={col(st.gates!.i)} caption={<Tex>{'i_t'}</Tex>} decimals={2} /><span className="op">⊙</span>
      <Matrix name="g" data={col(st.gates!.g)} caption={<Tex>{'g_t'}</Tex>} decimals={2} /><span className="op">=</span>
      <Matrix name="c_t" data={col(st.c!)} caption={<Tex>{`c_{${t + 1}}`}</Tex>} decimals={2} />
    </div>
    <Cap>Old memory scaled by the forget gate, plus the candidate scaled by the input gate. When f stays near 1 across steps, c carries information forward almost unchanged.</Cap>
  </>;
}

// ---------------- Output & loss at step t
function OutputLoss({ t }: { t: number }) {
  const sim = useRnn();
  const m = sim.model, s = sim.sample, st = vc(sim, t)?.steps[t], n = s.mask.filter(Boolean).length;
  const y = s.y[t];
  return <>
    <div className="eq"><Tex>{`p_t=\\mathrm{softmax}(W_{hy}h_t+b_y),\\qquad L=-\\frac{1}{|\\text{mask}|}\\sum_{t\\in\\text{mask}}\\ln p_{t,y_t}`}</Tex></div>
    <Cap>Calculated by a Dense layer on h_t (one score per token), then Softmax turns the scores into probabilities. The loss averages −ln(probability of the correct token) over the {n} scored steps.</Cap>
    {!st ? <div className="empty">Press <b>Forward</b>.</div> : <>
      <div className="mrow">
        <Matrix name="logits" data={col(st.logits)} caption={<Tex>{`W_{hy}h_{${t + 1}}+b_y`}</Tex>} decimals={3} /><span className="op">→ softmax →</span>
        <div className="pbars wide">{st.p.map((p, k) => <div key={k} className={k === y && s.mask[t] ? 'tgt' : ''}><span>{sim.classes[k]}</span><i style={{ width: `${Math.max(2, p * 100)}%`, background: probBg(Math.max(p, 0.12)) }} /><em>{fmt(p, 4)}</em></div>)}</div>
      </div>
      {s.mask[t] ? <><div className="eq"><Tex>{`y_{${t + 1}}=\\text{${sim.classes[y]}}:\\quad -\\tfrac{1}{${n}}\\ln p_{${t + 1},y}=-\\tfrac{1}{${n}}\\ln ${tex4(st.p[y])}=\\mathbf{${tex4(-Math.log(st.p[y]) / n)}}`}</Tex></div>
        <Cap>This step’s share of the sample loss. Its gradient at the scores is (p − 1 for the correct token, p for the others) / {n}.</Cap></>
        : <p>Step {t + 1} is <b>not scored</b> ({sim.preset.task === 'next_token' ? 'the cycle cannot be known yet after so few tokens' : 'only the last step is scored in this task'}), so it adds nothing to the loss.</p>}
      <p className="muted">{m.K} output classes · <Tex>{'W_{hy}'}</Tex> is shared by every timestep too.</p>
    </>}
  </>;
}

// ---------------- D′ gradients (BPTT)
function BpttView({ t, j }: { t: number; j: number }) {
  const sim = useRnn();
  const m = sim.model, g = vg(sim, t), c = vc(sim, t), lstm = m.cell === 'lstm', eta = sim.learningRate, T = sim.T;
  const [gate, setGate] = useState<Gate>('f');
  if (!g || !c) return <>
    <div className="empty">{sim.state === 'LOSS_COMPUTED' ? <>Press <b>Backward</b> to run backpropagation through time.</> : <>Run <b>Forward → Loss → Backward</b> to see the gradients through time.</>}</div>
    <div style={{ height: 150, marginTop: 10 }}><GradThroughTime /></div>
  </>;
  const A = lstm ? m.lstm![gate] : m.rnn!, dA = lstm ? g.lstm![gate] : g.rnn!;
  const dzAt = (u: number): number[] | undefined => lstm ? g.dzg![u]?.[gate] : g.dz[u];
  const hPrev = (u: number) => u === 0 ? c.h0 : c.steps[u - 1].h;
  // during a step-by-step backward pass the earlier timesteps are not computed yet: their contribution is empty
  const contrib = (u: number) => dzAt(u)?.map(d => hPrev(u).map(h => d * h)) ?? Array.from({ length: m.H }, () => new Array<number>(m.H).fill(0));
  const sc = Math.max(1e-9, ...Array.from({ length: T }, (_, u) => Math.max(...contrib(u).flat().map(Math.abs))));
  return <>
    {lstm && <div className="seg" style={{ marginBottom: 8 }}>{GATES.map(q => <button key={q} className={`btn mini ${gate === q ? 'on' : ''}`} aria-pressed={gate === q} onClick={() => setGate(q)}>{q} · {GATE_NAME[q]}</button>)}</div>}
    <div className="stage"><span>1</span><div>
      <div className="eq"><Tex>{`\\delta^h_t=W_{hy}^\\top\\delta^y_t+${lstm ? '\\sum_{q}W_{h,q}^\\top\\delta^{z,q}_{t+1}' : 'W_{hh}^\\top\\delta^z_{t+1}'}`}</Tex></div>
      <Cap>How the loss changes with h_t: what this step’s own output sends back, plus what the next timestep sends back through the recurrent weights. At t = {T} nothing comes from the future.</Cap>
      <div className="mrow"><VecGrid v={g.dh[t]} scale={sim.preset.scale.gradient} label={`dL/dh(${t + 1})`} cs={30} decimals={3} mark={i => i === j ? 'hl' : ''} /><span className="muted" style={{ fontSize: 12 }}>RMS(<Tex>{`\\delta^h_{${t + 1}}`}</Tex>) = {fmt(rmsv(g.dh[t]), 4)}{g.dy[t].some(v => v !== 0) ? '' : ' · no direct output gradient (step not scored)'}</span></div>
    </div></div>
    <div className="stage"><span>2</span><div>
      {lstm ? <>
        <div className="eq"><Tex>{`\\delta^c_t=\\delta^c_{t+1}\\odot f_{t+1}+\\delta^h_t\\odot o_t\\odot(1-\\tanh^2 c_t)`}</Tex></div>
        <Cap>The cell state gets gradient from the next step multiplied only by the forget gate f: when f ≈ 1 the gradient passes almost unchanged, so early steps still learn.</Cap>
        <div className="mrow"><VecGrid v={g.dc![t]} scale={sim.preset.scale.gradient} label={`dL/dc(${t + 1})`} cs={30} decimals={3} /><VecGrid v={dzAt(t)!} scale={sim.preset.scale.gradient} label={`delta ${gate}`} cs={30} decimals={3} /><span className="muted" style={{ fontSize: 12 }}><Tex>{`\\delta^{c}_{${t + 1}}`}</Tex> and <Tex>{`\\delta^{z,${gate}}_{${t + 1}}`}</Tex></span></div>
        <Cap>The {GATE_NAME[gate]}’s pre-activation gradient follows from δc by the chain rule (σ′ = σ(1 − σ) for gates, 1 − g² for the candidate).</Cap>
      </> : <>
        <div className="eq"><Tex>{`\\delta^z_t=\\delta^h_t\\odot(1-h_t^2)`}</Tex></div>
        <Cap>Through tanh: the gradient is multiplied by tanh’s slope (1 − h²). Repeating this and W_hh at every step backwards is what makes early gradients vanish.</Cap>
        <div className="mrow"><VecGrid v={g.dz[t]} scale={sim.preset.scale.gradient} label={`delta z(${t + 1})`} cs={30} decimals={3} mark={i => i === j ? 'hl' : ''} /></div>
      </>}
    </div></div>
    <div className="stage"><span>3</span><div>
      <div className="eq"><Tex>{`\\frac{\\partial L}{\\partial W_{${lstm ? `h,${gate}` : 'hh'}}}=\\sum_{t=1}^{${T}}\\delta^{z${lstm ? `,${gate}` : ''}}_t\\,h_{t-1}^\\top`}</Tex></div>
      <Cap>The weights are shared, so their gradient is the sum of one small contribution from every timestep. Each thumbnail below is one step’s contribution; they add up to the total.</Cap>
      <div className="contribs">{Array.from({ length: T }, (_, u) => <div key={u} className={u === t ? 'on' : ''} title={`t = ${u + 1}`}>
        <div className="mini" style={{ gridTemplateColumns: `repeat(${m.H}, 1fr)` }}>{contrib(u).flat().map((v, i) => <i key={i} style={{ background: cellBg(v, sc) }} />)}</div><span>t={u + 1}</span></div>)}
        <b className="op">=</b>
        <div className="on total"><div className="mini" style={{ gridTemplateColumns: `repeat(${m.H}, 1fr)` }}>{dA.Wh.flat().map((v, i) => <i key={i} style={{ background: cellBg(v, sc) }} />)}</div><span>total</span></div>
      </div>
      <p>Early contributions fade when the gradient vanishes through time. Also: <Tex>{`\\partial L/\\partial W_{x${lstm ? `,${gate}` : 'h'}}`}</Tex> gets <Tex>{'\\delta^z_t'}</Tex> in the column of the token seen at t, and <Tex>{`\\partial L/\\partial W_{hy}=\\sum_t\\delta^y_t h_t^\\top`}</Tex>.</p>
    </div></div>
    <div style={{ height: 150, margin: '6px 0' }}><GradThroughTime /></div>
    {g.clipScale < 1 && <div className="note">Gradient clipping: the global gradient norm was above {sim.gradClip}, so every gradient was scaled by {fmt(g.clipScale, 4)} before the update.</div>}
    <div className="note" style={{ marginTop: 10 }}>Update preview (η = {eta}): <Tex>{`W_{new}=W_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial W}`}</Tex></div>
    <Cap>New value = old value − learning rate × gradient, for every shared weight at once.</Cap>
    <div className="scrollm"><div className="mrow">
      <Matrix name="W old" data={A.Wh} compact caption={<Tex>{`W_{${lstm ? `h,${gate}` : 'hh'}}^{old}`}</Tex>} decimals={3} /><span className="op">→</span>
      <Matrix name="W new" data={A.Wh.map((r, i) => r.map((w, q) => w - eta * dA.Wh[i][q]))} compact caption={<Tex>{`W_{${lstm ? `h,${gate}` : 'hh'}}^{new}`}</Tex>} decimals={3} />
    </div></div>
  </>;
}

// ---------------- E′ code
function codeFor(sim: RnnSim, lang: 'torch' | 'numpy') {
  const m = sim.model, s = sim.sample, arr = (v: unknown): string => Array.isArray(v) ? `[${v.map(arr).join(', ')}]` : String(+(v as number).toFixed(4));
  const head = `# ${m.cell === 'lstm' ? 'LSTM' : 'vanilla RNN'}: vocab ${m.V}, hidden ${m.H}, ${m.K} classes, T = ${s.x.length}\n# sequence: ${s.x.map(k => sim.vocab[k]).join(' ')}   scored targets: ${s.y.map((y, t) => s.mask[t] ? sim.classes[y] : '·').join(' ')}`;
  const toks = `x = ${arr(s.x)}\ny = ${arr(s.y)}\nmask = ${arr(s.mask.map(b => b ? 1 : 0))}`;
  if (lang === 'torch') {
    if (m.cell === 'rnn') return `import torch, torch.nn as nn, torch.nn.functional as F\ntorch.set_default_dtype(torch.float64)\n${head}\n${toks}\nrnn = nn.RNN(${m.V}, ${m.H}, nonlinearity="tanh", batch_first=True)\nhead = nn.Linear(${m.H}, ${m.K})\nwith torch.no_grad():\n    rnn.weight_ih_l0.copy_(torch.tensor(${arr(m.rnn!.Wx)}))   # W_xh\n    rnn.weight_hh_l0.copy_(torch.tensor(${arr(m.rnn!.Wh)}))   # W_hh\n    rnn.bias_ih_l0.copy_(torch.tensor(${arr(m.rnn!.b)})); rnn.bias_hh_l0.zero_()  # b_h\n    head.weight.copy_(torch.tensor(${arr(m.Why)})); head.bias.copy_(torch.tensor(${arr(m.by)}))\nxs = F.one_hot(torch.tensor(x), ${m.V}).double().unsqueeze(0)  # [1, T, V]\nh, _ = rnn(xs)                      # h_1..h_T, with h_0 = 0\nlogits = head(h)[0]                 # [T, K]\nidx = [t for t in range(len(x)) if mask[t]]\nloss = F.cross_entropy(logits[idx], torch.tensor([y[t] for t in idx]))\nloss.backward()                     # full BPTT\nprint(loss.item(), rnn.weight_hh_l0.grad)`;
    const order = ['i', 'f', 'g', 'o'] as const;
    return `import torch, torch.nn as nn, torch.nn.functional as F\ntorch.set_default_dtype(torch.float64)\n${head}\n${toks}\nlstm = nn.LSTM(${m.V}, ${m.H}, batch_first=True)\nhead = nn.Linear(${m.H}, ${m.K})\n# PyTorch stacks the gates in the order (i, f, g, o); our single bias maps to bias_ih (bias_hh = 0)\nW = {${order.map(q => `"${q}": (torch.tensor(${arr(m.lstm![q].Wx)}), torch.tensor(${arr(m.lstm![q].Wh)}), torch.tensor(${arr(m.lstm![q].b)}))`).join(',\n     ')}}\nwith torch.no_grad():\n    lstm.weight_ih_l0.copy_(torch.cat([W[q][0] for q in "ifgo"]))\n    lstm.weight_hh_l0.copy_(torch.cat([W[q][1] for q in "ifgo"]))\n    lstm.bias_ih_l0.copy_(torch.cat([W[q][2] for q in "ifgo"])); lstm.bias_hh_l0.zero_()\n    head.weight.copy_(torch.tensor(${arr(m.Why)})); head.bias.copy_(torch.tensor(${arr(m.by)}))\nxs = F.one_hot(torch.tensor(x), ${m.V}).double().unsqueeze(0)\nh, _ = lstm(xs)\nlogits = head(h)[0]\nidx = [t for t in range(len(x)) if mask[t]]\nloss = F.cross_entropy(logits[idx], torch.tensor([y[t] for t in idx]))\nloss.backward()\nprint(loss.item())`;
  }
  if (m.cell === 'rnn') return `import numpy as np\n${head}\n${toks}\nWxh = np.array(${arr(m.rnn!.Wx)})\nWhh = np.array(${arr(m.rnn!.Wh)})\nbh = np.array(${arr(m.rnn!.b)})\nWhy = np.array(${arr(m.Why)}); by = np.array(${arr(m.by)})\nT, H = len(x), ${m.H}\nh = [np.zeros(H)]; p = []\nfor t in range(T):                       # forward: the same weights at every step\n    z = Wxh[:, x[t]] + Whh @ h[-1] + bh  # one-hot x_t picks a column of W_xh\n    h.append(np.tanh(z))\n    s = Why @ h[-1] + by; e = np.exp(s - s.max()); p.append(e / e.sum())\nn = sum(mask)\nloss = -sum(np.log(p[t][y[t]]) for t in range(T) if mask[t]) / n\n# backward through time (full BPTT)\ndWxh, dWhh, dbh = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(bh)\ndWhy, dby = np.zeros_like(Why), np.zeros_like(by)\ndh_next = np.zeros(H)\nfor t in reversed(range(T)):\n    dy = (p[t] - np.eye(${m.K})[y[t]]) / n if mask[t] else np.zeros(${m.K})\n    dWhy += np.outer(dy, h[t + 1]); dby += dy\n    dh = Why.T @ dy + dh_next             # delta^h_t\n    dz = dh * (1 - h[t + 1] ** 2)         # through tanh\n    dWxh[:, x[t]] += dz; dWhh += np.outer(dz, h[t]); dbh += dz\n    dh_next = Whh.T @ dz                  # sent to step t-1\neta = ${sim.learningRate}\nWhh -= eta * dWhh   # ... and the same for every parameter`;
  return `import numpy as np\n${head}\n${toks}\nsig = lambda v: 1 / (1 + np.exp(-v))\nW = {${GATES.map(q => `"${q}": (np.array(${arr(m.lstm![q].Wx)}), np.array(${arr(m.lstm![q].Wh)}), np.array(${arr(m.lstm![q].b)}))`).join(',\n     ')}}\nWhy = np.array(${arr(m.Why)}); by = np.array(${arr(m.by)})\nH = ${m.H}; h, c = np.zeros(H), np.zeros(H)\nfor t in range(len(x)):\n    a = {q: W[q][0][:, x[t]] + W[q][1] @ h + W[q][2] for q in W}\n    f, i, g, o = sig(a["f"]), sig(a["i"]), np.tanh(a["g"]), sig(a["o"])\n    c = f * c + i * g          # keep part of the old memory, write part of the candidate\n    h = o * np.tanh(c)\n    s = Why @ h + by\nprint(np.exp(s - s.max()) / np.exp(s - s.max()).sum())   # p at the last step`;
}
function CodeView() {
  const sim = useRnn();
  const [lang, setLang] = useState<'torch' | 'numpy'>('torch');
  const code = useMemo(() => codeFor(sim, lang), [sim, sim.version, lang]); // eslint-disable-line react-hooks/exhaustive-deps
  return <>
    <Cap>The same model in code, with the current weights and sequence. PyTorch runs BPTT for you with loss.backward(); the NumPy version writes the loop out.</Cap>
    <div className="tabs"><div className="seg"><button className={`btn mini ${lang === 'torch' ? 'on' : ''}`} onClick={() => setLang('torch')}>PyTorch ({sim.cell === 'lstm' ? 'nn.LSTM' : 'nn.RNN'})</button><button className={`btn mini ${lang === 'numpy' ? 'on' : ''}`} onClick={() => setLang('numpy')}>NumPy ({sim.cell === 'lstm' ? 'forward loop' : 'loop + explicit BPTT'})</button></div>
      <button className="btn mini" onClick={() => navigator.clipboard?.writeText(code)}>Copy</button></div>
    <pre className="code" dangerouslySetInnerHTML={{ __html: hl(code) }} />
  </>;
}

type Mod = { id: string; card: string; desc: string; title: string; b?: boolean; body: ReactNode };
export function RnnMicro({ t, setT }: { t: number; setT: (t: number) => void }) {
  const sim = useRnn();
  const [j, setJ] = useState(0);
  const [view, setView] = useState('B');
  const [all, setAll] = useState(false);
  const T = sim.T, lstm = sim.cell === 'lstm';
  useEffect(() => { if (j >= sim.model.H) setJ(0); }, [j, sim.model.H]);
  const st = sim.state;
  useEffect(() => { if (st === 'BACKWARDED') { setView('D'); document.querySelector('.deep')?.scrollTo({ top: 0 }); } }, [st]);
  const mods: Mod[] = [
    { id: 'B', card: 'Forward math', desc: lstm ? 'How the gates, c_t and h_t are calculated' : 'How h_t is calculated from x_t and h_t−1', title: `B′ · FORWARD MATH · UNIT j = ${j + 1}, STEP t = ${t + 1}`, body: <ForwardMath t={t} j={j} /> },
    { id: 'C', card: 'Matrix view', desc: 'The step as one matrix multiplication', title: 'C′ · RECURRENT MATRIX MULTIPLICATION', body: <MatrixView t={t} j={j} setJ={setJ} /> },
    ...(lstm ? [{ id: 'G', card: 'LSTM gates', desc: 'Forget, input, candidate, output and the cell update', title: 'L2 · LSTM GATE VIEW', body: <GateView t={t} /> }] : []),
    { id: 'A', card: 'Activation', desc: lstm ? 'σ for the gates, tanh for the candidate' : 'How tanh squashes each value', title: 'A · ACTIVATION FUNCTION', body: <ActPlot t={t} /> },
    { id: 'L', card: 'Output & loss', desc: 'p_t, the target y_t and this step’s loss', title: `OUTPUT & LOSS AT t = ${t + 1}`, b: true, body: <OutputLoss t={t} /> },
    { id: 'D', card: 'Gradients (BPTT)', desc: 'Backpropagation through time', title: 'D′ · GRADIENTS · BACKPROPAGATION THROUGH TIME', b: true, body: <BpttView t={t} j={j} /> },
    { id: 'E', card: 'Code', desc: `The same model in PyTorch and NumPy`, title: 'E′ · CODE VIEW', body: <CodeView /> },
  ];
  const cur = mods.find(m => m.id === view) ?? mods[0];
  return <div className="micro">
    <RnnDock t={t} j={j} setJ={setJ} />
    <div className="deep" key={`d${lstm}`}>
      <div className="dhead">
        <h2>Timestep {t + 1} · {lstm ? 'LSTM cell' : 'tanh cell'}</h2>
        <span className="sub">input <Tex>{`x_{${t + 1}}`}</Tex> = <b>{sim.vocab[sim.sample.x[t]]}</b> · <Tex>{`h_{${t}}\\to h_{${t + 1}}`}</Tex> · {sim.paramCount} shared params</span>
        <span className={`state ${sim.state}`}>{sim.state}</span>
        <span style={{ flex: 1 }} />
        <button className="btn" disabled={t === 0} onClick={() => setT(t - 1)}>◀ t = {Math.max(1, t)}</button>
        <button className="btn" disabled={t === T - 1} onClick={() => setT(t + 1)}>t = {Math.min(T, t + 2)} ▶</button>
      </div>
      <ViewPicker items={mods} value={cur.id} onPick={setView} all={all} setAll={setAll} />
      <div className={`mods ${all ? '' : 'focused'}`}>
        {(all ? mods : [cur]).map(m => <section key={m.id} data-mod={m.id} className="mod wide" role={all ? undefined : 'tabpanel'} aria-label={m.title}><h3 className={m.b ? 'b' : ''}>{m.title}</h3>{m.body}</section>)}
      </div>
    </div>
  </div>;
}
export { sub };
