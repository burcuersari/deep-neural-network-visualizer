// CNN L1–L3: op deep-dive with the pinned op in the Left Dock (§12.3, §10).
import { vc, vg } from '../walk.ts';
import { DockX, useDockBlankClick } from '../DockClose.tsx';
import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { useCnn, Tex, Matrix, col, actLabel, actTex, Cap, ViewPicker } from '../common.tsx';
import { act, dact } from '../../engine.ts';
import { padOf, im2col, opParams, is3 } from '../../cnn/engine.ts';
import type { ConvOp, DenseOp, PoolOp, Map3, CnnOp } from '../../cnn/engine.ts';
import { C, clamp, fmt } from '../../notation.ts';
import { useSize } from '../Macro.tsx';
import { hl } from '../Micro.tsx';
import { MapGrid, VecGrid, Shape, probBg } from './tensor.tsx';
import type { Mark } from './tensor.tsx';
import { opTitle, opSym } from './CnnMacro.tsx';
import { DigitPad } from './DigitPad.tsx';
import type { CnnSim } from '../../cnn/sim.ts';

const f4 = (v: number) => fmt(v, 4);
const tex4 = (v: number) => { const s = fmt(v, 4); return s.includes('e') ? s.replace(/e([-+]?\d+)/, (_m, e) => `\\times10^{${+e}}`) : s; };
const par = (v: number) => v < 0 ? `(${tex4(v)})` : tex4(v);
export interface Sel { f: number; r: number; c: number; i: number }

// ---------------- Left Dock: the pinned op's output, with the previous op ghosted
function CnnDock({ k, sel, setSel, fromX }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void; fromX: number }) {
  const blankClose = useDockBlankClick();
  const sim = useCnn();
  const [ref, { h }] = useSize<HTMLDivElement>();
  const op = sim.ops[k], sh = sim.shapes[k], c = vc(sim, k), sc = sim.preset.scale;
  const v = k === 0 ? sim.sample.x : c?.a[k];
  const prevV = k === 0 ? null : k === 1 ? sim.sample.x : c?.a[k - 1];
  const prevSh = k > 0 ? sim.shapes[k - 1] : null;
  const head = op.kind === 'input' ? 'INPUT' : op.kind === 'conv2d' ? `${op.name.toUpperCase()} · ${op.filters} FILTERS · ${actLabel[op.activation]}` : opTitle(op).toUpperCase();
  let body: ReactNode = null;
  if (sh.length === 3) {
    const [Cn, H, W] = sh;
    const cs = clamp(Math.floor(Math.min(150 / W, (h - 90) / (Cn * (H + 1.6)))), 3, 30);
    body = <div className="dockmaps">{Array.from({ length: Cn }, (_, f) => <div key={f} className={sel.f === f ? 'on' : ''}>
      {v ? <MapGrid m={(v as Map3)[f]} scale={k === 0 ? 1 : sc.activation} cs={cs} label={`${k === 0 ? 'a(0)' : `a(${k})`} ${op.kind === 'input' ? 'channel' : 'filter'} ${f + 1}`}
        mark={(r, cc) => sel.f === f && sel.r === r && sel.c === cc && k > 0 ? 'hl' : ''} onCell={rc => rc && setSel({ f, r: rc[0], c: rc[1] })}
        caption={<><Tex>{k === 0 ? 'a^{(0)}' : `a^{(${k})}_{${f + 1}}`}</Tex> · {op.kind === 'input' ? `channel ${f + 1}` : `filter ${f + 1}`}{op.kind === 'conv2d' && sim.datasetDead[k]?.[f] ? <b style={{ color: 'var(--bwd2)' }}> · DEAD</b> : null}</>} />
        : <div className="empty" style={{ width: cs * W, height: cs * H }}>·</div>}
    </div>)}</div>;
  } else {
    const vec = v as number[] | undefined;
    const isOut = op.kind === 'dense' && op.softmax;
    body = <div className="dockmaps" style={{ flexDirection: 'row', alignItems: 'flex-start', gap: 8 }}>
      {vec ? <VecGrid v={vec} scale={op.kind === 'dense' ? sc.logit : sc.activation} label={isOut ? `z(${k})` : `a(${k})`} cs={sh[0] > 16 ? 26 : 40} mark={i => i === sel.i ? 'hl' : ''} onCell={i => i !== null && setSel({ i })} /> : <div className="empty">·</div>}
      {isOut && c && <div className="tcard"><VecGrid v={c.p} prob scale={1} label="p" cs={40} mark={i => i === sel.i ? 'hl' : ''} onCell={i => i !== null && setSel({ i })} /><div className="cap"><Tex>{'p'}</Tex></div></div>}
      {isOut && <div className="classes">{sim.classes.map((cl, i) => <div key={i} style={{ height: 41, color: i === sim.sample.y ? '#FCD9A0' : undefined }}>{cl}</div>)}</div>}
    </div>;
  }
  return <aside className="dock cdock" onClick={blankClose} style={{ ['--from' as string]: `${fromX}px` }} aria-label={`Pinned ${opTitle(op)}`}>
    <header><span>{head}</span><span className="pin">📌 pinned<DockX /></span></header>
    <div ref={ref} className="dockbody">
      {prevSh && prevV && <div className="ghost" title="ghosted predecessor">
        {prevSh.length === 3 ? <MapGrid m={(prevV as Map3)[Math.min(sel.f, prevSh[0] - 1)] ?? (prevV as Map3)[0]} scale={k === 1 ? 1 : sim.preset.scale.activation} cs={clamp(Math.floor(70 / prevSh[2]), 3, 9)} numbers={false} label="ghost" />
          : <VecGrid v={prevV as number[]} scale={sim.preset.scale.activation} label="ghost" cs={10} />}
        <span>ghost <Tex>{`a^{(${k - 1})}`}</Tex></span>
      </div>}
      <div className="dshape"><Tex>{opSym(op, k)}</Tex> <Shape shape={sh} /></div>
      {body}
    </div>
  </aside>;
}

// ---------------- Input op
function InputMod() {
  const sim = useCnn();
  const off = sim.playing || sim.state === 'DIVERGED';
  const x = sim.sample.x;
  if (!sim.trainable) return <div className="mods">
    <section className="mod"><h3>DRAW A DIGIT</h3><DigitPad /></section>
    <section className="mod"><h3>INPUT <Tex>{'a^{(0)}'}</Tex> · 8 × 8 AFTER PREPROCESSING</h3>
      <MapGrid m={x[0]} scale={1} cs={34} label="a(0)" onClickCell={off ? undefined : (r, c) => sim.editPixel(r, c, x[0][r][c] > 0.5 ? 0 : 1)} caption={<><Tex>{'a^{(0)}'}</Tex> <Shape shape={[1, 8, 8]} role="activation" /></>} />
      <p>Your drawing is cropped to its bounding box, scaled to fit a 32 × 32 box (centred), and each 4 × 4 block becomes one pixel: the share of its 16 cells that are inked. That is how the training images were made, so values are in [0, 1]. Click a pixel to toggle it.</p>
    </section>
    <section className="mod wide"><h3>EXAMPLE GALLERY · HELD-OUT DIGITS</h3>
      <div className="gallery">{sim.samples.map((s, i) => <button key={i} className={`gthumb ${!sim.drawn && i === sim.activeSampleIndex ? 'on' : ''}`} onClick={() => sim.switchSample(i)} aria-label={`Example ${i + 1}, a handwritten ${s.y}`}>
        <MapGrid m={s.x[0]} scale={1} cs={6} numbers={false} label={`example ${i + 1}`} /><span>{s.y}</span></button>)}</div>
      <p>{sim.preset.note} Images: UCI “Optical Recognition of Handwritten Digits” (E. Alpaydin, C. Kaynak, 1998), CC BY 4.0.</p>
    </section>
  </div>;
  return <div className="mods">
    <section className="mod"><h3>INPUT IMAGE <Tex>{'a^{(0)}'}</Tex></h3>
      <MapGrid m={x[0]} scale={1} cs={40} label="a(0)" onClickCell={off ? undefined : (r, c) => sim.editPixel(r, c, x[0][r][c] > 0.5 ? 0 : 1)}
        caption={<><Tex>{'a^{(0)}'}</Tex> <Shape shape={sim.shapes[0]} role="activation" /></>} />
      <p>Click a pixel (or focus it and press Enter) to toggle it between 0 and 1. Editing switches to a custom dataset and runs a fresh forward pass.</p>
    </section>
    <section className="mod"><h3 className="b">CLASS LABEL <Tex>{'y'}</Tex></h3>
      <div className="row">{sim.classes.map((cl, i) => <button key={i} className={`btn ${sim.sample.y === i ? 'on' : ''}`} disabled={off} onClick={() => sim.setLabel(i)}>{i} · {cl}</button>)}</div>
      <p>The label is a class index. It lives on the Loss node, where <Tex>{'L=-\\ln p_y'}</Tex>, never on an output cell.</p>
      <span className="row" style={{ gap: 6 }}><span className="muted" style={{ fontSize: 12 }}>Sample</span>
        <button className="btn mini" disabled={off} onClick={() => sim.switchSample(sim.activeSampleIndex - 1)} aria-label="Previous sample">‹</button>
        <span className="mono">{sim.activeSampleIndex + 1} / {sim.N}</span>
        <button className="btn mini" disabled={off} onClick={() => sim.switchSample(sim.activeSampleIndex + 1)} aria-label="Next sample">›</button></span>
    </section>
    <section className="mod wide"><h3>DATASET · {sim.datasetName.toUpperCase()} {sim.customData && <span className="state">custom</span>}</h3>
      <div className="gallery">{sim.samples.map((s, i) => <button key={i} className={`gthumb ${i === sim.activeSampleIndex ? 'on' : ''}`} disabled={off} onClick={() => sim.switchSample(i)} aria-label={`Sample ${i + 1}: ${sim.classes[s.y]}`}>
        <MapGrid m={s.x[0]} scale={1} cs={7} numbers={false} label={`sample ${i + 1}`} /><span>{s.y}</span></button>)}</div>
      <p>Class 0 = {sim.classes[0]}, class 1 = {sim.classes[1]}. One update per image (batch size 1); one epoch = all {sim.N} images.</p>
    </section>
  </div>;
}

// ---------------- Conv: B′ forward math for one output pixel
function ConvMath({ k, sel }: { k: number; sel: Sel }) {
  const sim = useCnn();
  const op = sim.ops[k] as ConvOp, c = vc(sim, k);
  const x = (k === 1 ? sim.sample.x : c?.a[k - 1]) as Map3 | undefined;
  const P = padOf(op), S = op.stride, K = op.k, f = sel.f, r = sel.r, cc = sel.c;
  const gen = `z^{(${k})}_{f,r,c}=b^{(${k})}_f+\\sum_{k=1}^{${op.inC}}\\sum_{u=0}^{${K - 1}}\\sum_{v=0}^{${K - 1}}W^{(${k})}_{f,k,u,v}\\,a^{(${k - 1})}_{k,\\,r${S > 1 ? `\\cdot${S}` : ''}+u${P ? `-${P}` : ''},\\,c${S > 1 ? `\\cdot${S}` : ''}+v${P ? `-${P}` : ''}},\\qquad a^{(${k})}=${actTex[op.activation]}(z^{(${k})})`;
  const capGen = <Cap>Calculated by the {K} × {K} filter: lay it on a {K} × {K} patch of the input, multiply each pixel by the weight on top of it, add the {op.inC * K * K} products and the bias, then apply {actLabel[op.activation]}.</Cap>;
  if (!x || !c) return <><div className="eq"><Tex>{gen}</Tex></div>{capGen}<div className="empty">Press <b>Forward</b> to substitute numbers.</div></>;
  const terms: string[] = []; let zeros = 0, total = 0;
  for (let ch = 0; ch < op.inC; ch++) for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) {
    const rr = r * S + u - P, c2 = cc * S + v - P; total++;
    const a = rr < 0 || c2 < 0 || rr >= x[0].length || c2 >= x[0][0].length ? 0 : x[ch][rr][c2];
    if (a === 0) { zeros++; continue; }
    terms.push(`${par(op.W[f][ch][u][v])}(${tex4(a)})`);
  }
  const z = (c.z[k] as Map3)[f][r][cc], a = (c.a[k] as Map3)[f][r][cc];
  const shown = terms.length > 12 ? [...terms.slice(0, 12), `\\dots\\ (${terms.length - 12}\\text{ more})`] : terms;
  return <>
    <div className="eq"><Tex>{gen}</Tex></div>
    {capGen}
    <p>Pixel <b>(f = {f + 1}, r = {r + 1}, c = {cc + 1})</b>: hover any output pixel to switch.</p>
    <div className="eq"><Tex>{`z^{(${k})}_{${f + 1},${r + 1},${cc + 1}}=${par(op.b[f])}${shown.length ? '+' + shown.join('+') : ''}=${tex4(z)}`}</Tex></div>
    <Cap>The numbers for this pixel: weight × input pixel for every place in the window (zeros left out), plus the bias.</Cap>
    <div className="eq"><Tex>{`\\to a^{(${k})}_{${f + 1},${r + 1},${cc + 1}}=${actTex[op.activation]}(${tex4(z)})=\\mathbf{${tex4(a)}}`}</Tex></div>
    <Cap>{actLabel[op.activation]} turns z into the pixel’s output a{op.activation === 'relu' ? ' (negative values become 0)' : ''}.</Cap>
    <p>Only non-zero taps are expanded; {zeros} of the {total} taps read 0{P ? ' (zero-padded taps read 0)' : ''}. “Convolution” here is cross-correlation: the kernel is not flipped, as in PyTorch's nn.Conv2d.</p>
  </>;
}

// ---------------- Conv: C′ sliding window (and im2col)
function SlidingWindow({ k, sel, setSel, unrolled }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void; unrolled: boolean }) {
  const sim = useCnn();
  const op = sim.ops[k] as ConvOp, c = vc(sim, k), sc = sim.preset.scale;
  const x = (k === 1 ? sim.sample.x : c?.a[k - 1]) as Map3 | undefined;
  const [ch, setCh] = useState(0);
  const [hovIn, setHovIn] = useState<[number, number] | null>(null);
  const [anim, setAnim] = useState(false);
  const P = padOf(op), S = op.stride, K = op.k, f = sel.f;
  const zf = (c?.z[k] as Map3 | undefined)?.[f];
  const Ho = sim.shapes[k][1], Wo = sim.shapes[k][2];
  useEffect(() => {
    if (!anim) return;
    let i = sel.r * Wo + sel.c;
    const t = setInterval(() => { i = (i + 1) % (Ho * Wo); setSel({ r: Math.floor(i / Wo), c: i % Wo }); if (i === Ho * Wo - 1) setAnim(false); }, 420);
    return () => clearInterval(t);
  }, [anim]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!x) return <div className="empty">Press <b>Forward</b> to slide the window over <Tex>{`a^{(${k - 1})}`}</Tex>.</div>;
  const inRF = (rr: number, cc: number) => rr >= sel.r * S - P && rr < sel.r * S - P + K && cc >= sel.c * S - P && cc < sel.c * S - P + K;
  const reads = (orow: number, ocol: number, rr: number, cc: number) => rr >= orow * S - P && rr < orow * S - P + K && cc >= ocol * S - P && cc < ocol * S - P + K;
  const csIn = x[0].length > 8 ? 20 : 34;
  if (unrolled) {
    const cols = im2col(op, x);
    const Wm = Array.from({ length: op.inC * K * K }, (_, j) => op.W.map(Wf => Wf.flat(2)[j]));
    const Z = cols.map((_, i) => op.W.map((_, ff) => (c!.z[k] as Map3)[ff][Math.floor(i / Wo)][i % Wo]));
    const row = sel.r * Wo + sel.c;
    const big = cols.length > 20;
    return <>
      <div className="eq"><Tex>{`\\underbrace{X_{\\text{col}}}_{${cols.length}\\times${op.inC * K * K}}\\ \\underbrace{W_{\\text{mat}}}_{${op.inC * K * K}\\times${op.filters}}+b^\\top=Z\\ (${Ho * Wo}\\times${op.filters}),\\quad Z_{(r,c),f}=z^{(${k})}_{f,r,c}`}</Tex></div>
      <Cap>Calculated as one matrix multiplication: each row of X is one {K} × {K} window laid out as a list of {op.inC * K * K} numbers, each column of W is one filter.</Cap>
      <div className={big ? 'scrollm' : ''}><div className="mrow">
        <Matrix name="im2col patches" data={cols} compact hl={(r) => r === row} onHover={h => h && setSel({ r: Math.floor(h.r / Wo), c: h.r % Wo })} caption={<Tex>{'X_{\\text{col}}'}</Tex>} dims={`${cols.length}×${op.inC * K * K}`} decimals={2} />
        <span className="op">·</span>
        <Matrix name="kernel matrix" data={Wm} compact hl={(_, cc) => cc === f} caption={<Tex>{`W_{\\text{mat}}`}</Tex>} dims={`${op.inC * K * K}×${op.filters}`} decimals={2} />
        <span className="op">+</span>
        <Matrix name="bias" data={[op.b]} compact caption={<Tex>{'b^\\top'}</Tex>} decimals={2} />
        <span className="op">=</span>
        <Matrix name="Z" data={Z} compact hl={(r, cc) => r === row && cc === f} onHover={h => h && setSel({ r: Math.floor(h.r / Wo), c: h.r % Wo, f: h.c })} caption={<Tex>{'Z'}</Tex>} dims={`${Ho * Wo}×${op.filters}`} decimals={2} />
      </div></div>
      <p>Each row of <Tex>{'X_{\\text{col}}'}</Tex> is one receptive field, unrolled channel by channel and row by row. Hover a row to see the same pixel in the grid view: convolution is one matrix multiplication.</p>
    </>;
  }
  return <>
    <Cap>The {K} × {K} filter slides over the input {S === 1 ? 'one pixel' : `${S} pixels`} at a time. Each stop gives one output pixel: weight × pixel for the {K * K} pixels under it, added up, plus the bias.</Cap>
    {op.inC > 1 && <div className="row" style={{ marginBottom: 6 }}><span className="muted" style={{ fontSize: 12 }}>Input channel</span>
      {Array.from({ length: op.inC }, (_, i) => <button key={i} className={`btn mini ${ch === i ? 'on' : ''}`} onClick={() => setCh(i)}>{i + 1}</button>)}</div>}
    <div className="mrow" style={{ alignItems: 'center' }}>
      <MapGrid m={x[ch]} scale={k === 1 ? 1 : sc.activation} cs={csIn} pad={P} label={`a(${k - 1}) channel ${ch + 1}`}
        mark={(rr, cc) => hovIn && hovIn[0] === rr && hovIn[1] === cc ? 'hl' : inRF(rr, cc) ? 'rf' : ''} onCell={setHovIn}
        caption={<><Tex>{`a^{(${k - 1})}${op.inC > 1 ? `_{${ch + 1}}` : ''}`}</Tex> · receptive field{P ? ', padding hatched' : ''}</>} />
      <span className="op">⋆</span>
      <MapGrid m={op.W[f][ch]} scale={sc.weight} cs={40} label={`W(${k}) filter ${f + 1}`} caption={<><Tex>{`W^{(${k})}_{${f + 1}${op.inC > 1 ? `,${ch + 1}` : ''}}`}</Tex> <span className="mono dim">[{K}×{K}]</span></>} />
      <span className="op">=</span>
      {zf && <MapGrid m={zf} scale={sc.activation} cs={csIn} label={`z(${k}) filter ${f + 1}`}
        mark={(rr, cc) => rr === sel.r && cc === sel.c ? 'hl' : hovIn && reads(rr, cc, hovIn[0], hovIn[1]) ? 'hl2' : ''}
        onCell={rc => rc && setSel({ r: rc[0], c: rc[1] })} caption={<><Tex>{`z^{(${k})}_{${f + 1}}`}</Tex> <span className="mono dim">[{Ho}×{Wo}]</span></>} />}
    </div>
    <div className="row" style={{ marginTop: 8 }}>
      <button className="btn mini" onClick={() => setAnim(!anim)}>{anim ? '❚❚ Stop' : '▶ Animate stride'}</button>
      <span className="muted" style={{ fontSize: 12 }}>stride {S}, padding {op.padding} (P = {P}), output size ⌊({x[0].length} + 2·{P} − {K}) / {S}⌋ + 1 = {Ho}</span>
    </div>
    {op.inC > 1 && zf && <p>Per-channel subtotals for this pixel: {Array.from({ length: op.inC }, (_, i) => {
      let s = 0; for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) { const rr = sel.r * S + u - P, cc = sel.c * S + v - P; if (rr >= 0 && cc >= 0 && rr < x[0].length && cc < x[0][0].length) s += op.W[f][i][u][v] * x[i][rr][cc]; }
      return `channel ${i + 1}: ${fmt(s, 4)}`; }).join(' · ')} · bias {fmt(op.b[f], 4)}</p>}
    <p>Hover an output pixel to move the window; hover an input pixel to light up every output pixel that reads it.</p>
  </>;
}

// ---------------- Conv: kernel & feature-map gallery
function Gallery({ k, sel, setSel }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void }) {
  const sim = useCnn();
  const op = sim.ops[k] as ConvOp, c = vc(sim, k), sc = sim.preset.scale;
  return <><Cap>Each card is one filter: its {op.k} × {op.k} weights (what it looks for), then its feature map before and after {actLabel[op.activation]} (where it found it). Click a card to select that filter.</Cap><div className="galrow">{op.W.map((Wf, f) => <button key={f} className={`gcard ${sel.f === f ? 'on' : ''}`} onClick={() => setSel({ f })} aria-pressed={sel.f === f} aria-label={`Select filter ${f + 1}`}>
    <div className="row" style={{ gap: 6, alignItems: 'flex-start' }}>
      {Wf.slice(0, 3).map((kc, ch) => <MapGrid key={ch} m={kc} scale={sc.weight} cs={op.inC > 1 ? 22 : 34} numbers={op.inC === 1} label={`W(${k}) filter ${f + 1} channel ${ch + 1}`} />)}
      {Wf.length > 3 && <span className="muted">+{Wf.length - 3}</span>}
      {c && <MapGrid m={(c.z[k] as Map3)[f]} scale={sc.activation} cs={clamp(Math.floor(90 / sim.shapes[k][2]), 4, 22)} numbers={false} label={`z(${k}) filter ${f + 1}`} />}
      {c && <MapGrid m={(c.a[k] as Map3)[f]} scale={sc.activation} cs={clamp(Math.floor(90 / sim.shapes[k][2]), 4, 22)} numbers={false} label={`a(${k}) filter ${f + 1}`} />}
    </div>
    <span className="cap"><Tex>{`W^{(${k})}_{${f + 1}}`}</Tex>{c && <> · <Tex>{`z^{(${k})}_{${f + 1}}`}</Tex> · <Tex>{`a^{(${k})}_{${f + 1}}`}</Tex></>} · b = {fmt(op.b[f], 3)}{sim.datasetDead[k]?.[f] && <b style={{ color: 'var(--bwd2)' }}> · DEAD filter</b>}</span>
  </button>)}</div></>;
}

// ---------------- Conv: D′ gradients
function ConvGrad({ k, sel }: { k: number; sel: Sel }) {
  const sim = useCnn();
  const op = sim.ops[k] as ConvOp, g = vg(sim, k), c = vc(sim, k), sc = sim.preset.scale, eta = sim.learningRate;
  const [tap, setTap] = useState<[number, number] | null>(null);
  const [hovIn, setHovIn] = useState<[number, number] | null>(null);
  const f = sel.f, P = padOf(op), S = op.stride, K = op.k;
  const lu = sim.lastUpdate[k];
  if (!g || !c) return <>
    <div className="empty">{sim.state === 'LOSS_COMPUTED' ? <>Press <b>Backward</b> to compute this layer's gradients.</> : sim.state === 'PLAYING' ? 'Gradients are applied every step while playing; Pause to inspect.' : <>Run <b>Forward → Loss → Backward</b> to see <Tex>{`\\partial L/\\partial W^{(${k})}`}</Tex>.</>}</div>
    {lu && <div className="note" style={{ marginTop: 10 }}>Retained last update: step #{lu.stepCount}, sample {lu.sampleIndex + 1}, η = {lu.learningRate}.
      <div className="mrow" style={{ marginTop: 6 }}>{(lu.dW as number[][][][]).map((dWf, ff) => <MapGrid key={ff} m={dWf[0].map(r => r.map(v => -lu.learningRate * v))} scale={sc.gradient} cs={44} decimals={3} label={`ΔW filter ${ff + 1}`} caption={<Tex>{`\\Delta W^{(${k})}_{${ff + 1}}`}</Tex>} />)}</div></div>}
  </>;
  const da = g.da[k] as Map3, dl = g.delta[k] as Map3, z = c.z[k] as Map3, dW = g.dW[k] as number[][][][];
  const x = (k === 1 ? sim.sample.x : c.a[k - 1]) as Map3;
  const dx = g.da[k - 1] as Map3 | null;
  const cs = sim.shapes[k][2] > 8 ? 18 : 40;
  const touchesTap = (r: number, cc: number) => !!tap && sim.shapes[k][1] > 0 && true && r * S + tap[0] - P >= 0 && cc * S + tap[1] - P >= 0 && r * S + tap[0] - P < x[0].length && cc * S + tap[1] - P < x[0][0].length;
  const inputOfTap = (rr: number, cc: number): Mark => { if (!tap) return ''; for (let r = 0; r < dl[f].length; r++) for (let c2 = 0; c2 < dl[f][0].length; c2++) if (r * S + tap[0] - P === rr && c2 * S + tap[1] - P === cc) return 'rf'; return ''; };
  const readsIn = (r: number, cc: number) => !!hovIn && hovIn[0] >= r * S - P && hovIn[0] < r * S - P + K && hovIn[1] >= cc * S - P && hovIn[1] < cc * S - P + K;
  return <>
    <div className="stage"><span>1</span><div>
      <div className="eq"><Tex>{`\\delta^{(${k})}_{${f + 1}}=\\frac{\\partial L}{\\partial a^{(${k})}_{${f + 1}}}\\odot ${actTex[op.activation]}'(z^{(${k})}_{${f + 1}})`}</Tex></div>
      <Cap>How much each output pixel should change: the gradient from the next layer times the slope of {actLabel[op.activation]}.</Cap>
      <div className="mrow">
        <MapGrid m={da[f]} scale={sc.gradient} cs={cs} decimals={3} label={`dL/da(${k}) filter ${f + 1}`} caption={<Tex>{`\\partial L/\\partial a^{(${k})}_{${f + 1}}`}</Tex>} />
        <span className="op">⊙</span>
        <MapGrid m={z[f].map(r => r.map(v => dact(op.activation, v)))} scale={1} cs={cs} label={`σ'(z) filter ${f + 1}`} caption={<Tex>{`${actTex[op.activation]}'(z)`}</Tex>} />
        <span className="op">=</span>
        <MapGrid m={dl[f]} scale={sc.gradient} cs={cs} decimals={3} label={`delta(${k}) filter ${f + 1}`} mark={(r, cc) => touchesTap(r, cc) ? 'hl2' : readsIn(r, cc) ? 'hl' : ''} caption={<Tex>{`\\delta^{(${k})}_{${f + 1}}`}</Tex>} />
      </div></div></div>
    <div className="stage"><span>2</span><div>
      <div className="eq"><Tex>{`\\frac{\\partial L}{\\partial W^{(${k})}_{f,k,u,v}}=\\sum_{r,c}\\delta^{(${k})}_{f,r,c}\\,a^{(${k - 1})}_{k,\\,r${S > 1 ? `\\cdot${S}` : ''}+u${P ? `-${P}` : ''},\\,c${S > 1 ? `\\cdot${S}` : ''}+v${P ? `-${P}` : ''}},\\qquad \\frac{\\partial L}{\\partial b^{(${k})}_f}=\\sum_{r,c}\\delta^{(${k})}_{f,r,c}`}</Tex></div>
      <Cap>Each filter weight’s gradient: δ × the input pixel that weight touched, added up over every position of the {K} × {K} window.</Cap>
      <div className="mrow" onMouseLeave={() => setTap(null)}>
        {dW[f].slice(0, 3).map((m, ch) => <MapGrid key={ch} m={m} scale={sc.gradient} cs={48} decimals={3} label={`dL/dW(${k}) filter ${f + 1} channel ${ch + 1}`} mark={(u, v) => tap && tap[0] === u && tap[1] === v ? 'hl' : ''} onCell={setTap}
          caption={<Tex>{`\\partial L/\\partial W^{(${k})}_{${f + 1}${op.inC > 1 ? `,${ch + 1}` : ''}}`}</Tex>} />)}
        <MapGrid m={[[g.db[k]![f]]]} scale={sc.gradient} cs={56} decimals={4} label={`dL/db(${k}) filter ${f + 1}`} caption={<Tex>{`\\partial L/\\partial b^{(${k})}_{${f + 1}}`}</Tex>} />
        <MapGrid m={x[0]} scale={k === 1 ? 1 : sc.activation} cs={x[0].length > 8 ? 12 : 22} numbers={false} pad={P} label={`a(${k - 1}) channel 1`} mark={inputOfTap} caption={<>input pixels this tap reads</>} />
      </div>
      <p>Hover a kernel-gradient cell <Tex>{'(u,v)'}</Tex>: the input pixels it multiplies are outlined, and every <Tex>{'\\delta'}</Tex> it is correlated with is marked.</p></div></div>
    {dx && <div className="stage"><span>3</span><div>
      <div className="eq"><Tex>{`\\frac{\\partial L}{\\partial a^{(${k - 1})}_{k,i,j}}=\\sum_{f,r,c:\\ \\text{window}(r,c)\\ni(i,j)}\\delta^{(${k})}_{f,r,c}\\,W^{(${k})}_{f,k,\\,i-r${S > 1 ? `\\cdot${S}` : ''}${P ? `+${P}` : ''},\\,j-c${S > 1 ? `\\cdot${S}` : ''}${P ? `+${P}` : ''}}`}</Tex></div>
      <Cap>Sent back to the previous layer: each input pixel collects δ × weight from every window that covered it.</Cap>
      <div className="mrow">
        <MapGrid m={dx[0]} scale={sc.gradient} cs={x[0].length > 8 ? 18 : 40} decimals={3} label={`dL/da(${k - 1}) channel 1`} mark={(r, cc) => hovIn && hovIn[0] === r && hovIn[1] === cc ? 'hl' : ''} onCell={setHovIn}
          caption={<Tex>{`\\partial L/\\partial a^{(${k - 1})}`}</Tex>} />
      </div>
      <p>Scatter view: hover an input pixel to highlight the <Tex>{'\\delta'}</Tex> cells (stage 1) whose windows touched it. This equals a full convolution of <Tex>{'\\delta'}</Tex> with the 180°-rotated kernel.{k === 1 ? ' The input has no weights, so this gradient is not used for an update.' : ''}</p></div></div>}
    <div className="note" style={{ marginTop: 10 }}>Update preview (η = {eta}): <Tex>{`W_{new}=W_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial W}`}</Tex></div>
    <Cap>New value = old value − learning rate × gradient: a small step that lowers the loss.</Cap>
    <div className="mrow">
      <MapGrid m={op.W[f][0]} scale={sc.weight} cs={44} decimals={3} label="W old" caption={<Tex>{`W^{(${k})}_{${f + 1},old}`}</Tex>} /><span className="op">→</span>
      <MapGrid m={op.W[f][0].map((r, u) => r.map((w, v) => w - eta * dW[f][0][u][v]))} scale={sc.weight} cs={44} decimals={3} label="W new" caption={<Tex>{`W^{(${k})}_{${f + 1},new}`}</Tex>} />
      <span className="mono" style={{ fontSize: 12 }}>b: {fmt(op.b[f], 4)} → {fmt(op.b[f] - eta * g.db[k]![f], 4)}</span>
    </div>
  </>;
}

// ---------------- Activation plot for conv filters / hidden dense
function ActMod({ k, sel }: { k: number; sel: Sel }) {
  const sim = useCnn();
  const op = sim.ops[k] as ConvOp | DenseOp;
  const [ref, { w }] = useSize<HTMLDivElement>();
  const zv = vc(sim, k)?.z[k];
  const pts = zv ? (is3(zv) ? (zv as Map3)[sel.f].flat() : zv as number[]) : [];
  const zr = clamp(Math.max(3, ...pts.map(v => Math.abs(v) * 1.15)), 3, 12);
  const H = 160, pad = 22, W = Math.max(220, w);
  const fx = (v: number) => pad + ((v + zr) / (2 * zr)) * (W - 2 * pad);
  const xs = Array.from({ length: 121 }, (_, i) => -zr + (i / 120) * 2 * zr);
  const fv = xs.map(v => act(op.activation, v)), dv = xs.map(v => dact(op.activation, v));
  const lo = Math.min(-0.2, ...fv, ...dv), hi = Math.max(1.1, ...fv, ...dv);
  const fy = (v: number) => H - pad - ((clamp(v, lo, hi) - lo) / (hi - lo)) * (H - 2 * pad);
  const path = (arr: number[]) => arr.map((v, i) => `${i ? 'L' : 'M'}${fx(xs[i]).toFixed(1)},${fy(v).toFixed(1)}`).join('');
  return <div ref={ref}>
    <Cap>The activation function bends each value: a = f(z). Dots are this {is3(zv ?? []) ? 'filter’s pixels' : 'layer’s neurons'}; the dashed curve is the slope f′(z) used by backpropagation.</Cap>
    <div className="row" style={{ marginBottom: 4 }}><span className="legend"><i /> <Tex>{`${actTex[op.activation]}(z)`}</Tex></span><span className="legend"><i style={{ background: C.bwd }} /> <Tex>{`${actTex[op.activation]}'(z)`}</Tex></span>
      <span className="muted" style={{ fontSize: 12 }}>{is3(zv ?? []) ? `every pixel of filter ${sel.f + 1}` : 'every neuron'}</span></div>
    <svg width={W} height={H} role="img" aria-label={`${actLabel[op.activation]} with the operating points of ${pts.length} values`}>
      <line x1={pad} x2={W - pad} y1={fy(0)} y2={fy(0)} stroke="#334155" /><line x1={fx(0)} x2={fx(0)} y1={pad / 2} y2={H - pad} stroke="#334155" />
      <path d={path(dv)} fill="none" stroke={C.bwd} strokeWidth={1.5} strokeDasharray="5 4" /><path d={path(fv)} fill="none" stroke={C.fwd} strokeWidth={2} />
      {pts.map((v, i) => <circle key={i} cx={fx(v)} cy={fy(act(op.activation, v))} r={3.5} fill={v > 0 ? C.pos : v < 0 ? C.neg : C.zero} stroke="#fff" strokeWidth={0.8} />)}
    </svg>
    {!zv && <p>Press <b>Forward</b> to plot the operating points.</p>}
    <p>Derivative convention: ReLU′(0) = 0. A filter is <b>Dead</b> when its map is ≤ 0 everywhere for every image in the evalSet; otherwise a zero map is only <i>inactive for this sample</i>.</p>
  </div>;
}

// ---------------- Pooling
function PoolMod({ k, sel, setSel }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void }) {
  const sim = useCnn();
  const op = sim.ops[k] as PoolOp, c = vc(sim, k), g = vg(sim, k), sc = sim.preset.scale;
  const x = (k === 1 ? sim.sample.x : c?.a[k - 1]) as Map3 | undefined;
  if (!x || !c) return <div className="empty">Press <b>Forward</b> to see the pooling windows.</div>;
  const f = Math.min(sel.f, x.length - 1), out = (c.a[k] as Map3)[f], Wd = x[0][0].length;
  const arg = c.arg[k]?.[f];
  const win = (r: number, cc: number): Mark => {
    const inW = r >= sel.r * op.stride && r < sel.r * op.stride + op.size && cc >= sel.c * op.stride && cc < sel.c * op.stride + op.size;
    if (inW && arg && arg[sel.r][sel.c] === r * Wd + cc) return 'arg';
    return inW ? 'rf' : '';
  };
  const cs = Wd > 8 ? 18 : 40;
  const v = out[sel.r]?.[sel.c];
  return <>
    <div className="row" style={{ marginBottom: 6 }}><span className="muted" style={{ fontSize: 12 }}>Channel</span>{x.map((_, i) => <button key={i} className={`btn mini ${f === i ? 'on' : ''}`} onClick={() => setSel({ f: i })}>{i + 1}</button>)}</div>
    <div className="eq"><Tex>{op.kind === 'maxpool2d' ? `a^{(${k})}_{f,r,c}=\\max_{0\\le u,v<${op.size}}a^{(${k - 1})}_{f,\\,${op.stride}r+u,\\,${op.stride}c+v}` : `a^{(${k})}_{f,r,c}=\\tfrac14\\sum_{0\\le u,v<${op.size}}a^{(${k - 1})}_{f,\\,${op.stride}r+u,\\,${op.stride}c+v}`}</Tex></div>
    <Cap>{op.kind === 'maxpool2d' ? 'Calculated by taking the largest of the 4 values in each 2 × 2 block.' : 'Calculated by averaging the 4 values in each 2 × 2 block.'} No weights: this halves the height and width.</Cap>
    <div className="mrow" style={{ alignItems: 'center' }}>
      <MapGrid m={x[f]} scale={sc.activation} cs={cs} label={`a(${k - 1}) channel ${f + 1}`} mark={win} caption={<><Tex>{`a^{(${k - 1})}_{${f + 1}}`}</Tex> · window{op.kind === 'maxpool2d' ? ', selected max outlined' : ''}</>} />
      <span className="op">→</span>
      <MapGrid m={out} scale={sc.activation} cs={44} label={`a(${k}) channel ${f + 1}`} mark={(r, cc) => r === sel.r && cc === sel.c ? 'hl' : ''} onCell={rc => rc && setSel({ r: rc[0], c: rc[1] })} caption={<Tex>{`a^{(${k})}_{${f + 1}}`}</Tex>} />
    </div>
    {v !== undefined && <p>Output ({f + 1}, {sel.r + 1}, {sel.c + 1}) = <b className="mono">{fmt(v, 4)}</b>{op.kind === 'maxpool2d' && arg ? `, taken from input pixel (${Math.floor(arg[sel.r][sel.c] / Wd) + 1}, ${arg[sel.r][sel.c] % Wd + 1}). Ties go to the first index in row-major order.` : ', the mean of the 4 window values.'} Pooling has no parameters.</p>}
    {g && g.da[k] && g.da[k - 1] && <>
      <div className="note" style={{ marginTop: 8, borderColor: 'var(--bwd)' }}>Backward: {op.kind === 'maxpool2d' ? <>each gradient is routed to the argmax only; the other three window cells get 0.</> : <>each gradient is split equally (÷ 4) over its window.</>}</div>
      <div className="mrow"><MapGrid m={(g.da[k] as Map3)[f]} scale={sc.gradient} cs={44} decimals={3} label={`dL/da(${k})`} mark={(r, cc) => r === sel.r && cc === sel.c ? 'hl' : ''} caption={<Tex>{`\\partial L/\\partial a^{(${k})}_{${f + 1}}`}</Tex>} />
        <span className="op">→</span>
        <MapGrid m={(g.da[k - 1] as Map3)[f]} scale={sc.gradient} cs={cs} decimals={3} label={`dL/da(${k - 1})`} mark={win} caption={<Tex>{`\\partial L/\\partial a^{(${k - 1})}_{${f + 1}}`}</Tex>} /></div>
    </>}
  </>;
}

// ---------------- Flatten
function FlattenMod({ k, sel, setSel }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void }) {
  const sim = useCnn();
  const c = vc(sim, k), sc = sim.preset.scale;
  const ps = sim.shapes[k - 1], [Cn, H, W] = ps;
  const x = (k === 1 ? sim.sample.x : c?.a[k - 1]) as Map3 | undefined;
  const flat = c?.a[k] as number[] | undefined;
  const next = sim.ops[k + 1] as DenseOp | undefined;
  if (!x || !flat) return <div className="empty">Press <b>Forward</b> to see the reshape.</div>;
  const i = Math.min(sel.i, flat.length - 1), fi = Math.floor(i / (H * W)), ri = Math.floor((i % (H * W)) / W), ci = i % W;
  const cs = W > 8 ? 12 : 30;
  return <>
    <div className="eq"><Tex>{`[${Cn},${H},${W}]\\to[${Cn * H * W}],\\qquad i=f\\cdot${H * W}+r\\cdot${W}+c\\quad(\\text{channel-major, row-major in a channel})`}</Tex></div>
    <Cap>No calculation: the {Cn} feature maps are laid out one after another as a single list of {Cn * H * W} numbers, so a Dense layer can read them.</Cap>
    <div className="mrow" style={{ alignItems: 'flex-start' }}>
      {x.map((m, f) => <MapGrid key={f} m={m} scale={sc.activation} cs={cs} label={`a(${k - 1}) channel ${f + 1}`} mark={(r, cc) => f === fi && r === ri && cc === ci ? 'hl' : ''}
        onCell={rc => rc && setSel({ i: f * H * W + rc[0] * W + rc[1] })} caption={<Tex>{`a^{(${k - 1})}_{${f + 1}}`}</Tex>} />)}
      <span className="op">→</span>
      <VecGrid v={flat} scale={sc.activation} label={`a(${k})`} cs={flat.length > 16 ? 30 : 44} mark={j => j === i ? 'hl' : ''} onCell={j => j !== null && setSel({ i: j })} />
      {next?.kind === 'dense' && <><span className="op">→</span><div className="tcard"><VecGrid v={next.W.map(r => r[i])} scale={sc.weight} label={`W(${k + 1}) column ${i + 1}`} cs={44} /><div className="cap"><Tex>{`W^{(${k + 1})}_{:,${i + 1}}`}</Tex></div></div></>}
    </div>
    <p>Flat index <b>{i + 1}</b> ↔ (f = {fi + 1}, r = {ri + 1}, c = {ci + 1}) = <span className="mono">{fmt(flat[i], 4)}</span>{next?.kind === 'dense' ? `; it feeds column ${i + 1} of the next Dense weight matrix` : ''}. Flatten has no parameters; its backward pass is the inverse reshape.</p>
  </>;
}

// ---------------- Dense (+ Softmax + cce)
function DenseMath({ k, sel, setSel }: { k: number; sel: Sel; setSel: (s: Partial<Sel>) => void }) {
  const sim = useCnn();
  const op = sim.ops[k] as DenseOp, c = vc(sim, k);
  const x = c?.a[k - 1] as number[] | undefined;
  const i = Math.min(sel.i, op.outputDim - 1);
  const gen = `z^{(${k})}=W^{(${k})}a^{(${k - 1})}+b^{(${k})}${op.softmax ? `,\\quad p=\\mathrm{softmax}(z^{(${k})}),\\ p_i=\\frac{e^{z_i}}{\\sum_j e^{z_j}}` : `,\\quad a^{(${k})}=${actTex[op.activation]}(z^{(${k})})`}`;
  const capGen = <Cap>Calculated as a weighted sum: each of the {op.inputDim} inputs times its weight, added up, plus the bias{op.softmax ? '; Softmax then turns the scores into probabilities' : `, then ${actLabel[op.activation]}`}.</Cap>;
  if (!x || !c) return <><div className="eq"><Tex>{gen}</Tex></div>{capGen}<div className="empty">Press <b>Forward</b>.</div></>;
  const z = c.z[k] as number[];
  const terms = op.W[i].map((w, j) => x[j] === 0 ? null : `${par(w)}(${tex4(x[j])})`).filter(Boolean) as string[];
  const big = op.inputDim > 12;
  const shownT = terms.length > 8 ? [...terms.slice(0, 8), `\\dots(${terms.length - 8}\\text{ more})`] : terms;
  const m = Math.max(...z);
  return <>
    <div className="eq"><Tex>{gen}</Tex></div>
    {capGen}
    <p>Output {i + 1}{op.softmax ? ` (class “${sim.classes[i]}”)` : ''}: hover a row to switch.</p>
    <div className="eq"><Tex>{`z^{(${k})}_{${i + 1}}=${par(op.b[i])}${shownT.length ? '+' + shownT.join('+') : ''}=${tex4(z[i])}`}</Tex></div>
    <Cap>The numbers for this output: weight × input for all {op.inputDim} inputs, plus the bias.</Cap>
    {op.softmax ? <div className="eq"><Tex>{`p_{${i + 1}}=\\frac{e^{${tex4(z[i])}}}{${z.length > 4 ? `\\sum_{j=1}^{${z.length}}e^{z_j}` : z.map(v => `e^{${tex4(v)}}`).join('+')}}=\\mathbf{${tex4(c.p[i])}}\\quad(\\text{computed as }e^{z_j-${tex4(m)}}\\text{ for stability})`}</Tex></div>
      : <div className="eq"><Tex>{`a^{(${k})}_{${i + 1}}=${actTex[op.activation]}(${tex4(z[i])})=\\mathbf{${tex4((c.a[k] as number[])[i])}}`}</Tex></div>}
    <Cap>{op.softmax ? `Softmax turns the ${op.outputDim} scores into probabilities between 0 and 1 that add up to 1.` : `${actLabel[op.activation]} turns z into the output a.`}</Cap>
    <div className={big ? 'scrollm' : ''}><div className="mrow">
      <Matrix name={`W(${k})`} data={op.W} compact hl={(r) => r === i} onHover={h => h && setSel({ i: h.r })} caption={<Tex>{`W^{(${k})}`}</Tex>} dims={`${op.outputDim}×${op.inputDim}`} decimals={2} />
      <span className="op">·</span>
      <Matrix name={`a(${k - 1})`} data={col(x)} compact caption={<Tex>{`a^{(${k - 1})}`}</Tex>} decimals={2} />
      <span className="op">+</span>
      <Matrix name={`b(${k})`} data={col(op.b)} compact hl={(r) => r === i} caption={<Tex>{`b^{(${k})}`}</Tex>} decimals={3} />
      <span className="op">=</span>
      <Matrix name={`z(${k})`} data={col(z)} compact hl={(r) => r === i} onHover={h => h && setSel({ i: h.r })} caption={<Tex>{`z^{(${k})}`}</Tex>} decimals={3} />
      {op.softmax && <><span className="op">→</span><div className="tcard"><VecGrid v={c.p} prob scale={1} label="p" cs={44} decimals={3} mark={j => j === i ? 'hl' : ''} onCell={j => j !== null && setSel({ i: j })} /><div className="cap"><Tex>{'p'}</Tex> · probability</div></div></>}
    </div></div>
    {big && <p>The weight matrix is {op.outputDim} × {op.inputDim}: scroll to see every column (windowed matrix).</p>}
  </>;
}
function SoftmaxLoss({ k, sel }: { k: number; sel: Sel }) {
  const sim = useCnn();
  const c = vc(sim, k), y = sim.sample.y;
  const [jac, setJac] = useState(false);
  if (!c) return <div className="empty">Press <b>Forward</b>.</div>;
  const K = c.p.length, py = y >= 0 ? c.p[y] : null;
  return <>
    <div className="eq"><Tex>{`L=-\\ln p_y=-z_y+\\ln\\sum_j e^{z_j}\\quad(\\text{log-softmax, no clipping})`}</Tex></div>
    <Cap>Calculated as −ln of the probability the network gave the correct class: near 0 when it is confidently right, large when it is wrong.</Cap>
    {py !== null ? <div className="eq"><Tex>{`y=${y}\\ (\\text{${sim.classes[y].replace(/[{}\\]/g, '')}}):\\quad L=-\\ln ${tex4(py)}=${sim.sampleLoss !== null ? `\\mathbf{${tex4(sim.sampleLoss)}}` : tex4(-Math.log(py))}`}</Tex></div> : <p>No label for a drawing: the loss needs a class label <Tex>{'y'}</Tex>.</p>}
    {sim.trainable && sim.sampleLoss === null && <p>Press <b>Loss</b> to commit this value.</p>}
    <div className="eq"><Tex>{`\\text{Softmax + cce simplifies: }\\ \\delta^{(${k})}=\\frac{\\partial L}{\\partial z^{(${k})}}=\\frac{\\partial L}{\\partial p}\\,J=p-\\mathbf 1_y`}</Tex></div>
    <Cap>The gradient at the scores is simple: predicted probability minus 1 for the correct class, minus 0 for the others.</Cap>
    {y >= 0 && <div className="eq"><Tex>{`=[${c.p.map(v => tex4(v)).join(',')}]-[${c.p.map((_, i) => i === y ? 1 : 0).join(',')}]=[${c.p.map((v, i) => tex4(v - (i === y ? 1 : 0))).join(',')}]`}</Tex></div>}
    {K <= 8 && <><button className="btn mini" onClick={() => setJac(!jac)}>{jac ? 'Hide' : 'Show'} the Jacobian J = diag(p) − p pᵀ</button>
      {jac && <div className="mrow" style={{ marginTop: 6 }}><Matrix name="J" data={c.p.map((pi, i) => c.p.map((pj, j) => (i === j ? pi : 0) - pi * pj))} compact hl={(r) => r === sel.i} caption={<Tex>{'J=\\mathrm{diag}(p)-pp^\\top'}</Tex>} decimals={4} />
        <p style={{ maxWidth: 300 }}>The engine never builds J: it uses the vector-Jacobian product <Tex>{'p\\odot(g-g\\cdot p)'}</Tex>, which with <Tex>{'g=-\\mathbf 1_y/p_y'}</Tex> reduces to <Tex>{'p-\\mathbf 1_y'}</Tex>.</p></div>}</>}
  </>;
}
function DenseGrad({ k }: { k: number }) {
  const sim = useCnn();
  const op = sim.ops[k] as DenseOp, g = vg(sim, k), c = vc(sim, k), eta = sim.learningRate;
  if (!g || !c) return <div className="empty">{sim.state === 'LOSS_COMPUTED' ? <>Press <b>Backward</b>.</> : <>Run <b>Forward → Loss → Backward</b> to see this layer's gradients.</>}</div>;
  const d = g.delta[k] as number[], dW = g.dW[k] as number[][], x = c.a[k - 1] as number[], dx = g.da[k - 1];
  const big = op.inputDim > 12;
  return <>
    <div className="stage"><span>1</span><div>
      <div className="eq"><Tex>{op.softmax ? `\\delta^{(${k})}=p-\\mathbf 1_y` : `\\delta^{(${k})}=\\frac{\\partial L}{\\partial a^{(${k})}}\\odot ${actTex[op.activation]}'(z^{(${k})})`}</Tex></div>
      <Cap>{op.softmax ? 'The error signal at the output: probability minus 1 for the correct class.' : `The error signal: the gradient from the next layer times the slope of ${actLabel[op.activation]}.`}</Cap>
      <div className="mrow"><Matrix name={`delta(${k})`} data={col(d)} compact caption={<Tex>{`\\delta^{(${k})}`}</Tex>} decimals={4} /></div></div></div>
    <div className="stage"><span>2</span><div>
      <div className="eq"><Tex>{`\\frac{\\partial L}{\\partial W^{(${k})}}=\\delta^{(${k})}(a^{(${k - 1})})^\\top,\\qquad \\frac{\\partial L}{\\partial b^{(${k})}}=\\delta^{(${k})}`}</Tex></div>
      <Cap>Each weight’s gradient = δ of its output × the input it multiplied. Each bias’s gradient = δ.</Cap>
      <div className={big ? 'scrollm' : ''}><div className="mrow">
        <Matrix name={`dW(${k})`} data={dW} compact caption={<Tex>{`\\partial L/\\partial W^{(${k})}`}</Tex>} dims={`${op.outputDim}×${op.inputDim}`} decimals={3} />
        <Matrix name={`db(${k})`} data={col(g.db[k]!)} compact caption={<Tex>{`\\partial L/\\partial b^{(${k})}`}</Tex>} decimals={4} />
      </div></div></div></div>
    {dx && <div className="stage"><span>3</span><div>
      <div className="eq"><Tex>{`\\frac{\\partial L}{\\partial a^{(${k - 1})}}=(W^{(${k})})^\\top\\delta^{(${k})}`}</Tex></div>
      <Cap>Sent back to the previous layer through the same weights.</Cap>
      <div className={big ? 'scrollm' : ''}><div className="mrow"><VecGrid v={dx as number[]} scale={sim.preset.scale.gradient} label={`dL/da(${k - 1})`} cs={x.length > 16 ? 30 : 36} decimals={3} /></div></div>
      <p>This is passed back through {sim.ops[k - 1].kind === 'flatten' ? 'Flatten (an inverse reshape)' : sim.ops[k - 1].name} to the earlier layers.</p></div></div>}
    <div className="note" style={{ marginTop: 10 }}>Update preview (η = {eta}): <Tex>{`W_{new}=W_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial W},\\ b_{new}=b_{old}-\\eta\\,\\tfrac{\\partial L}{\\partial b}`}</Tex></div>
    <Cap>New value = old value − learning rate × gradient: a small step that lowers the loss.</Cap>
    <div className={big ? 'scrollm' : ''}><div className="mrow">
      <Matrix name="W new" data={op.W.map((r, i) => r.map((w, j) => w - eta * dW[i][j]))} compact caption={<Tex>{`W^{(${k})}_{new}`}</Tex>} decimals={3} />
      <Matrix name="b new" data={col(op.b.map((b, i) => b - eta * g.db[k]![i]))} compact caption={<Tex>{`b^{(${k})}_{new}`}</Tex>} decimals={3} />
    </div></div>
  </>;
}

// ---------------- E: code view
function codeFor(sim: CnnSim, k: number, lang: 'torch' | 'numpy') {
  const op = sim.ops[k];
  const arr = (v: unknown): string => Array.isArray(v) ? `[${v.map(arr).join(', ')}]` : String(+(v as number).toFixed(6));
  const c = vc(sim, k); const xin = k === 1 ? sim.sample.x : c?.a[k - 1];
  const ap = `a${k - 1}`, z = `z${k}`, a = `a${k}`;
  const head = `# ${opTitle(op)}: ${ap} [${sim.shapes[k - 1]?.join(', ')}] → ${a} [${sim.shapes[k].join(', ')}]`;
  const actT: Record<string, string> = { relu: `torch.relu(${z})`, leaky_relu: `F.leaky_relu(${z}, 0.01)`, sigmoid: `torch.sigmoid(${z})`, tanh: `torch.tanh(${z})`, linear: z };
  const actN: Record<string, string> = { relu: `np.maximum(${z}, 0)`, leaky_relu: `np.where(${z} > 0, ${z}, 0.01 * ${z})`, sigmoid: `1 / (1 + np.exp(-${z}))`, tanh: `np.tanh(${z})`, linear: z };
  const xs = xin ? arr(xin) : '...  # press Forward';
  if (op.kind === 'conv2d') {
    const P = padOf(op);
    if (lang === 'torch') return `import torch\nimport torch.nn as nn\ntorch.set_default_dtype(torch.float64)\n${head}\n${ap} = torch.tensor(${xs}).unsqueeze(0)  # add a batch axis\nconv${k} = nn.Conv2d(${op.inC}, ${op.filters}, kernel_size=${op.k}, stride=${op.stride}, padding=${P})\nwith torch.no_grad():\n    conv${k}.weight.copy_(torch.tensor(${arr(op.W)}))\n    conv${k}.bias.copy_(torch.tensor(${arr(op.b)}))\n${z} = conv${k}(${ap})          # cross-correlation, no kernel flip\n${a} = ${actT[op.activation]}`;
    return `import numpy as np\n${head}\n${ap} = np.array(${xs})\nW${k} = np.array(${arr(op.W)})  # [F, C, K, K]\nb${k} = np.array(${arr(op.b)})\nF_, C_, K, S, P = ${op.filters}, ${op.inC}, ${op.k}, ${op.stride}, ${P}\nx = np.pad(${ap}, ((0, 0), (P, P), (P, P)))\nHo = (${ap}.shape[1] + 2 * P - K) // S + 1\nWo = (${ap}.shape[2] + 2 * P - K) // S + 1\n\n# 1) explicit loops\n${z} = np.zeros((F_, Ho, Wo))\nfor f in range(F_):\n    for r in range(Ho):\n        for c in range(Wo):\n            patch = x[:, r*S:r*S+K, c*S:c*S+K]\n            ${z}[f, r, c] = b${k}[f] + np.sum(W${k}[f] * patch)\n\n# 2) the same thing as one matrix multiplication (im2col)\ncols = np.stack([x[:, r*S:r*S+K, c*S:c*S+K].ravel() for r in range(Ho) for c in range(Wo)])\nZ = cols @ W${k}.reshape(F_, -1).T + b${k}      # [Ho*Wo, F]\nassert np.allclose(Z.T.reshape(F_, Ho, Wo), ${z})\n${a} = ${actN[op.activation]}`;
  }
  if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') return lang === 'torch'
    ? `import torch\nimport torch.nn as nn\n${head}\n${ap} = torch.tensor(${xs}, dtype=torch.float64)\n${a} = nn.${op.kind === 'maxpool2d' ? 'MaxPool2d' : 'AvgPool2d'}(kernel_size=2, stride=2)(${ap})`
    : `import numpy as np\n${head}\n${ap} = np.array(${xs})\nC, H, W = ${ap}.shape\nwin = ${ap}[:, :H//2*2, :W//2*2].reshape(C, H//2, 2, W//2, 2)\n${a} = win.${op.kind === 'maxpool2d' ? 'max' : 'mean'}(axis=(2, 4))`;
  if (op.kind === 'flatten') return lang === 'torch' ? `import torch\nimport torch.nn as nn\n${head}\n${ap} = torch.tensor(${xs}, dtype=torch.float64)\n${a} = nn.Flatten(start_dim=0)(${ap})   # channel-major, row-major in a channel` : `import numpy as np\n${head}\n${ap} = np.array(${xs})\n${a} = ${ap}.reshape(-1)   # C order: channel-major, row-major in a channel`;
  if (op.kind === 'dense') {
    const y = sim.sample.y;
    if (lang === 'torch') return `import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\ntorch.set_default_dtype(torch.float64)\n${head}\n${ap} = torch.tensor(${xs})\nfc = nn.Linear(${op.inputDim}, ${op.outputDim})\nwith torch.no_grad():\n    fc.weight.copy_(torch.tensor(${arr(op.W)}))\n    fc.bias.copy_(torch.tensor(${arr(op.b)}))\n${z} = fc(${ap})\n` + (op.softmax ? `p = torch.softmax(${z}, dim=0)\n` + (y >= 0 ? `L = F.cross_entropy(${z}.unsqueeze(0), torch.tensor([${y}]))   # -ln p[y], from logits\nL.backward()\ndW${k}, db${k} = fc.weight.grad, fc.bias.grad   # = outer(p - onehot(y), ${ap}), p - onehot(y)\neta = ${sim.learningRate}\nwith torch.no_grad():\n    fc.weight -= eta * dW${k}\n    fc.bias -= eta * db${k}` : '') : `${a} = ${actT[op.activation]}`);
    return `import numpy as np\n${head}\n${ap} = np.array(${xs})\nW${k} = np.array(${arr(op.W)})\nb${k} = np.array(${arr(op.b)})\n${z} = W${k} @ ${ap} + b${k}\n` + (op.softmax ? `e = np.exp(${z} - ${z}.max())          # max-subtraction for stability\np = e / e.sum()\n` + (y >= 0 ? `y = ${y}\nL = -(${z}[y] - ${z}.max() - np.log(e.sum()))   # log-softmax\ndelta${k} = p.copy(); delta${k}[y] -= 1         # softmax + cce\ndW${k} = np.outer(delta${k}, ${ap})\ndb${k} = delta${k}\nda${k - 1} = W${k}.T @ delta${k}\neta = ${sim.learningRate}\nW${k} -= eta * dW${k}\nb${k} -= eta * db${k}` : '') : `${a} = ${actN[op.activation]}`);
  }
  return '';
}
function CodeMod({ k }: { k: number }) {
  const sim = useCnn();
  const [lang, setLang] = useState<'torch' | 'numpy'>('torch');
  const code = useMemo(() => codeFor(sim, k, lang), [sim, sim.version, k, lang]); // eslint-disable-line react-hooks/exhaustive-deps
  return <>
    <div className="tabs"><div className="seg"><button className={`btn mini ${lang === 'torch' ? 'on' : ''}`} onClick={() => setLang('torch')}>PyTorch</button><button className={`btn mini ${lang === 'numpy' ? 'on' : ''}`} onClick={() => setLang('numpy')}>NumPy (loops + im2col)</button></div>
      <span style={{ flex: 1 }} /><button className="btn mini" onClick={() => navigator.clipboard?.writeText(code).catch(() => undefined)}>Copy</button></div>
    <pre className="code" dangerouslySetInnerHTML={{ __html: hl(code) }} />
  </>;
}

// ---------------- the deep-dive
type Mod = { id: string; title: string; b?: boolean; wide?: boolean; body: ReactNode; card: string; desc: string };
export function CnnMicro({ k, setK, fromX }: { k: number; setK: (k: number) => void; fromX: number }) {
  const sim = useCnn();
  const [sel, setSelS] = useState<Sel>({ f: 0, r: 0, c: 0, i: 0 });
  const [unrolled, setUnrolled] = useState(false);
  const [view, setView] = useState('C');
  const [all, setAll] = useState(false);
  const setSel = (s: Partial<Sel>) => setSelS(p => ({ ...p, ...s }));
  const op = sim.ops[k], n = sim.ops.length, sh = sim.shapes[k];
  useEffect(() => { setSelS(p => ({ f: Math.min(p.f, (sh.length === 3 ? sh[0] : 1) - 1), r: 0, c: 0, i: sim.sample.y >= 0 && op.kind === 'dense' && op.softmax ? sim.sample.y : 0 })); setUnrolled(false); }, [k]); // eslint-disable-line react-hooks/exhaustive-deps
  // clamp the selection when shapes change
  const s: Sel = sh.length === 3 ? { ...sel, f: Math.min(sel.f, sh[0] - 1), r: Math.min(sel.r, sh[1] - 1), c: Math.min(sel.c, sh[2] - 1) } : { ...sel, i: Math.min(sel.i, sh[0] - 1) };
  const st = sim.state;
  useEffect(() => {
    if (k === 0 || st !== 'BACKWARDED') return;
    setView('D');
    const t = setTimeout(() => {
      const el = document.querySelector<HTMLElement>('[data-mod="D"]'); const box = el?.closest<HTMLElement>('.deep');
      if (el && box) box.scrollTo({ top: all ? box.scrollTop + el.getBoundingClientRect().top - box.getBoundingClientRect().top - 8 : 0, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }, 380);
    return () => clearTimeout(t);
  }, [st, k]);
  let mods: Mod[] = [];
  if (op.kind === 'conv2d') mods = [
    { id: 'B', card: 'Forward math', desc: `How one output pixel is calculated by the ${op.k} × ${op.k} filter`, title: `B′ · FORWARD MATH · PIXEL (f=${s.f + 1}, r=${s.r + 1}, c=${s.c + 1})`, body: <ConvMath k={k} sel={s} /> },
    { id: 'A', card: 'Activation', desc: `How ${actLabel[op.activation]} changes each value`, title: 'A · ACTIVATION FUNCTION', body: <ActMod k={k} sel={s} /> },
    { id: 'C', card: 'Sliding window', desc: `The ${op.k} × ${op.k} filter moving over the input (grid or unrolled)`, title: unrolled ? 'C′ · CONVOLUTION AS A MATRIX MULTIPLICATION (IM2COL)' : 'C′ · SLIDING WINDOW', wide: true, body: <><div className="seg" style={{ marginBottom: 8 }}><button className={`btn mini ${!unrolled ? 'on' : ''}`} aria-pressed={!unrolled} onClick={() => setUnrolled(false)}>Grid</button><button className={`btn mini ${unrolled ? 'on' : ''}`} aria-pressed={unrolled} onClick={() => setUnrolled(true)}>Unrolled (im2col)</button></div><SlidingWindow k={k} sel={s} setSel={setSel} unrolled={unrolled} /></> },
    { id: 'G', card: 'Filters & feature maps', desc: 'What each filter learned and where it fired', title: `GALLERY · KERNELS W(${k}) AND FEATURE MAPS — click to select a filter`, wide: true, body: <Gallery k={k} sel={s} setSel={setSel} /> },
    { id: 'D', card: 'Gradients', desc: 'How backpropagation updates the filter', title: `D′ · GRADIENTS & BACKPROPAGATION · FILTER ${s.f + 1}`, b: true, wide: true, body: <ConvGrad k={k} sel={s} /> },
    { id: 'E', card: 'Code', desc: 'The same layer in PyTorch and NumPy', title: 'E · CODE VIEW', wide: true, body: <CodeMod k={k} /> },
  ];
  else if (op.kind === 'maxpool2d' || op.kind === 'avgpool2d') mods = [
    { id: 'P', card: op.kind === 'maxpool2d' ? 'Max pooling' : 'Average pooling', desc: `Each 2 × 2 block becomes one value (${op.kind === 'maxpool2d' ? 'the largest' : 'the average'})`, title: `${op.kind === 'maxpool2d' ? 'MAX' : 'AVERAGE'} POOLING · 2×2, STRIDE 2`, wide: true, body: <PoolMod k={k} sel={s} setSel={setSel} /> },
    { id: 'E', card: 'Code', desc: 'The same layer in PyTorch and NumPy', title: 'E · CODE VIEW', wide: true, body: <CodeMod k={k} /> },
  ];
  else if (op.kind === 'flatten') mods = [
    { id: 'F', card: 'Flatten', desc: 'The maps laid out as one long list', title: 'FLATTEN · RESHAPE', wide: true, body: <FlattenMod k={k} sel={s} setSel={setSel} /> },
    { id: 'E', card: 'Code', desc: 'The same layer in PyTorch and NumPy', title: 'E · CODE VIEW', wide: true, body: <CodeMod k={k} /> },
  ];
  else if (op.kind === 'dense') mods = [
    { id: 'B', card: 'Forward math', desc: op.softmax ? 'Weighted sums, then Softmax probabilities' : 'How each output is calculated by a weighted sum', title: `B · MATHEMATICAL OPERATIONS (FORWARD)${op.softmax ? ' · DENSE + SOFTMAX' : ''}`, wide: true, body: <DenseMath k={k} sel={s} setSel={setSel} /> },
    ...(op.softmax ? [{ id: 'L', card: 'Loss', desc: 'How wrong the prediction is for this image', title: 'LOSS · CATEGORICAL CROSS-ENTROPY (cce)', b: true, body: <SoftmaxLoss k={k} sel={s} /> }] : [{ id: 'A', card: 'Activation', desc: `How ${actLabel[op.activation]} changes each value`, title: 'A · ACTIVATION FUNCTION', body: <ActMod k={k} sel={s} /> }]),
    ...(sim.trainable ? [{ id: 'D', card: 'Gradients', desc: 'How backpropagation changes the weights', title: 'D · GRADIENTS & BACKPROPAGATION', b: true, body: <DenseGrad k={k} /> }] : []),
    { id: 'E', card: 'Code', desc: 'The same layer in PyTorch and NumPy', title: 'E · CODE VIEW', wide: true, body: <CodeMod k={k} /> },
  ];
  if (!sim.trainable) mods = mods.filter(m => m.id !== 'D');
  const cur = mods.find(m => m.id === view) ?? mods.find(m => m.id === (op.kind === 'conv2d' ? 'C' : 'B')) ?? mods[0];
  const sub = op.kind === 'input' ? <><Tex>{'a^{(0)}'}</Tex> <Shape shape={sh} /> · no parameters</>
    : op.kind === 'conv2d' ? <>{op.k}×{op.k}, stride {op.stride}, {op.padding} · input <Tex>{`a^{(${k - 1})}`}</Tex> <Shape shape={sim.shapes[k - 1]} /> → output <Tex>{`a^{(${k})}`}</Tex> <Shape shape={sh} /> · {opParams(op)} params</>
      : <>input <Shape shape={sim.shapes[k - 1]} /> → output <Tex>{opSym(op, k)}</Tex> <Shape shape={sh} /> · {opParams(op)} params</>;
  return <div className="micro">
    <CnnDock k={k} sel={s} setSel={setSel} fromX={fromX} />
    <div className="deep" key={k}>
      <div className="dhead">
        <h2>{opTitle(op)}</h2><span className="sub">{sub}</span>
        <span className={`state ${sim.state}`}>{sim.state}</span>
        <span style={{ flex: 1 }} />
        <button className="btn" disabled={k === 0} onClick={() => setK(k - 1)}>◀ {k > 0 ? opTitle(sim.ops[k - 1]) : 'Previous'}</button>
        <button className="btn" disabled={k === n - 1} onClick={() => setK(k + 1)}>{k < n - 1 ? opTitle(sim.ops[k + 1]) : 'Next'} ▶</button>
      </div>
      {op.kind !== 'input' && <ViewPicker items={mods} value={cur.id} onPick={setView} all={all} setAll={setAll} />}
      {op.kind === 'input' ? <InputMod /> : <div className={`mods ${all ? '' : 'focused'}`}>
        {(all ? mods : [cur]).map(m => <section key={m.id} data-mod={m.id} className={`mod ${m.wide ? 'wide' : ''}`} aria-label={m.title}><h3 className={m.b ? 'b' : ''}>{m.title}</h3>{m.body}</section>)}
      </div>}
    </div>
  </div>;
}
export type { CnnOp };
