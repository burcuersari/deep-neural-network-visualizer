// Shared RNN UI parts: the gradient-through-time chart (§13.4) with its table alternative.
import { useRnn } from '../common.tsx';
import { useSize } from '../Macro.tsx';
import { C, fmt } from '../../notation.ts';

const rmsv = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0) / Math.max(1, v.length));

export function GradThroughTime({ xs, x0 = 40, compact = false }: { xs?: number[]; x0?: number; compact?: boolean }) {
  const sim = useRnn();
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const T = sim.T, data = sim.datasetGradRms.slice(0, T), cur = sim.grads ? Array.from({ length: T }, (_, t) => sim.grads!.dh[t] ? rmsv(sim.grads!.dh[t]) : NaN) : null;
  const all = [...data, ...(cur ?? [])].filter(v => v > 0 && Number.isFinite(v));
  const hi = Math.ceil(Math.log10(Math.max(1e-6, ...all))), lo = Math.min(hi - 2, Math.floor(Math.log10(Math.max(1e-12, Math.min(...all, 1)))));
  const H = Math.max(60, h - 22), pad = 14;
  const X = (t: number) => xs ? xs[t] : x0 + ((t + 0.5) * (w - x0 - 10)) / T;
  const Y = (v: number) => pad + (1 - (Math.log10(Math.max(v, 10 ** lo)) - lo) / (hi - lo)) * (H - pad - 4);
  const line = (vs: number[]) => { let d = '', pen = false; vs.forEach((v, t) => { if (!Number.isFinite(v)) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(t).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; }); return d; };
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((e, i, a) => a.length <= 5 || i % Math.ceil(a.length / 5) === 0);
  const vanishing = sim.warnings.some(x => x.kind === 'vanishing');
  return <div className="gtt" ref={ref} style={{ height: '100%' }}>
    <div className="gtthead"><b style={{ color: C.bwd }}>Gradient through time</b> <span className="muted">RMS(δʰₜ), log scale · solid: whole dataset (evalSet){cur ? ' · dashed: this sequence' : ''}</span>
      {vanishing && <span className="state" style={{ color: C.bwd2, borderColor: C.bwd2 }}>vanishing</span>}</div>
    <svg width={w} height={H} role="img" aria-label={`Gradient through time: ${data.map((v, t) => `t ${t + 1}: ${fmt(v, 3)}`).join(', ')}`}>
      {ticks.map(e => <g key={e}><line x1={x0 - 4} x2={w - 6} y1={Y(10 ** e)} y2={Y(10 ** e)} stroke="#1E293B" /><text x={x0 - 6} y={Y(10 ** e) + 3} textAnchor="end" style={{ font: '9.5px JetBrains Mono', fill: '#64748B' }}>1e{e}</text></g>)}
      {data.length > 0 && <path d={line(data)} fill="none" stroke={C.bwd} strokeWidth={2} />}
      {cur && <path d={line(cur)} fill="none" stroke="#FCD9A0" strokeWidth={1.4} strokeDasharray="5 4" />}
      {data.map((v, t) => <circle key={t} cx={X(t)} cy={Y(v)} r={sim.scrubT === t ? 4.5 : 3} fill={C.bwd} stroke="#fff" strokeWidth={sim.scrubT === t ? 1.2 : 0.6}><title>{`t = ${t + 1}: RMS(δʰ) = ${fmt(v, 4)}`}</title></circle>)}
      {!compact && data.map((_, t) => <text key={`l${t}`} x={X(t)} y={H - 1} textAnchor="middle" style={{ font: '9.5px JetBrains Mono', fill: '#64748B' }}>{t + 1}</text>)}
    </svg>
    <details className="sr-table"><summary>Table</summary>
      <table className="arch"><thead><tr><th>t</th><th>RMS(δʰₜ), dataset</th>{cur && <th>this sequence</th>}</tr></thead>
        <tbody>{data.map((v, t) => <tr key={t}><td>{t + 1}</td><td className="mono">{fmt(v, 4)}</td>{cur && <td className="mono">{Number.isFinite(cur[t]) ? fmt(cur[t], 4) : '—'}</td>}</tr>)}</tbody></table></details>
  </div>;
}
