// v3.9.1: what Update Weights changed, drawn on the main canvas (see changes.ts).
import type { Change } from './changes.ts';
import { fmtD } from './changes.ts';

export const UPD = '#F0E442';
/** The note shown on every main canvas right after an update. */
export function UpdateNote({ eta, max, what }: { eta: number; max: number; what: string }) {
  return <div className="updnote" role="status">
    <b>Weights updated</b> (<span className="mono">w ← w − η·∂L/∂w</span>, η = {eta}, largest change {fmtD(max)}). {what} Press <b>Forward</b> to use them.
  </div>;
}
/** A chip under a column: how much this layer's weights moved. */
export function ChangeChip({ x, y, c, top, w = 112 }: { x: number; y: number; c: Change; top: number; w?: number }) {
  const f = top > 0 ? c.max / top : 0;
  return <g pointerEvents="none" className="chgchip">
    <rect x={x - w / 2} y={y} width={w} height={18} rx={9} fill={UPD} fillOpacity={0.1 + 0.5 * f} stroke={UPD} strokeWidth={1.2} />
    <text x={x} y={y + 13} textAnchor="middle" style={{ font: '600 10.5px JetBrains Mono', fill: f > 0.55 ? '#1E1B04' : '#FBF5B0' }}>{w >= 100 ? 'Δ max ' : 'Δ '}{fmtD(c.max)}</text>
    <title>{`Weights of this layer changed: largest |Δ| ${fmtD(c.max)}, RMS ${fmtD(c.rms)} over ${c.n} numbers`}</title>
  </g>;
}
