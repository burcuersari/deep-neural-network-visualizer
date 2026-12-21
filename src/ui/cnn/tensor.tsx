// Tensor Card building blocks for the CNN family (§11.1–§11.5).
import type { KeyboardEvent, ReactNode } from 'react';
import { cellBg, fmt, C } from '../../notation.ts';

export type Mark = '' | 'hl' | 'hl2' | 'rf' | 'arg' | 'dim';
export const probBg = (p: number) => p <= 0 || !Number.isFinite(p) ? C.zero : `rgba(240,228,66,${Math.min(1, Math.sqrt(p)).toFixed(3)})`;

/** A 2-D map as a grid of cells. Numeric cells when the map is ≤ 8×8 and cells are wide enough; a heatmap otherwise. */
export function MapGrid({ m, scale, cs = 34, numbers = true, pad = 0, mark, onCell, label, decimals = 2, prob = false, caption, onClickCell }: {
  m: number[][]; scale: number; cs?: number; numbers?: boolean; pad?: number; mark?: (r: number, c: number) => Mark; onCell?: (rc: [number, number] | null) => void;
  label: string; decimals?: number; prob?: boolean; caption?: ReactNode; onClickCell?: (r: number, c: number) => void;
}) {
  const H = m.length, W = m[0]?.length ?? 0;
  const showNum = numbers && H * W <= 80 && cs >= 28;
  const flat = m.flat(); const lo = Math.min(...flat), hi = Math.max(...flat);
  const key = (e: KeyboardEvent<HTMLDivElement>, r: number, c: number) => {
    const mv: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if ((e.key === 'Enter' || e.key === ' ') && onClickCell && r >= 0 && c >= 0 && r < H && c < W) { e.preventDefault(); onClickCell(r, c); return; }
    const d = mv[e.key]; if (!d) return;
    e.preventDefault(); e.stopPropagation();
    const nr = Math.min(H - 1, Math.max(0, r + d[0])), nc = Math.min(W - 1, Math.max(0, c + d[1]));
    (e.currentTarget.parentElement?.querySelector(`[data-rc="${nr}-${nc}"]`) as HTMLElement | null)?.focus();
  };
  const cells: ReactNode[] = [];
  for (let r = -pad; r < H + pad; r++) for (let c = -pad; c < W + pad; c++) {
    const inside = r >= 0 && c >= 0 && r < H && c < W;
    const mk = mark?.(r, c) ?? '';
    if (!inside) { cells.push(<div key={`${r}-${c}`} className={`tc padcell ${mk}`} style={{ width: cs, height: cs }} title="zero padding (reads 0)">{showNum ? '0' : ''}</div>); continue; }
    const v = m[r][c];
    cells.push(<div key={`${r}-${c}`} data-rc={`${r}-${c}`} className={`tc ${mk} ${onClickCell ? 'click' : ''}`} style={{ width: cs, height: cs, background: prob ? probBg(v) : cellBg(v, scale), color: prob && v > 0.3 ? '#1E1B04' : undefined }}
      tabIndex={r === 0 && c === 0 ? 0 : -1} role="gridcell" aria-label={`${label} row ${r + 1} column ${c + 1}: ${fmt(v, 4)}${v > 0 ? ' (+)' : v < 0 ? ' (−)' : ''}`}
      title={`${label}[${r + 1},${c + 1}] = ${v}`}
      onMouseEnter={() => onCell?.([r, c])} onFocus={() => onCell?.([r, c])} onKeyDown={e => key(e, r, c)} onClick={onClickCell ? () => onClickCell(r, c) : undefined}>
      {showNum ? fmt(v, decimals) : ''}</div>);
  }
  return <div className="tcard">
    <div className="tgrid" role="grid" aria-label={`${label}, shape [${H}, ${W}], min ${fmt(lo, 3)}, max ${fmt(hi, 3)}`} style={{ gridTemplateColumns: `repeat(${W + 2 * pad}, ${cs}px)` }} onMouseLeave={() => onCell?.(null)}>{cells}</div>
    {caption && <div className="cap">{caption}</div>}
  </div>;
}

/** Shape badge + role label (§11.1). */
export const Shape = ({ shape, role }: { shape: number[]; role?: string }) => <span className="shape">[{shape.join(', ')}]{role ? <i> {role}</i> : null}</span>;

/** A 1-D vector as a column (≤ 16) or as a reshaped strip with an index gutter (§11.1 Strip mode). */
export function VecGrid({ v, scale, label, prob, mark, onCell, cs = 34, decimals = 3, cols, onClickCell }: { v: number[]; scale: number; label: string; prob?: boolean; mark?: (i: number) => Mark; onCell?: (i: number | null) => void; cs?: number; decimals?: number; cols?: number; onClickCell?: (i: number) => void }) {
  const n = v.length, C2 = cols ?? (n <= 16 ? 1 : Math.ceil(n / 12));
  const R = Math.ceil(n / C2);
  const m = Array.from({ length: R }, (_, r) => Array.from({ length: C2 }, (_, c) => c * R + r < n ? v[c * R + r] : NaN));
  return <MapGrid m={m.map(row => row.map(x => Number.isNaN(x) ? 0 : x))} scale={scale} prob={prob} label={label} cs={cs} decimals={decimals}
    numbers mark={mark ? (r, c) => c * R + r < n ? mark(c * R + r) : 'dim' : undefined}
    onCell={onCell ? rc => onCell(rc && rc[1] * R + rc[0] < n ? rc[1] * R + rc[0] : null) : undefined}
    onClickCell={onClickCell ? (r, c) => { if (c * R + r < n) onClickCell(c * R + r); } : undefined} />;
}
