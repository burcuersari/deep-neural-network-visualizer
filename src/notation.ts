// Notation Registry (§3.4): the only place UI code obtains a symbol.
export type NotationKey = 'input' | 'z' | 'a' | 'aPrev' | 'W' | 'b' | 'target' | 'delta' | 'dW' | 'db' | 'output' | 'da';
const sub = (i?: string) => (i ? `_{${i}}` : '');
const sup = (l: number | string) => `^{(${l})}`;
export const NOTATION: Record<NotationKey, { katex: (l: number, i?: string) => string; plain: (l: number, i?: string) => string; code: (l: number) => string }> = {
  input: { katex: (_l, i) => `a${sup(0)}${sub(i)}`, plain: (_l, i) => `a(0)${i ? ' ' + i : ''}`, code: () => 'a0' },
  z: { katex: (l, i) => `z${sup(l)}${sub(i)}`, plain: (l, i) => `z(${l})${i ? ' ' + i : ''}`, code: l => `z${l}` },
  a: { katex: (l, i) => `a${sup(l)}${sub(i)}`, plain: (l, i) => `a(${l})${i ? ' ' + i : ''}`, code: l => `a${l}` },
  aPrev: { katex: (l, i) => `a${sup(l - 1)}${sub(i)}`, plain: (l, i) => `a(${l - 1})${i ? ' ' + i : ''}`, code: l => `a${l - 1}` },
  W: { katex: (l, i) => `W${sup(l)}${sub(i)}`, plain: (l, i) => `W(${l})${i ? ' ' + i : ''}`, code: l => `W${l}` },
  b: { katex: (l, i) => `b${sup(l)}${sub(i)}`, plain: (l, i) => `b(${l})${i ? ' ' + i : ''}`, code: l => `b${l}` },
  target: { katex: (_l, i) => `y${sub(i)}`, plain: (_l, i) => `y${i ? ' ' + i : ''}`, code: () => 'y' },
  delta: { katex: (l, i) => `\\delta${sup(l)}${sub(i)}`, plain: (l, i) => `delta(${l})${i ? ' ' + i : ''}`, code: l => `delta${l}` },
  dW: { katex: l => `\\tfrac{\\partial L}{\\partial W${sup(l)}}`, plain: l => `dL/dW(${l})`, code: l => `dW${l}` },
  db: { katex: l => `\\tfrac{\\partial L}{\\partial b${sup(l)}}`, plain: l => `dL/db(${l})`, code: l => `db${l}` },
  da: { katex: l => `\\tfrac{\\partial L}{\\partial a${sup(l)}}`, plain: l => `dL/da(${l})`, code: l => `da${l}` },
  output: { katex: (l, i) => `a${sup(l)}${sub(i)}`, plain: (l, i) => `a(${l})${i ? ' ' + i : ''}`, code: () => 'aL' },
};
export const N = NOTATION;

// Precision rules (§6.3)
export function fmt(v: number | null | undefined, d = 3): string {
  if (v === null || v === undefined) return '—';
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return '0';
  if (Math.abs(v) < 1e-3) return v.toExponential(1).replace('e-', 'e-');
  return v.toFixed(d);
}
export const fmtEq = (v: number) => fmt(v, 4);

// Visual encoding (§3.1, §6.3)
export const C = { surface: '#0F172A', fwd: '#56B4E9', bwd: '#E69F00', bwd2: '#D55E00', pos: '#009E73', neg: '#CC79A7', zero: '#1E293B', prob: '#F0E442' };
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const cellBg = (v: number, ref = 5) => {
  if (v === 0 || !Number.isFinite(v)) return C.zero;
  const a = clamp(Math.log(1 + Math.abs(v)) / Math.log(1 + ref), 0.08, 0.65);
  return v > 0 ? `rgba(0,158,115,${a})` : `rgba(204,121,167,${a})`;
};
