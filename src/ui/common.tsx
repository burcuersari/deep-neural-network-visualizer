import katex from 'katex';
import { createContext, useContext, useMemo, useSyncExternalStore } from 'react';
import type { CSSProperties, KeyboardEvent, ReactNode } from 'react';
import type { Sim } from '../sim.ts';
import type { CnnSim } from '../cnn/sim.ts';
import type { RnnSim } from '../rnn/sim.ts';
import type { TfSim } from '../tf/sim.ts';
import { cellBg, fmt } from '../notation.ts';

export const SimCtx = createContext<Sim>(null as unknown as Sim);
export function useSim() {
  const sim = useContext(SimCtx);
  useSyncExternalStore(sim.subscribe, () => sim.version);
  return sim;
}

/** The active family's simulator (MLP or CNN): what the shared top bar and status bar read. */
export type AnySim = Sim | CnnSim | RnnSim | TfSim;
export const ActiveCtx = createContext<AnySim>(null as unknown as AnySim);
export function useActive() {
  const sim = useContext(ActiveCtx);
  useSyncExternalStore(sim.subscribe, () => sim.version);
  return sim;
}
export const CnnCtx = createContext<CnnSim>(null as unknown as CnnSim);
export function useCnn() {
  const sim = useContext(CnnCtx);
  useSyncExternalStore(sim.subscribe, () => sim.version);
  return sim;
}
export const RnnCtx = createContext<RnnSim>(null as unknown as RnnSim);
export function useRnn() {
  const sim = useContext(RnnCtx);
  useSyncExternalStore(sim.subscribe, () => sim.version);
  return sim;
}
export const TfCtx = createContext<TfSim>(null as unknown as TfSim);
export function useTf() {
  const sim = useContext(TfCtx);
  useSyncExternalStore(sim.subscribe, () => sim.version);
  return sim;
}
export type Family = 'mlp' | 'cnn' | 'rnn' | 'transformer';
export const FamilyCtx = createContext<{ family: Family; setFamily: (f: Family) => void }>({ family: 'mlp', setFamily: () => undefined });

export function Tex({ children, block = false, className }: { children: string; block?: boolean; className?: string }) {
  const html = useMemo(() => katex.renderToString(children, { throwOnError: false, displayMode: block, output: 'htmlAndMathml' }), [children, block]);
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Plain SVG/HTML-friendly label like a^(1)_2 rendered with sup/sub. */
export function Sym({ base, sup, sub, style }: { base: string; sup?: string | number; sub?: string | number; style?: CSSProperties }) {
  return <span style={{ fontStyle: 'italic', fontFamily: "'Times New Roman', serif", ...style }}>{base}
    <span style={{ display: 'inline-flex', flexDirection: 'column', verticalAlign: 'middle', lineHeight: 1, fontSize: '0.7em', fontStyle: 'normal', marginLeft: 1 }}>
      <span>{sup !== undefined ? `(${sup})` : ' '}</span><span>{sub ?? ' '}</span>
    </span></span>;
}

export interface CellRef { r: number; c: number }
export function Matrix({ data, caption, dims, hl, hl2, onHover, onFocusCell, focusable, compact, name, decimals = 3 }: {
  data: number[][]; caption: ReactNode; dims?: string; hl?: (r: number, c: number) => boolean; hl2?: (r: number, c: number) => boolean;
  onHover?: (cell: CellRef | null) => void; onFocusCell?: (cell: CellRef) => void; focusable?: boolean; compact?: boolean; name: string; decimals?: number;
}) {
  const rows = data.length, cols = data[0]?.length ?? 0;
  const key = (e: KeyboardEvent<HTMLDivElement>, r: number, c: number) => {
    const mv: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    const d = mv[e.key]; if (!d) return;
    e.preventDefault(); e.stopPropagation();
    const nr = Math.min(rows - 1, Math.max(0, r + d[0])), nc = Math.min(cols - 1, Math.max(0, c + d[1]));
    const el = (e.currentTarget.parentElement?.querySelector(`[data-rc="${nr}-${nc}"]`) as HTMLElement | null);
    el?.focus();
  };
  return (
    <div className={`mat ${compact ? 'compact' : ''}`}>
      <div className="grid" role={focusable ? 'grid' : undefined} aria-label={name} style={{ gridTemplateColumns: `repeat(${cols}, auto)` }} onMouseLeave={() => onHover?.(null)}>
        {data.flatMap((row, r) => row.map((v, c) => (
          <div key={`${r}-${c}`} data-rc={`${r}-${c}`} className={`cell ${hl?.(r, c) ? 'hl' : ''} ${hl2?.(r, c) ? 'hl2' : ''}`}
            style={{ background: cellBg(v) }} title={`${name}[${r + 1},${c + 1}] = ${v}`}
            tabIndex={focusable ? (r === 0 && c === 0 ? 0 : -1) : undefined} role={focusable ? 'gridcell' : undefined}
            aria-label={focusable ? `${name} row ${r + 1} column ${c + 1}: ${fmt(v, 4)}` : undefined}
            onMouseEnter={() => onHover?.({ r, c })} onFocus={() => { onHover?.({ r, c }); onFocusCell?.({ r, c }); }}
            onKeyDown={focusable ? e => key(e, r, c) : undefined}>
            {v > 0 ? '' : v < 0 ? '' : ''}{fmt(v, decimals)}
          </div>
        )))}
      </div>
      <div className="cap">{caption}{dims ? <span className="mono" style={{ marginLeft: 6, color: 'var(--dim)' }}>[{dims}]</span> : null}</div>
    </div>
  );
}
export const col = (v: number[]) => v.map(x => [x]);

export function Toggle({ on, onClick, children, disabled }: { on: boolean; onClick: () => void; children: ReactNode; disabled?: boolean }) {
  return <button className="toggle" role="switch" aria-checked={on} onClick={onClick} disabled={disabled}><span className="sw" />{children}</button>;
}

export const isTyping = () => {
  const a = document.activeElement as HTMLElement | null;
  return !!a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA' || a.tagName === 'SELECT' || a.isContentEditable);
};

export const actLabel: Record<string, string> = { relu: 'ReLU', leaky_relu: 'Leaky ReLU', sigmoid: 'Sigmoid', tanh: 'Tanh', linear: 'Linear' };
export const actTex: Record<string, string> = { relu: '\\mathrm{ReLU}', leaky_relu: '\\mathrm{LeakyReLU}', sigmoid: '\\sigma', tanh: '\\tanh', linear: '\\mathrm{id}' };

/** v3.7: one-line plain-language caption under a calculation (instructor feedback: “calculated by a 3 × 3 filter”). */
export function Cap({ children }: { children: ReactNode }) {
  return <p className="ccap"><span className="capi" aria-hidden="true">i</span><span>{children}</span></p>;
}

/** v3.7: the layer view picker. A grid of cards; the panel below shows only the view the learner picks. */
export interface ViewCard { id: string; card: string; desc: string; b?: boolean }
export function ViewPicker({ items, value, onPick, all, setAll }: { items: ViewCard[]; value: string; onPick: (id: string) => void; all: boolean; setAll: (v: boolean) => void }) {
  const onKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const j = (i + d + items.length) % items.length; onPick(items[j].id);
    (e.currentTarget.parentElement?.children[j] as HTMLElement | undefined)?.focus();
  };
  return <div className="vpick">
    <div className="vcards" role="tablist" aria-label="What do you want to see?">
      {items.map((m, i) => { const on = !all && m.id === value; return <button key={m.id} role="tab" aria-selected={on} tabIndex={on || (all && i === 0) ? 0 : -1}
        className={`vcard ${on ? 'on' : ''} ${m.b ? 'b' : ''}`} onClick={() => { setAll(false); onPick(m.id); }} onKeyDown={e => onKey(e, i)}>
        <b>{m.card}</b><span>{m.desc}</span></button>; })}
    </div>
    <button className={`btn mini vall ${all ? 'on' : ''}`} aria-pressed={all} onClick={() => setAll(!all)}>{all ? 'Show one at a time' : 'Show all at once'}</button>
  </div>;
}
