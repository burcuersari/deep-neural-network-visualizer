import { createContext, useContext } from 'react';
import type { MouseEvent } from 'react';

/** Goes back to the full network; provided by each family's App while a layer is open. */
export const CloseLayerCtx = createContext<() => void>(() => undefined);

const CONTENT = 'button, a, input, select, textarea, label, canvas, table, [role=button], [role=slider], [role=radio], [tabindex], .tgrid, .tokmat, .katex, circle, rect, text, path, line, polyline, polygon, image';

/** A click on empty space in the pinned layer view (not on a neuron, grid, label or control) closes it. */
export function useDockBlankClick() {
  const close = useContext(CloseLayerCtx);
  return (e: MouseEvent<HTMLElement>) => {
    const t = e.target as Element;
    if (t.closest('header')) return;
    if (t.closest(CONTENT)) return;
    if (window.getSelection()?.toString()) return;
    close();
  };
}

export function DockX() {
  const close = useContext(CloseLayerCtx);
  return <button className="dockx" onClick={close} title="Back to the full network (Esc)" aria-label="Close layer view, back to the full network">✕</button>;
}
