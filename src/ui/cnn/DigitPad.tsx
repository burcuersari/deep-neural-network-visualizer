// digits_cnn draw-your-own input (§12.5): 8×8 after the training set's preprocessing.
import { useEffect, useRef } from 'react';
import { useCnn } from '../common.tsx';
import type { Map3 } from '../../cnn/engine.ts';

const SIZE = 192;
/** Crop to the ink's bounding box, scale it to fit a 32×32 box (aspect kept, centred), binarise, then average 4×4 blocks → 8×8 in [0,1]. */
export function preprocess(src: HTMLCanvasElement): Map3 | null {
  const ctx = src.getContext('2d')!; const { data } = ctx.getImageData(0, 0, src.width, src.height);
  let x0 = src.width, y0 = src.height, x1 = -1, y1 = -1;
  for (let y = 0; y < src.height; y++) for (let x = 0; x < src.width; x++) if (data[(y * src.width + x) * 4] > 60) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 32 / Math.max(bw, bh);
  const tmp = document.createElement('canvas'); tmp.width = 32; tmp.height = 32;
  const t = tmp.getContext('2d')!; t.fillStyle = '#000'; t.fillRect(0, 0, 32, 32); t.imageSmoothingQuality = 'high';
  t.drawImage(src, x0, y0, bw, bh, (32 - bw * s) / 2, (32 - bh * s) / 2, bw * s, bh * s);
  const px = t.getImageData(0, 0, 32, 32).data;
  return [Array.from({ length: 8 }, (_, r) => Array.from({ length: 8 }, (_, c) => {
    let on = 0; for (let u = 0; u < 4; u++) for (let v = 0; v < 4; v++) if (px[((r * 4 + u) * 32 + c * 4 + v) * 4] > 127) on++;
    return on / 16;
  }))];
}

export function DigitPad() {
  const sim = useCnn();
  const ref = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false), last = useRef<[number, number] | null>(null);
  const clear = () => { const c = ref.current!; const g = c.getContext('2d')!; g.fillStyle = '#000'; g.fillRect(0, 0, SIZE, SIZE); };
  useEffect(() => { clear(); }, []);
  const pos = (e: React.PointerEvent) => { const r = ref.current!.getBoundingClientRect(); return [(e.clientX - r.left) * SIZE / r.width, (e.clientY - r.top) * SIZE / r.height] as [number, number]; };
  const stroke = (p: [number, number]) => {
    const g = ref.current!.getContext('2d')!; g.strokeStyle = '#fff'; g.lineWidth = 18; g.lineCap = 'round'; g.lineJoin = 'round';
    g.beginPath(); const a = last.current ?? p; g.moveTo(a[0], a[1]); g.lineTo(p[0], p[1]); g.stroke(); last.current = p;
  };
  const commit = () => { const img = preprocess(ref.current!); if (img) sim.setDrawing(img); };
  return <div className="pad">
    <canvas ref={ref} width={SIZE} height={SIZE} aria-label="Drawing canvas: draw a digit with the mouse, a pen or a finger"
      onPointerDown={e => { drawing.current = true; last.current = null; (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId); stroke(pos(e)); }}
      onPointerMove={e => { if (drawing.current) stroke(pos(e)); }}
      onPointerUp={() => { drawing.current = false; last.current = null; commit(); }} />
    <div className="row" style={{ marginTop: 6 }}>
      <button className="btn mini" onClick={() => { clear(); sim.switchSample(sim.activeSampleIndex); }}>Clear</button>
      <span className="muted" style={{ fontSize: 12 }}>{sim.drawn ? 'Your drawing is the input.' : 'Showing a gallery example. Draw to use your own.'}</span>
    </div>
    <p>Draw one digit, large and centred. The prediction updates when you lift the pen. For keyboard use, pick an example from the gallery or edit pixels on the right.</p>
  </div>;
}
