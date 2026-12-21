// The current-layer frame of By layer mode: the layer's own rectangle, redrawn with a thick solid outline
// in the layer's role colour and a light tint (same position, size and corners as the layer box).
export function StageFrame({ x, y, w, h, color, rx = 12 }: { x: number; y: number; w: number; h: number; color: string; rx?: number; text?: string; compact?: boolean; tag?: string }) {
  return <g pointerEvents="none" className="stageFrame">
    <rect x={x} y={y} width={w} height={h} rx={rx} fill={color} fillOpacity={0.1} />
    <rect x={x} y={y} width={w} height={h} rx={rx} fill="none" stroke={color} strokeWidth={5} strokeLinejoin="round" />
  </g>;
}
