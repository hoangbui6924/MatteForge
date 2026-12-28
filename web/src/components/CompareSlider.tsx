import { useCallback, useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";
import type { Background } from "@/lib/background";

interface Props {
  before: string;
  after: string;
  background: Background;
}

/**
 * Original on the left, cutout on the right; drag the handle to compare.
 * The parent must be a size container (`[container-type:size]`): the picture is scaled up or
 * down to the largest size that fits it, so a photo of any shape fills the free space.
 */
export function CompareSlider({ before, after, background }: Props) {
  const [pos, setPos] = useState(50);
  const [ratio, setRatio] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);

  const move = useCallback((clientX: number) => {
    const r = box.current?.getBoundingClientRect();
    if (r) setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  }, []);

  const fit = ratio
    ? { aspectRatio: ratio, width: `min(100cqw, ${ratio} * 100cqh)` }
    : { maxWidth: "100cqw", maxHeight: "100cqh" };

  return (
    <div
      ref={box}
      style={fit}
      className="relative cursor-ew-resize touch-none overflow-hidden rounded-lg shadow-sm ring-1 ring-border select-none"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => e.buttons === 1 && move(e.clientX)}
    >
      {/* the cutout sets the size; the original is laid over it and clipped */}
      <div
        className={background.kind === "transparent" ? "checkerboard h-full" : "h-full"}
        style={background.kind === "color" ? { backgroundColor: background.color } : undefined}
      >
        <img
          src={after}
          alt="Ảnh đã tách nền"
          draggable={false}
          onLoad={(e) => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
          className={ratio ? "block size-full" : "block max-h-[100cqh] max-w-full"}
        />
      </div>
      <img
        src={before}
        alt="Ảnh gốc"
        draggable={false}
        className="absolute inset-0 size-full object-contain"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
      />
      <div className="pointer-events-none absolute inset-y-0" style={{ left: `${pos}%` }}>
        <div className="h-full w-0.5 -translate-x-1/2 bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.25)]" />
        <div className="absolute top-1/2 left-0 flex size-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-navy shadow-md">
          <MoveHorizontal className="size-5" />
        </div>
      </div>
      <span className="pointer-events-none absolute top-2 left-2 rounded bg-black/55 px-2 py-0.5 text-xs text-white">Gốc</span>
      <span className="pointer-events-none absolute top-2 right-2 rounded bg-black/55 px-2 py-0.5 text-xs text-white">Đã tách nền</span>
    </div>
  );
}
