import { useEffect } from "react";
import { ChevronLeft, ChevronRight, Download, X } from "lucide-react";
import { CompareSlider } from "@/components/CompareSlider";
import type { Background } from "@/lib/background";

export interface ViewerItem {
  id: number;
  path: string;
  original: string;
  result: string;
}

/** Full-screen before/after view of one batch result; arrow keys move through the batch. */
export function Viewer({
  items,
  index,
  background,
  onIndex,
  onClose,
  onDownload,
}: {
  items: ViewerItem[];
  index: number;
  background: Background;
  onIndex: (i: number) => void;
  onClose: () => void;
  onDownload: (item: ViewerItem) => void;
}) {
  const it = items[index];
  const go = (d: number) => onIndex((index + d + items.length) % items.length);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowRight") go(1);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  if (!it) return null;
  const nav = "rounded-full bg-white/10 p-2 text-white hover:bg-white/25 disabled:opacity-30";
  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-black/90 backdrop-blur-sm" role="dialog" aria-modal="true" aria-label={it.path}>
      <div className="flex shrink-0 items-center gap-3 px-4 py-2 text-sm text-white">
        <span className="truncate font-medium" title={it.path}>
          {it.path}
        </span>
        <span className="shrink-0 text-white/60">
          {index + 1} / {items.length}
        </span>
        <div className="ml-auto flex shrink-0 items-center gap-2">
          <button type="button" onClick={() => onDownload(it)} className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 font-medium hover:bg-primary-strong">
            <Download className="size-4" /> Tải ảnh này
          </button>
          <button type="button" onClick={onClose} className={nav} aria-label="Đóng">
            <X className="size-5" />
          </button>
        </div>
      </div>
      <div className="relative min-h-0 flex-1">
        <div className="absolute inset-x-16 inset-y-3 flex items-center justify-center [container-type:size]">
          <CompareSlider key={it.id} before={it.original} after={it.result} background={background} />
        </div>
        <button type="button" disabled={items.length < 2} onClick={() => go(-1)} className={`absolute top-1/2 left-3 -translate-y-1/2 ${nav}`} aria-label="Ảnh trước">
          <ChevronLeft className="size-6" />
        </button>
        <button type="button" disabled={items.length < 2} onClick={() => go(1)} className={`absolute top-1/2 right-3 -translate-y-1/2 ${nav}`} aria-label="Ảnh sau">
          <ChevronRight className="size-6" />
        </button>
      </div>
    </div>
  );
}
