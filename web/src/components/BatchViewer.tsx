import { useEffect } from "react";
import { ChevronLeft, ChevronRight, CircleAlert, Download, LoaderCircle } from "lucide-react";
import { Compare, type CompareMode } from "@/components/Compare";
import type { Background } from "@/lib/background";

export interface SplitItem {
  id: number;
  path: string;
  original: string;
  /** URL of the result; missing while the photo waits, runs or failed */
  result?: string;
  status: "queued" | "running" | "done" | "error";
  error?: string;
}

/**
 * One photo of the batch compared with its result (drag handle or two panes side by side), with
 * a bar under it to move through the batch (also ← / → on the keyboard).
 */
export function BatchViewer({
  mode,
  items,
  index,
  background,
  resultLabel,
  onIndex,
  onDownload,
}: {
  mode: CompareMode;
  items: SplitItem[];
  index: number;
  background: Background;
  resultLabel: string;
  onIndex: (i: number) => void;
  onDownload: (item: SplitItem) => void;
}) {
  const it = items[index];
  const go = (d: number) => onIndex((index + d + items.length) % items.length);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowRight") go(1);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  if (!it) return null;
  const nav = "rounded-full border border-border bg-surface p-2 text-navy shadow-sm hover:border-primary hover:text-primary disabled:opacity-40";

  return (
    <div className="flex h-full flex-col">
      <div className="relative min-h-0 flex-1">
        <Compare
          mode={mode}
          original={it.original}
          result={it.status === "done" ? it.result : undefined}
          background={background}
          resultLabel={resultLabel}
          placeholder={
            <div className="flex flex-col items-center gap-2 text-sm text-fg-muted">
              {it.status === "running" && (
                <>
                  <LoaderCircle className="size-8 animate-spin text-primary" /> Đang xử lý…
                </>
              )}
              {it.status === "queued" && "Ảnh này chưa được xử lý."}
              {it.status === "error" && (
                <>
                  <CircleAlert className="size-8 text-danger" />
                  <span className="text-danger">{it.error ?? "Lỗi"}</span>
                </>
              )}
            </div>
          }
        />
      </div>

      {/* navigation under the frame */}
      <div className="relative flex shrink-0 flex-wrap items-center gap-3 border-t border-border bg-surface px-3 py-2">
        <div className="flex min-w-0 flex-1 items-center justify-center gap-3">
          <button type="button" onClick={() => go(-1)} disabled={items.length < 2} className={nav} aria-label="Ảnh trước">
            <ChevronLeft className="size-5" />
          </button>
          <div className="w-[min(40vw,26rem)] min-w-0 text-center">
            <div className="text-sm font-medium">
              {index + 1} / {items.length}
            </div>
            <div className="truncate text-xs text-fg-muted" title={it.path}>
              {it.path}
            </div>
          </div>
          <button type="button" onClick={() => go(1)} disabled={items.length < 2} className={nav} aria-label="Ảnh sau">
            <ChevronRight className="size-5" />
          </button>
        </div>
        <button
          type="button"
          disabled={it.status !== "done"}
          onClick={() => onDownload(it)}
          className="absolute right-3 inline-flex items-center gap-1.5 rounded-lg border border-border bg-surface px-3 py-1.5 text-sm hover:border-primary/60 disabled:opacity-50 max-md:static"
        >
          <Download className="size-4" /> Tải ảnh này
        </button>
      </div>
    </div>
  );
}
