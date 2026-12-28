import { useState, useSyncExternalStore, type ReactNode } from "react";
import { Columns2, MoveHorizontal } from "lucide-react";
import clsx from "clsx";
import { CompareSlider } from "@/components/CompareSlider";
import type { Background } from "@/lib/background";

/** How a result is shown next to its original: one picture with a drag handle, or two side by side. */
export type CompareMode = "slider" | "split";

const KEY = "matteforge.compare";
const listeners = new Set<() => void>();
const read = (): CompareMode => (localStorage.getItem(KEY) === "split" ? "split" : "slider");

/** Shared by both pages and kept across reloads. */
export function useCompareMode(): [CompareMode, (m: CompareMode) => void] {
  const mode = useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    read,
    () => "slider" as CompareMode,
  );
  const set = (m: CompareMode) => {
    localStorage.setItem(KEY, m);
    listeners.forEach((l) => l());
  };
  return [mode, set];
}

export const COMPARE_MODES = [
  ["slider", "Kéo so sánh", MoveHorizontal],
  ["split", "Trước / sau", Columns2],
] as const;

interface Props {
  mode: CompareMode;
  original: string;
  /** missing while the photo is waiting, running or failed */
  result?: string;
  background: Background;
  resultLabel: string;
  /** shown in place of the result when there is none yet */
  placeholder?: ReactNode;
}

/** Fills its (positioned) parent with the original and the result, in the chosen mode. */
export function Compare({ mode, original, result, background, resultLabel, placeholder }: Props) {
  if (mode === "split") {
    return (
      <div className="absolute inset-0 flex gap-3 p-3">
        <Pane label="Ảnh gốc">
          <Fit key={original} src={original} alt="Ảnh gốc" />
        </Pane>
        <Pane label={resultLabel}>
          {result ? <Fit key={result} src={result} alt={resultLabel} background={background} /> : <div className="px-6 text-center">{placeholder}</div>}
        </Pane>
      </div>
    );
  }
  return (
    <div className="absolute inset-3 flex items-center justify-center [container-type:size]">
      {result ? (
        <CompareSlider key={original} before={original} after={result} background={background} />
      ) : (
        <>
          <Fit key={original} src={original} alt="Ảnh gốc" dim />
          {placeholder && <div className="absolute rounded-xl bg-surface/95 px-5 py-3 text-center shadow-md">{placeholder}</div>}
        </>
      )}
    </div>
  );
}

function Pane({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1.5">
      <div className="text-xs font-semibold tracking-wide text-fg-muted uppercase">{label}</div>
      <div className="relative min-h-0 flex-1 rounded-lg bg-muted/60">
        <div className="absolute inset-2 flex items-center justify-center [container-type:size]">{children}</div>
      </div>
    </div>
  );
}

/** Picture scaled to the largest size that fits the size container around it. */
function Fit({ src, alt, background, dim }: { src: string; alt: string; background?: Background; dim?: boolean }) {
  const [ratio, setRatio] = useState<number | null>(null);
  const fit = ratio ? { aspectRatio: ratio, width: `min(100cqw, ${ratio} * 100cqh)` } : { maxWidth: "100cqw", maxHeight: "100cqh" };
  return (
    <div
      style={{ ...fit, ...(background?.kind === "color" ? { backgroundColor: background.color } : {}) }}
      className={clsx("overflow-hidden rounded-md shadow-sm ring-1 ring-border", background?.kind === "transparent" && "checkerboard", dim && "opacity-40")}
    >
      <img
        src={src}
        alt={alt}
        draggable={false}
        onLoad={(e) => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
        className={ratio ? "block size-full" : "block max-h-[100cqh] max-w-full"}
      />
    </div>
  );
}

/** Two-button switch between the compare modes. */
export function CompareModePicker({ value, onChange }: { value: CompareMode; onChange: (m: CompareMode) => void }) {
  return (
    <div className="grid grid-cols-2 gap-1.5 text-[13px]">
      {COMPARE_MODES.map(([m, label, Icon]) => (
        <button
          key={m}
          type="button"
          onClick={() => onChange(m)}
          className={clsx(
            "inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 transition",
            value === m ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
          )}
        >
          <Icon className="size-4" /> {label}
        </button>
      ))}
    </div>
  );
}
