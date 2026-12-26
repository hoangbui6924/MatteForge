import clsx from "clsx";
import { PRESETS, sameBackground, normalizeHex, type Background } from "@/lib/background";

interface Props {
  value: Background;
  onChange: (bg: Background) => void;
}

export function BackgroundPicker({ value, onChange }: Props) {
  const custom = value.kind === "color" && !PRESETS.some((p) => sameBackground(p.bg, value));

  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="mr-1 text-sm font-medium text-fg-muted">Nền:</span>
      {PRESETS.map((p) => (
        <button
          key={p.label}
          type="button"
          onClick={() => onChange(p.bg)}
          className={clsx(
            "inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-sm transition",
            sameBackground(p.bg, value) ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
          )}
        >
          <Swatch bg={p.bg} />
          {p.label}
        </button>
      ))}
      <label
        className={clsx(
          "inline-flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-sm transition",
          custom ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
        )}
      >
        <input
          type="color"
          className="size-5 cursor-pointer rounded border-0 bg-transparent p-0"
          value={value.kind === "color" ? normalizeHex(value.color) : "#ffffff"}
          onChange={(e) => onChange({ kind: "color", color: e.target.value })}
        />
        Màu khác
      </label>
    </div>
  );
}

function Swatch({ bg }: { bg: Background }) {
  return bg.kind === "transparent" ? (
    <span className="checkerboard size-4 rounded border border-border" />
  ) : (
    <span className="size-4 rounded border border-border" style={{ backgroundColor: bg.color }} />
  );
}
