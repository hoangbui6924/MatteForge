import clsx from "clsx";
import { PRESETS, sameBackground, normalizeHex, type Background } from "@/lib/background";

interface Props {
  value: Background;
  onChange: (bg: Background) => void;
}

export function BackgroundPicker({ value, onChange }: Props) {
  const custom = value.kind === "color" && !PRESETS.some((p) => sameBackground(p.bg, value));

  return (
    <div className="grid grid-cols-2 gap-1.5">
      {PRESETS.map((p) => (
        <button
          key={p.label}
          type="button"
          onClick={() => onChange(p.bg)}
          className={clsx(
            "inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-[13px] transition",
            sameBackground(p.bg, value) ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
          )}
        >
          <Swatch bg={p.bg} />
          {p.label}
        </button>
      ))}
      <label
        className={clsx(
          "inline-flex cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1.5 text-[13px] transition",
          custom ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
        )}
      >
        <input
          type="color"
          className="size-4 shrink-0 cursor-pointer rounded border-0 bg-transparent p-0"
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
    <span className="checkerboard size-4 shrink-0 rounded border border-border" />
  ) : (
    <span className="size-4 shrink-0 rounded border border-border" style={{ backgroundColor: bg.color }} />
  );
}
