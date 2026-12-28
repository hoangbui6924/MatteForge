import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { Gauge, Sparkles } from "lucide-react";
import { useState } from "react";
import { getHealth, type Device } from "@/api";
import { Group } from "@/components/Workspace";

const KEY = "matteforge.model";

/** Model chosen by the user (kept across tabs and reloads), falling back to the server default. */
export function useModelChoice(): [string | undefined, (id: string) => void] {
  const { data } = useQuery({ queryKey: ["health"], queryFn: getHealth, refetchInterval: 10_000 });
  const [stored, setStored] = useState<string | null>(() => localStorage.getItem(KEY));
  const ids = data?.models?.map((m) => m.id) ?? [];
  const value = stored && ids.includes(stored) ? stored : ids[0];
  const set = (id: string) => {
    localStorage.setItem(KEY, id);
    setStored(id);
  };
  return [value, set];
}

/** Rough seconds per image, for progress hints: medians on 20 DIS-VD photos (~5 MP) on the test
 * machine (RTX 3060 Laptop, Ryzen 7 5800H), cutout with decontamination; see docs/results/speed. */
export function secondsPerImage(device: Device | null | undefined, model: string | undefined): number {
  const gpu = device === "cuda" || device === "directml";
  if (model === "fast") return gpu ? 0.6 : 1.7;
  return gpu ? 0.9 : 5.4;
}

/** "khoảng 10 giây" / "khoảng 3 phút", never less than 5 seconds. */
export function formatEstimate(seconds: number): string {
  if (seconds < 60) return `khoảng ${Math.max(5, Math.round(seconds / 5) * 5)} giây`;
  return `khoảng ${Math.round(seconds / 60)} phút`;
}

export function ModelPicker({ value, onChange, disabled }: { value?: string; onChange: (id: string) => void; disabled?: boolean }) {
  const { data } = useQuery({ queryKey: ["health"], queryFn: getHealth, refetchInterval: 10_000 });
  const models = data?.models ?? [];
  if (models.length < 2) return null;
  return (
    <Group label="Mô hình">
      <div className="grid gap-1.5 text-sm">
      {models.map((m) => {
        const Icon = m.id === "fast" ? Gauge : Sparkles;
        return (
          <button
            key={m.id}
            type="button"
            disabled={disabled}
            onClick={() => onChange(m.id)}
            title={m.id === "fast" ? "Đầu vào 512 px: nhanh hơn khoảng 4 lần, viền kém chi tiết hơn" : "Đầu vào 1024 px: giữ chi tiết sợi tóc, viền mảnh"}
            className={clsx(
              "inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left transition disabled:opacity-50",
              value === m.id ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
            )}
          >
            <Icon className="size-4" /> {m.label}
          </button>
        );
      })}
      </div>
    </Group>
  );
}
