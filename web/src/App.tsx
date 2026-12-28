import { useState } from "react";
import { Images, Image as ImageIcon } from "lucide-react";
import clsx from "clsx";
import { HealthBadge } from "@/components/HealthBadge";
import { BatchPage } from "@/pages/BatchPage";
import { SinglePage } from "@/pages/SinglePage";

type Tab = "single" | "batch";

export function App() {
  const [tab, setTab] = useState<Tab>("single");

  return (
    <div className="flex h-dvh flex-col">
      {/* one slim bar: brand, tabs, server status */}
      <header className="flex shrink-0 flex-wrap items-center gap-x-5 gap-y-2 border-b border-border bg-surface px-4 py-2">
        <div className="flex items-center gap-2.5">
          <img src="/favicon.svg" alt="" className="size-7" />
          <div className="leading-tight">
            <h1 className="text-base font-bold text-navy">MatteForge-RS</h1>
            <p className="hidden text-xs text-fg-muted lg:block">Tách nền ảnh độ phân giải cao · lõi Rust + BiRefNet</p>
          </div>
        </div>
        <nav className="inline-flex rounded-lg bg-muted p-0.5">
          {(
            [
              ["single", "Một ảnh", ImageIcon],
              ["batch", "Hàng loạt", Images],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={clsx(
                "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition",
                tab === id ? "bg-primary text-white shadow-sm" : "text-fg-muted hover:text-fg",
              )}
            >
              <Icon className="size-4" /> {label}
            </button>
          ))}
        </nav>
        <div className="ml-auto">
          <HealthBadge />
        </div>
      </header>

      <main className="min-h-0 flex-1 overflow-y-auto md:overflow-hidden">
        {/* keep both mounted so switching tabs does not lose work in progress */}
        <div hidden={tab !== "single"} className="h-full">
          <SinglePage />
        </div>
        <div hidden={tab !== "batch"} className="h-full">
          <BatchPage />
        </div>
      </main>
    </div>
  );
}
