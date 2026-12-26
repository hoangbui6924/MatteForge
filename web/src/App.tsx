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
    <div className="min-h-screen">
      <header className="border-b border-border bg-surface">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-5 py-4">
          <div className="flex items-center gap-3">
            <img src="/favicon.svg" alt="" className="size-9" />
            <div>
              <h1 className="text-lg font-bold text-navy">MatteForge-RS</h1>
              <p className="text-sm text-fg-muted">Tách nền ảnh độ phân giải cao · lõi Rust + BiRefNet</p>
            </div>
          </div>
          <HealthBadge />
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-5 py-6">
        <nav className="mb-6 inline-flex rounded-lg border border-border bg-surface p-1">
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
                "inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition",
                tab === id ? "bg-primary text-white" : "text-fg-muted hover:text-fg",
              )}
            >
              <Icon className="size-4" /> {label}
            </button>
          ))}
        </nav>

        {/* keep both mounted so switching tabs does not lose work in progress */}
        <div hidden={tab !== "single"}>
          <SinglePage />
        </div>
        <div hidden={tab !== "batch"}>
          <BatchPage />
        </div>
      </main>
    </div>
  );
}
