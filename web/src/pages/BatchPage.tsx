import { useState } from "react";
import { FileArchive, Trash2, X } from "lucide-react";
import clsx from "clsx";
import { runBatch, type BatchSummary } from "@/api";
import { BackgroundPicker } from "@/components/BackgroundPicker";
import { DropZone } from "@/components/DropZone";
import { Elapsed } from "@/components/Elapsed";
import { useModelReady } from "@/components/HealthBadge";
import { ModelPicker, secondsPerImage, useModelChoice } from "@/components/ModelPicker";
import { TRANSPARENT, toParam, type Background } from "@/lib/background";
import { formatBytes, saveBlob } from "@/lib/download";

export function BatchPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [bg, setBg] = useState<Background>(TRANSPARENT);
  const [output, setOutput] = useState<"cutout" | "mask">("cutout");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<BatchSummary | null>(null);
  const [uploaded, setUploaded] = useState(0);
  const [model, setModel] = useModelChoice();
  const { device } = useModelReady();

  const add = (more: File[]) => {
    const seen = new Set(files.map((f) => `${f.name}:${f.size}`));
    setFiles([...files, ...more.filter((f) => !seen.has(`${f.name}:${f.size}`))]);
    setSummary(null);
  };

  async function run() {
    setBusy(true);
    setError(null);
    setSummary(null);
    setUploaded(0);
    try {
      const r = await runBatch(files, toParam(bg), output, model, setUploaded);
      saveBlob(r.blob, "matteforge.zip");
      setSummary(r.summary);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const total = files.reduce((n, f) => n + f.size, 0);

  return (
    <div className="space-y-5">
      <DropZone multiple compact={files.length > 0} disabled={busy} onFiles={add} />

      {files.length > 0 && (
        <>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
            <BackgroundPicker value={bg} onChange={setBg} />
            <ModelPicker value={model} onChange={setModel} disabled={busy} />
            <div className="flex items-center gap-2 text-sm">
              <span className="font-medium text-fg-muted">Xuất:</span>
              {(["cutout", "mask"] as const).map((o) => (
                <button
                  key={o}
                  type="button"
                  onClick={() => setOutput(o)}
                  className={clsx(
                    "rounded-lg border px-3 py-1.5 transition",
                    output === o ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
                  )}
                >
                  {o === "cutout" ? "Ảnh đã tách nền" : "Mặt nạ đen trắng"}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-hidden rounded-xl border border-border bg-surface">
            <div className="flex items-center justify-between border-b border-border px-4 py-2 text-sm text-fg-muted">
              <span>
                {files.length} ảnh · {formatBytes(total)}
              </span>
              <button type="button" disabled={busy} onClick={() => setFiles([])} className="inline-flex items-center gap-1 hover:text-danger disabled:opacity-50">
                <Trash2 className="size-4" /> Xóa hết
              </button>
            </div>
            <ul className="max-h-72 divide-y divide-border overflow-y-auto">
              {files.map((f, i) => (
                <li key={`${f.name}:${f.size}`} className="flex items-center justify-between px-4 py-2 text-sm">
                  <span className="truncate">{f.name}</span>
                  <span className="flex shrink-0 items-center gap-3 text-fg-muted">
                    {formatBytes(f.size)}
                    <button type="button" disabled={busy} onClick={() => setFiles(files.filter((_, j) => j !== i))} className="hover:text-danger disabled:opacity-50" aria-label={`Bỏ ${f.name}`}>
                      <X className="size-4" />
                    </button>
                  </span>
                </li>
              ))}
            </ul>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              disabled={busy}
              onClick={run}
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 font-medium text-white hover:bg-primary-strong disabled:opacity-50"
            >
              <FileArchive className="size-5" /> Xử lý {files.length} ảnh và tải file zip
            </button>
            {busy && <Elapsed label={uploaded < 1 ? "Đang tải ảnh lên" : "Đang xử lý"} />}
          </div>
          {busy && (
            <div className="space-y-1.5">
              <div className="h-2 overflow-hidden rounded-full bg-border" role="progressbar" aria-valuenow={Math.round(uploaded * 100)}>
                <div className={clsx("h-full rounded-full bg-primary transition-all", uploaded >= 1 && "animate-pulse")} style={{ width: `${Math.round(uploaded * 100)}%` }} />
              </div>
              <p className="text-sm text-fg-muted">
                {uploaded < 1
                  ? `Đã tải lên ${Math.round(uploaded * 100)}%`
                  : `Máy chủ đang xử lý ${files.length} ảnh, ước tính khoảng ${Math.max(1, Math.round((files.length * secondsPerImage(device, model)) / 60))} phút trên ${device === "cpu" ? "CPU" : "GPU"}. Giữ nguyên trang này cho tới khi file zip được tải về.`}
              </p>
            </div>
          )}
          {error && <p className="rounded-lg bg-danger-soft px-4 py-3 text-sm text-danger">{error}</p>}
          {summary && (
            <p className={clsx("rounded-lg px-4 py-3 text-sm", summary.failed ? "bg-warning-soft text-warning" : "bg-success-soft text-success")}>
              Xong {summary.ok} ảnh{summary.failed ? `, lỗi ${summary.failed} ảnh (xem loi.txt trong file zip)` : ""}.
            </p>
          )}
        </>
      )}
    </div>
  );
}
