import { useEffect, useRef, useState } from "react";
import { FileArchive, Trash2, X } from "lucide-react";
import clsx from "clsx";
import { runBatch, type BatchSummary } from "@/api";
import { BackgroundPicker } from "@/components/BackgroundPicker";
import { DropZone } from "@/components/DropZone";
import { Elapsed } from "@/components/Elapsed";
import { useModelReady } from "@/components/HealthBadge";
import { formatEstimate, ModelPicker, secondsPerImage, useModelChoice } from "@/components/ModelPicker";
import { Facts, Group, Workspace } from "@/components/Workspace";
import { TRANSPARENT, toParam, type Background } from "@/lib/background";
import { formatBytes, saveBlob } from "@/lib/download";

/** A queued photo and the object URL of its thumbnail. */
interface Item {
  file: File;
  url: string;
}

const key = (f: File) => `${f.name}:${f.size}`;

export function BatchPage() {
  const [items, setItems] = useState<Item[]>([]);
  const [bg, setBg] = useState<Background>(TRANSPARENT);
  const [output, setOutput] = useState<"cutout" | "mask">("cutout");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<BatchSummary | null>(null);
  const [uploaded, setUploaded] = useState(0);
  const [model, setModel] = useModelChoice();
  const { device } = useModelReady();

  // revoke every thumbnail URL when the page goes away
  const live = useRef(items);
  live.current = items;
  useEffect(() => () => live.current.forEach((it) => URL.revokeObjectURL(it.url)), []);

  const add = (more: File[]) => {
    const seen = new Set(items.map((it) => key(it.file)));
    const fresh = more.filter((f) => !seen.has(key(f)) && (seen.add(key(f)), true));
    setItems([...items, ...fresh.map((file) => ({ file, url: URL.createObjectURL(file) }))]);
    setSummary(null);
  };
  const remove = (gone: Item[]) => {
    gone.forEach((it) => URL.revokeObjectURL(it.url));
    setItems(items.filter((it) => !gone.includes(it)));
    setSummary(null);
  };

  async function run() {
    setBusy(true);
    setError(null);
    setSummary(null);
    setUploaded(0);
    try {
      const r = await runBatch(
        items.map((it) => it.file),
        toParam(bg),
        output,
        model,
        setUploaded,
      );
      saveBlob(r.blob, "matteforge.zip");
      setSummary(r.summary);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const n = items.length;
  const total = items.reduce((s, it) => s + it.file.size, 0);

  const side = (
    <>
      <Group label="Nền">
        <BackgroundPicker value={bg} onChange={setBg} />
      </Group>
      <ModelPicker value={model} onChange={setModel} disabled={busy} />
      <Group label="Xuất">
        <div className="grid grid-cols-2 gap-1.5 text-[13px]">
          {(["cutout", "mask"] as const).map((o) => (
            <button
              key={o}
              type="button"
              onClick={() => setOutput(o)}
              className={clsx(
                "rounded-lg border px-2 py-1.5 transition",
                output === o ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
              )}
            >
              {o === "cutout" ? "Ảnh tách nền" : "Mặt nạ"}
            </button>
          ))}
        </div>
      </Group>
      <Group label="Xử lý">
        {n > 0 && <Facts rows={[["Số ảnh", String(n)], ["Dung lượng", formatBytes(total)]]} />}
        <button
          type="button"
          disabled={busy || n === 0}
          onClick={run}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primary-strong disabled:opacity-50"
        >
          <FileArchive className="size-4" /> {n > 0 ? `Xử lý ${n} ảnh, tải file zip` : "Chưa chọn ảnh"}
        </button>
        {busy && (
          <div className="space-y-1.5 pt-1">
            <Elapsed label={uploaded < 1 ? "Đang tải ảnh lên" : "Đang xử lý"} />
            <div className="h-1.5 overflow-hidden rounded-full bg-border" role="progressbar" aria-valuenow={Math.round(uploaded * 100)}>
              <div className={clsx("h-full rounded-full bg-primary transition-all", uploaded >= 1 && "animate-pulse")} style={{ width: `${Math.round(uploaded * 100)}%` }} />
            </div>
            <p className="text-xs text-fg-muted">
              {uploaded < 1
                ? `Đã tải lên ${Math.round(uploaded * 100)}%`
                : `Ước tính ${formatEstimate(n * secondsPerImage(device, model))} trên ${device === "cpu" ? "CPU" : "GPU"}. Giữ nguyên trang này tới khi file zip được tải về.`}
            </p>
          </div>
        )}
        {error && <p className="rounded-lg bg-danger-soft px-3 py-2 text-sm text-danger">{error}</p>}
        {summary && (
          <p className={clsx("rounded-lg px-3 py-2 text-sm", summary.failed ? "bg-warning-soft text-warning" : "bg-success-soft text-success")}>
            Xong {summary.ok} ảnh{summary.failed ? `, lỗi ${summary.failed} ảnh (xem loi.txt trong file zip)` : ""}.
          </p>
        )}
      </Group>
    </>
  );

  return (
    <Workspace side={side}>
      {n === 0 ? (
        <div className="absolute inset-3">
          <DropZone multiple disabled={busy} onFiles={add} />
        </div>
      ) : (
        <div className="absolute inset-0 flex flex-col">
          <div className="flex shrink-0 items-center justify-between border-b border-border bg-surface px-3 py-1.5 text-sm text-fg-muted">
            <span>
              {n} ảnh · {formatBytes(total)}
            </span>
            <button type="button" disabled={busy} onClick={() => remove(items)} className="inline-flex items-center gap-1 hover:text-danger disabled:opacity-50">
              <Trash2 className="size-4" /> Xóa hết
            </button>
          </div>
          <ul className="grid min-h-0 flex-1 auto-rows-min grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2 overflow-y-auto p-3">
            <li>
              <DropZone multiple variant="tile" disabled={busy} onFiles={add} />
            </li>
            {items.map((it) => (
              <li key={key(it.file)} className="group relative aspect-square overflow-hidden rounded-lg bg-surface ring-1 ring-border">
                <img src={it.url} alt={it.file.name} loading="lazy" decoding="async" className="size-full object-cover" />
                <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 bg-black/55 px-2 py-1 text-xs text-white">
                  <span className="truncate" title={it.file.name}>
                    {it.file.name}
                  </span>
                  <span className="shrink-0 opacity-80">{formatBytes(it.file.size)}</span>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => remove([it])}
                  aria-label={`Bỏ ${it.file.name}`}
                  className="absolute top-1.5 right-1.5 rounded-full bg-black/55 p-1 text-white opacity-0 transition group-hover:opacity-100 hover:bg-danger focus:opacity-100 disabled:hidden"
                >
                  <X className="size-3.5" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Workspace>
  );
}
