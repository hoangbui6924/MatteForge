import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useDropzone } from "react-dropzone";
import { CircleAlert, FileArchive, FolderDown, FolderOpen, ImagePlus, LayoutGrid, LoaderCircle, Play, Square, Trash2, X } from "lucide-react";
import clsx from "clsx";
import { getHealth, getMask, removeBackground } from "@/api";
import { BackgroundPicker } from "@/components/BackgroundPicker";
import { DropZone } from "@/components/DropZone";
import { Elapsed } from "@/components/Elapsed";
import { FolderButton } from "@/components/FolderButton";
import { ModelPicker, useModelChoice } from "@/components/ModelPicker";
import { BatchViewer, type SplitItem } from "@/components/BatchViewer";
import { COMPARE_MODES, useCompareMode } from "@/components/Compare";
import { Facts, Group, Workspace } from "@/components/Workspace";
import { TRANSPARENT, flattenOnColor, type Background } from "@/lib/background";
import { formatBytes, saveBlob } from "@/lib/download";
import { canSaveToFolder, commonFolder, isImage, outputName, relPath, saveToFolder } from "@/lib/files";
import { makeZip } from "@/lib/zip";

type Status = "queued" | "running" | "done" | "error";

/** A photo of the batch: its thumbnail and, once processed, the result kept in the browser. */
interface Item {
  id: number;
  file: File;
  path: string;
  url: string;
  status: Status;
  result?: { blob: Blob; url: string };
  error?: string;
}

type Output = "cutout" | "mask";

const SIDE_BTN = "inline-flex w-full items-center justify-center gap-2 rounded-lg border border-border bg-surface px-3 py-1.5 text-sm hover:border-primary/60 disabled:opacity-50";
const BAR_BTN = "inline-flex items-center gap-1 hover:text-primary-strong disabled:opacity-50";

export function BatchPage() {
  const [items, setItems] = useState<Item[]>([]);
  const [bg, setBg] = useState<Background>(TRANSPARENT);
  const [output, setOutput] = useState<Output>("cutout");
  const [model, setModel] = useModelChoice();
  const { data: health } = useQuery({ queryKey: ["health"], queryFn: getHealth, refetchInterval: 10_000 });
  const [busy, setBusy] = useState(false);
  const [started, setStarted] = useState(0);
  const [saving, setSaving] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  // after a run the work area shows one photo before/after; "grid" shows the whole batch
  const [mode, setMode] = useState<"grid" | "split">("grid");
  const [compare, setCompare] = useCompareMode();
  const [cur, setCur] = useState(0);
  const abort = useRef<AbortController | null>(null);
  const nextId = useRef(1);

  // free every object URL when the page goes away
  const live = useRef(items);
  live.current = items;
  useEffect(() => () => live.current.forEach(revoke), []);

  const patch = (id: number, p: Partial<Item>) => setItems((all) => all.map((it) => (it.id === id ? { ...it, ...p } : it)));

  const add = (files: File[]) => {
    const seen = new Set(items.map((it) => `${it.path}:${it.file.size}`));
    const fresh: Item[] = [];
    for (const file of files.filter(isImage)) {
      const path = relPath(file);
      const k = `${path}:${file.size}`;
      if (seen.has(k)) continue;
      seen.add(k);
      fresh.push({ id: nextId.current++, file, path, url: URL.createObjectURL(file), status: "queued" });
    }
    setItems((all) => [...all, ...fresh]);
    setNotice(fresh.length === 0 && files.length > 0 ? { ok: false, text: "Không có ảnh mới (JPEG, PNG, WebP) để thêm." } : null);
  };

  const remove = (gone: Item[]) => {
    gone.forEach(revoke);
    const ids = new Set(gone.map((g) => g.id));
    setItems((all) => all.filter((it) => !ids.has(it.id)));
    setNotice(null);
  };

  /** A new model or output type makes the old results stale. */
  const restart = () =>
    setItems((all) =>
      all.map((it) => {
        if (it.result) URL.revokeObjectURL(it.result.url);
        return { ...it, status: "queued", result: undefined, error: undefined };
      }),
    );

  async function run() {
    const todo = items.filter((it) => it.status !== "done");
    if (todo.length === 0) return;
    const ctrl = new AbortController();
    abort.current = ctrl;
    const t0 = Date.now();
    setBusy(true);
    setStarted(t0);
    setNotice(null);
    setMode("grid"); // watch the results come in
    setItems((all) => all.map((it) => (it.status === "error" ? { ...it, status: "queued", error: undefined } : it)));

    // as many requests at once as the server runs in parallel: results arrive one by one
    let next = 0;
    let failed = 0;
    const worker = async () => {
      while (!ctrl.signal.aborted && next < todo.length) {
        const it = todo[next++];
        patch(it.id, { status: "running" });
        try {
          const r = output === "mask" ? await getMask(it.file, model, ctrl.signal) : await removeBackground(it.file, "transparent", model, ctrl.signal);
          patch(it.id, { status: "done", result: { blob: r.blob, url: URL.createObjectURL(r.blob) } });
        } catch (e) {
          if (ctrl.signal.aborted) patch(it.id, { status: "queued" });
          else {
            failed++;
            patch(it.id, { status: "error", error: (e as Error).message });
          }
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(Math.max(1, health?.jobs ?? 2), todo.length) }, worker));
    setBusy(false);
    if (todo.length > failed) {
      // show the first photo of this run side by side
      setCur(Math.max(0, items.findIndex((it) => it.id === todo[0].id)));
      setMode("split");
    }
    if (!ctrl.signal.aborted) {
      const secs = ((Date.now() - t0) / 1000).toFixed(1);
      setNotice(
        failed
          ? { ok: false, text: `Xong ${todo.length - failed} ảnh, lỗi ${failed} ảnh (rê chuột lên ảnh lỗi để xem lý do). Bấm Xử lý để thử lại.` }
          : { ok: true, text: `Xong ${todo.length} ảnh trong ${secs} s. Dùng mũi tên dưới khung để xem các ảnh khác.` },
      );
    }
  }
  const done = items.filter((it) => it.status === "done");
  const failed = items.filter((it) => it.status === "error").length;
  const pending = items.length - done.length;
  const total = items.reduce((s, it) => s + it.file.size, 0);

  /** Results with their final names and, for a color background, painted on it. */
  async function* results() {
    const used = new Set<string>();
    for (const it of done) {
      const blob = output === "cutout" && bg.kind === "color" ? await flattenOnColor(it.result!.blob, bg.color) : it.result!.blob;
      yield { name: outputName(it.path, used), blob };
    }
  }

  async function downloadZip() {
    setSaving("Đang tạo file zip");
    setNotice(null);
    try {
      const entries = [];
      for await (const e of results()) entries.push(e);
      const folder = commonFolder(done.map((it) => it.path));
      saveBlob(await makeZip(entries), `${folder ?? "matteforge"}-${output === "mask" ? "mat-na" : "tach-nen"}.zip`);
    } catch (e) {
      setNotice({ ok: false, text: (e as Error).message });
    } finally {
      setSaving(null);
    }
  }

  async function writeFolder() {
    setNotice(null);
    try {
      const ok = await saveToFolder(results(), (n) => setSaving(`Đang lưu ${n}/${done.length}`));
      if (ok) setNotice({ ok: true, text: `Đã lưu ${done.length} ảnh vào thư mục đã chọn.` });
    } catch (e) {
      setNotice({ ok: false, text: `Không lưu được: ${(e as Error).message}` });
    } finally {
      setSaving(null);
    }
  }

  async function downloadOne(v: SplitItem) {
    const it = done.find((d) => d.id === v.id);
    if (!it?.result) return;
    const blob = output === "cutout" && bg.kind === "color" ? await flattenOnColor(it.result.blob, bg.color) : it.result.blob;
    saveBlob(blob, outputName(it.path, new Set()).split("/").pop()!);
  }

  // the whole grid takes drops; the header buttons open the dialogs
  const dz = useDropzone({
    accept: { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"], "image/webp": [".webp"] },
    multiple: true,
    noClick: true,
    noKeyboard: true,
    disabled: busy,
    onDrop: add,
  });

  const finished = done.length + failed;
  const side = (
    <>
      <Group label="Nền">
        <BackgroundPicker value={bg} onChange={setBg} />
      </Group>
      <ModelPicker
        value={model}
        disabled={busy}
        onChange={(id) => {
          if (id !== model) restart();
          setModel(id);
        }}
      />
      <Group label="Xuất">
        <div className="grid grid-cols-2 gap-1.5 text-[13px]">
          {(["cutout", "mask"] as const).map((o) => (
            <button
              key={o}
              type="button"
              disabled={busy}
              onClick={() => {
                if (o !== output) restart();
                setOutput(o);
              }}
              className={clsx(
                "rounded-lg border px-2 py-1.5 transition disabled:opacity-50",
                output === o ? "border-primary bg-primary-soft text-primary-strong" : "border-border bg-surface hover:border-primary/60",
              )}
            >
              {o === "cutout" ? "Ảnh tách nền" : "Mặt nạ"}
            </button>
          ))}
        </div>
      </Group>
      <Group label="Xử lý">
        {items.length > 0 && (
          <Facts
            rows={[
              ["Số ảnh", `${items.length} · ${formatBytes(total)}`],
              ["Đã xong", `${done.length}${failed ? ` · lỗi ${failed}` : ""}`],
            ]}
          />
        )}
        {busy ? (
          <button type="button" onClick={() => abort.current?.abort()} className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-danger bg-surface px-3 py-2 text-sm font-medium text-danger hover:bg-danger-soft">
            <Square className="size-4" /> Dừng
          </button>
        ) : (
          <button
            type="button"
            disabled={pending === 0 || !!saving}
            onClick={run}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primary-strong disabled:opacity-50"
          >
            <Play className="size-4" /> {items.length === 0 ? "Chưa chọn ảnh" : pending === 0 ? "Đã xử lý hết" : `Xử lý ${pending} ảnh`}
          </button>
        )}
        {busy && (
          <div className="space-y-1.5 pt-1">
            <div className="h-1.5 overflow-hidden rounded-full bg-border" role="progressbar" aria-valuenow={finished} aria-valuemax={items.length}>
              <div className="h-full rounded-full bg-primary transition-all" style={{ width: `${(finished / Math.max(1, items.length)) * 100}%` }} />
            </div>
            <div className="flex items-center justify-between text-sm">
              <Elapsed label={`${finished}/${items.length}`} />
              {done.length > 0 && <span className="text-xs text-fg-muted">còn ~{eta(started, done.length, items.length - finished)}</span>}
            </div>
          </div>
        )}
        {notice && <p className={clsx("rounded-lg px-3 py-2 text-sm", notice.ok ? "bg-success-soft text-success" : "bg-warning-soft text-warning")}>{notice.text}</p>}
      </Group>
      {done.length > 0 && (
        <Group label={`Kết quả (${done.length} ảnh)`}>
          {canSaveToFolder() && (
            <button type="button" disabled={busy || !!saving} onClick={writeFolder} className={SIDE_BTN}>
              <FolderDown className="size-4" /> Lưu vào thư mục…
            </button>
          )}
          <button type="button" disabled={busy || !!saving} onClick={downloadZip} className={SIDE_BTN}>
            <FileArchive className="size-4" /> Tải file zip
          </button>
          {saving && <Elapsed label={saving} />}
        </Group>
      )}
    </>
  );

  const splitItems: SplitItem[] = items.map((it) => ({ id: it.id, path: it.path, original: it.url, result: it.result?.url, status: it.status, error: it.error }));
  const split = mode === "split" && !busy;

  return (
    <Workspace side={side}>
      {items.length === 0 ? (
        <div className="absolute inset-3">
          <DropZone multiple disabled={busy} onFiles={add} />
        </div>
      ) : (
        <div {...dz.getRootProps({ className: "absolute inset-0 flex flex-col outline-none" })}>
          <input {...dz.getInputProps()} />
          <div className="flex shrink-0 items-center gap-4 border-b border-border bg-surface px-3 py-1.5 text-sm text-fg-muted">
            <span className="mr-auto">
              {items.length} ảnh · {formatBytes(total)}
            </span>
            <div className="inline-flex rounded-md bg-muted p-0.5">
              {(
                [
                  ["grid", "Lưới ảnh", LayoutGrid],
                  ...COMPARE_MODES,
                ] as const
              ).map(([m, label, Icon]) => (
                <button
                  key={m}
                  type="button"
                  disabled={busy && m !== "grid"}
                  onClick={() => {
                    if (m === "grid") return setMode("grid");
                    setCompare(m);
                    setMode("split");
                  }}
                  className={clsx(
                    "inline-flex items-center gap-1 rounded px-2 py-0.5 transition disabled:opacity-50",
                    (m === "grid" ? !split : split && compare === m) ? "bg-surface text-primary-strong shadow-sm" : "hover:text-fg",
                  )}
                >
                  <Icon className="size-4" /> {label}
                </button>
              ))}
            </div>
            <button type="button" disabled={busy} onClick={dz.open} className={BAR_BTN}>
              <ImagePlus className="size-4" /> Thêm ảnh
            </button>
            <FolderButton onFiles={add} disabled={busy} className={BAR_BTN}>
              <FolderOpen className="size-4" /> Thêm thư mục
            </FolderButton>
            <button type="button" disabled={busy} onClick={() => remove(items)} className="inline-flex items-center gap-1 hover:text-danger disabled:opacity-50">
              <Trash2 className="size-4" /> Xóa hết
            </button>
          </div>
          {split ? (
            <div className="min-h-0 flex-1">
              <BatchViewer
                mode={compare}
                items={splitItems}
                index={Math.min(cur, items.length - 1)}
                background={bg}
                resultLabel={output === "mask" ? "Mặt nạ" : "Đã tách nền"}
                onIndex={setCur}
                onDownload={downloadOne}
              />
            </div>
          ) : (
            <ul className="grid min-h-0 flex-1 auto-rows-min grid-cols-[repeat(auto-fill,minmax(160px,1fr))] gap-2 overflow-y-auto p-3">
            {items.map((it, i) => (
              <Tile
                key={it.id}
                item={it}
                background={bg}
                busy={busy}
                onOpen={() => {
                  setCur(i);
                  setMode("split");
                }}
                onRemove={() => remove([it])}
              />
            ))}
          </ul>
          )}
          {dz.isDragActive && (
            <div className="pointer-events-none absolute inset-2 flex items-center justify-center rounded-xl border-2 border-dashed border-primary bg-primary-soft/80 text-lg font-medium text-primary-strong">
              Thả ảnh hoặc thư mục để thêm
            </div>
          )}
        </div>
      )}
    </Workspace>
  );
}

function Tile({ item, background, busy, onOpen, onRemove }: { item: Item; background: Background; busy: boolean; onOpen: () => void; onRemove: () => void }) {
  const done = item.status === "done" && item.result;
  return (
    <li className="group relative aspect-square overflow-hidden rounded-lg bg-surface ring-1 ring-border" title={item.error ?? item.path}>
      <button
        type="button"
        disabled={busy}
        onClick={onOpen}
        className={clsx("block size-full cursor-zoom-in disabled:cursor-default", done && background.kind === "transparent" && "checkerboard")}
        style={done && background.kind === "color" ? { backgroundColor: background.color } : undefined}
        aria-label={`Xem ${item.path}`}
      >
        {done ? (
          <img src={item.result!.url} alt={item.path} loading="lazy" decoding="async" className="size-full object-contain" />
        ) : (
          <img src={item.url} alt={item.path} loading="lazy" decoding="async" className={clsx("size-full object-cover", item.status !== "error" && "opacity-45")} />
        )}
      </button>
      {item.status === "running" && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <LoaderCircle className="size-8 animate-spin text-primary" />
        </div>
      )}
      <div
        className={clsx(
          "pointer-events-none absolute inset-x-0 bottom-0 flex items-center gap-1.5 px-2 py-1 text-xs text-white",
          item.status === "error" ? "bg-danger/85" : "bg-black/55",
        )}
      >
        {item.status === "error" && <CircleAlert className="size-3.5 shrink-0" />}
        <span className="truncate">{item.path}</span>
        <span className="ml-auto shrink-0 opacity-80">{formatBytes(item.file.size)}</span>
      </div>
      {!busy && (
        <button
          type="button"
          onClick={onRemove}
          aria-label={`Bỏ ${item.path}`}
          className="absolute top-1.5 right-1.5 rounded-full bg-black/55 p-1 text-white opacity-0 transition group-hover:opacity-100 hover:bg-danger focus:opacity-100"
        >
          <X className="size-3.5" />
        </button>
      )}
    </li>
  );
}

function revoke(it: Item) {
  URL.revokeObjectURL(it.url);
  if (it.result) URL.revokeObjectURL(it.result.url);
}

/** Time left from the pace so far: "12 s", "3 phút". */
function eta(started: number, done: number, left: number): string {
  const s = ((Date.now() - started) / 1000 / done) * left;
  return s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.round(s / 60)} phút`;
}
