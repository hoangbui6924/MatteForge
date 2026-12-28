import { useEffect, useRef, useState } from "react";
import { Download, RotateCcw, ScanLine } from "lucide-react";
import { getMask, removeBackground, type ImageResult } from "@/api";
import { BackgroundPicker } from "@/components/BackgroundPicker";
import { Compare, CompareModePicker, useCompareMode } from "@/components/Compare";
import { DropZone } from "@/components/DropZone";
import { Elapsed } from "@/components/Elapsed";
import { useModelReady } from "@/components/HealthBadge";
import { ModelPicker, useModelChoice } from "@/components/ModelPicker";
import { Facts, Group, Workspace } from "@/components/Workspace";
import { TRANSPARENT, flattenOnColor, type Background } from "@/lib/background";
import { formatBytes, saveBlob } from "@/lib/download";

const BTN = "inline-flex items-center justify-center gap-1.5 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-sm hover:border-primary/60 disabled:opacity-50";

export function SinglePage() {
  const { ready, error: modelError, device } = useModelReady();
  const [model, setModel] = useModelChoice();
  const [file, setFile] = useState<File | null>(null);
  const [original, setOriginal] = useState<string | null>(null);
  const [size, setSize] = useState<[number, number] | null>(null);
  const [result, setResult] = useState<(ImageResult & { url: string }) | null>(null);
  const [bg, setBg] = useState<Background>(TRANSPARENT);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const [compare, setCompare] = useCompareMode();

  // free object URLs when they are replaced
  useEffect(() => () => void (original && URL.revokeObjectURL(original)), [original]);
  useEffect(() => () => void (result && URL.revokeObjectURL(result.url)), [result]);

  async function start(f: File, withModel = model) {
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    if (f !== file) {
      setFile(f);
      const url = URL.createObjectURL(f);
      setOriginal(url);
      setSize(null);
      const probe = new Image();
      probe.onload = () => setSize([probe.naturalWidth, probe.naturalHeight]);
      probe.src = url;
    }
    setResult(null);
    setError(null);
    setBusy("Đang tách nền");
    try {
      // always ask for a transparent cutout: the background color is then only a preview
      const r = await removeBackground(f, "transparent", withModel, ctrl.signal);
      setResult({ ...r, url: URL.createObjectURL(r.blob) });
    } catch (e) {
      if (!ctrl.signal.aborted) setError((e as Error).message);
    } finally {
      if (abort.current === ctrl) setBusy(null);
    }
  }

  async function download() {
    if (!result) return;
    const blob = bg.kind === "color" ? await flattenOnColor(result.blob, bg.color) : result.blob;
    saveBlob(blob, result.filename);
  }

  async function downloadMask() {
    if (!file) return;
    setBusy("Đang tạo mặt nạ");
    setError(null);
    try {
      const m = await getMask(file, model);
      saveBlob(m.blob, m.filename);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  function reset() {
    abort.current?.abort();
    setFile(null);
    setOriginal(null);
    setSize(null);
    setResult(null);
    setError(null);
    setBusy(null);
  }

  const t = result?.timings;
  const side = (
    <>
      <Group label="Nền">
        <BackgroundPicker value={bg} onChange={setBg} />
      </Group>
      <Group label="Cách xem">
        <CompareModePicker value={compare} onChange={setCompare} />
      </Group>
      <ModelPicker
        value={model}
        disabled={!!busy}
        onChange={(id) => {
          setModel(id);
          if (file) void start(file, id); // show the same photo with the other model
        }}
      />
      <Group label="Tải về">
        <button
          type="button"
          disabled={!result}
          onClick={download}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primary-strong disabled:opacity-50"
        >
          <Download className="size-4" /> Tải PNG
        </button>
        <div className="grid grid-cols-2 gap-1.5">
          <button type="button" disabled={!file || !!busy} onClick={downloadMask} className={BTN}>
            <ScanLine className="size-4" /> Mặt nạ
          </button>
          <button type="button" disabled={!file} onClick={reset} className={BTN}>
            <RotateCcw className="size-4" /> Ảnh khác
          </button>
        </div>
      </Group>
      {file && (
        <Group label="Ảnh">
          <Facts
            rows={[
              ["Tệp", file.name],
              ["Dung lượng", formatBytes(file.size)],
              ...(size ? ([["Kích thước", `${size[0]} × ${size[1]}`]] as [string, string][]) : []),
            ]}
          />
        </Group>
      )}
      {t && (
        <Group label="Thời gian (ms)">
          <Facts
            rows={[
              ["Giải mã", t.decode_ms.toFixed(0)],
              ["Tiền xử lý", t.preprocess_ms.toFixed(0)],
              ["Suy luận", t.infer_ms.toFixed(0)],
              ["Hậu xử lý", t.postprocess_ms.toFixed(0)],
              ["Mã hóa PNG", t.encode_ms.toFixed(0)],
              ["Tổng", t.total_ms.toFixed(0)],
            ]}
          />
        </Group>
      )}
    </>
  );

  return (
    <Workspace side={side}>
      {!ready && modelError && (
        <p className="absolute inset-x-3 top-3 z-10 rounded-lg bg-warning-soft px-4 py-2 text-sm text-warning">
          Máy chủ chưa nạp được mô hình: {modelError}
        </p>
      )}

      {!file && (
        <div className="absolute inset-3">
          <DropZone onFiles={(fs) => start(fs[0])} />
        </div>
      )}

      {file && original && (
        <div className="absolute inset-0">
          <Compare
            mode={compare}
            original={original}
            result={result?.url}
            background={bg}
            resultLabel="Đã tách nền"
            placeholder={
              busy ? (
                <div className="flex flex-col items-center gap-1">
                  <Elapsed label={busy} />
                  {device === "cpu" && <p className="text-xs text-fg-muted">Trên CPU, một ảnh mất khoảng 10–30 giây.</p>}
                </div>
              ) : error ? (
                <span className="text-sm text-danger">Không tách được nền ảnh này.</span>
              ) : null
            }
          />
          {busy && result && (
            <div className="absolute top-1/2 left-1/2 -translate-1/2 rounded-xl bg-surface/95 px-5 py-3 shadow-md">
              <Elapsed label={busy} />
            </div>
          )}
          {error && <p className="absolute inset-x-3 top-3 rounded-lg bg-danger-soft px-4 py-2 text-sm text-danger">{error}</p>}
        </div>
      )}
    </Workspace>
  );
}
