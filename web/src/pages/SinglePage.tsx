import { useEffect, useRef, useState } from "react";
import { Download, RotateCcw, ScanLine } from "lucide-react";
import { getMask, removeBackground, type ImageResult } from "@/api";
import { BackgroundPicker } from "@/components/BackgroundPicker";
import { CompareSlider } from "@/components/CompareSlider";
import { DropZone } from "@/components/DropZone";
import { Elapsed } from "@/components/Elapsed";
import { useModelReady } from "@/components/HealthBadge";
import { ModelPicker, useModelChoice } from "@/components/ModelPicker";
import { TRANSPARENT, flattenOnColor, type Background } from "@/lib/background";
import { saveBlob } from "@/lib/download";

export function SinglePage() {
  const { ready, error: modelError } = useModelReady();
  const [model, setModel] = useModelChoice();
  const [file, setFile] = useState<File | null>(null);
  const [original, setOriginal] = useState<string | null>(null);
  const [result, setResult] = useState<(ImageResult & { url: string }) | null>(null);
  const [bg, setBg] = useState<Background>(TRANSPARENT);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  // free object URLs when they are replaced
  useEffect(() => () => void (original && URL.revokeObjectURL(original)), [original]);
  useEffect(() => () => void (result && URL.revokeObjectURL(result.url)), [result]);

  async function start(f: File, withModel = model) {
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setFile(f);
    setOriginal(URL.createObjectURL(f));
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
    setResult(null);
    setError(null);
    setBusy(null);
  }

  return (
    <div className="space-y-5">
      {!ready && modelError && (
        <p className="rounded-lg bg-warning-soft px-4 py-3 text-sm text-warning">Máy chủ chưa nạp được mô hình: {modelError}</p>
      )}

      {!file && <DropZone onFiles={(fs) => start(fs[0])} />}

      {file && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
              <BackgroundPicker value={bg} onChange={setBg} />
              <ModelPicker
                value={model}
                disabled={!!busy}
                onChange={(id) => {
                  setModel(id);
                  if (file) void start(file, id); // show the same photo with the other model
                }}
              />
            </div>
            <div className="flex gap-2">
              <button type="button" onClick={reset} className="inline-flex items-center gap-2 rounded-lg border border-border bg-surface px-3 py-2 text-sm hover:border-primary/60">
                <RotateCcw className="size-4" /> Ảnh khác
              </button>
              <button
                type="button"
                disabled={!file || !!busy}
                onClick={downloadMask}
                className="inline-flex items-center gap-2 rounded-lg border border-border bg-surface px-3 py-2 text-sm hover:border-primary/60 disabled:opacity-50"
              >
                <ScanLine className="size-4" /> Tải mặt nạ
              </button>
              <button
                type="button"
                disabled={!result}
                onClick={download}
                className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-white hover:bg-primary-strong disabled:opacity-50"
              >
                <Download className="size-4" /> Tải PNG
              </button>
            </div>
          </div>

          {busy && (
            <div className="rounded-xl border border-border bg-surface p-6 text-center">
              <Elapsed label={busy} />
              <p className="mt-2 text-sm text-fg-muted">Trên CPU, một ảnh mất khoảng 10–30 giây.</p>
            </div>
          )}
          {error && <p className="rounded-lg bg-danger-soft px-4 py-3 text-sm text-danger">{error}</p>}

          {original && result && <CompareSlider before={original} after={result.url} background={bg} />}

          {result?.timings && (
            <p className="text-center font-mono text-xs text-fg-muted">
              tổng {result.timings.total_ms.toFixed(0)} ms · giải mã {result.timings.decode_ms.toFixed(0)} · tiền xử lý{" "}
              {result.timings.preprocess_ms.toFixed(0)} · suy luận {result.timings.infer_ms.toFixed(0)} · hậu xử lý{" "}
              {result.timings.postprocess_ms.toFixed(0)} · mã hóa {result.timings.encode_ms.toFixed(0)}
            </p>
          )}
        </>
      )}
    </div>
  );
}
