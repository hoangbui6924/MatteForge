// Client for the Rust server (crates/server/src/routes.rs)
import { filenameFromDisposition } from "@/lib/download";

export type Device = "cpu" | "cuda" | "directml";

export interface Health {
  status: "ok" | "degraded";
  version: string;
  jobs: number;
  model_loaded: boolean;
  device: Device | null;
  model_path: string;
  input_size: number;
  decontaminate: boolean;
  error: string | null;
}

export interface Timings {
  decode_ms: number;
  preprocess_ms: number;
  infer_ms: number;
  postprocess_ms: number;
  encode_ms: number;
  total_ms: number;
}

export interface ImageResult {
  blob: Blob;
  filename: string;
  timings: Timings | null;
}

export interface BatchSummary {
  ok: number;
  failed: number;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function failure(res: Response): Promise<ApiError> {
  let message = `Lỗi máy chủ (${res.status})`;
  try {
    const body = (await res.json()) as { error?: string };
    if (body.error) message = body.error;
  } catch {
    // not JSON (proxy error page, etc.)
  }
  if (res.status === 502 || res.status === 504) message = "Không kết nối được máy chủ Rust. Đã chạy matteforge-server chưa?";
  return new ApiError(message, res.status);
}

function parseJsonHeader<T>(res: Response, name: string): T | null {
  const raw = res.headers.get(name);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

export async function getHealth(): Promise<Health> {
  const res = await fetch("/api/health");
  if (!res.ok) throw await failure(res);
  return (await res.json()) as Health;
}

async function postImage(path: string, form: FormData, fallbackName: string, signal?: AbortSignal): Promise<ImageResult> {
  const res = await fetch(path, { method: "POST", body: form, signal });
  if (!res.ok) throw await failure(res);
  return {
    blob: await res.blob(),
    filename: filenameFromDisposition(res.headers.get("content-disposition")) ?? fallbackName,
    timings: parseJsonHeader<Timings>(res, "x-matteforge-timings"),
  };
}

/** Cut-out on a transparent background (bg = "transparent") or on a color ("#rrggbb"). */
export function removeBackground(file: File, bg: string, signal?: AbortSignal): Promise<ImageResult> {
  const form = new FormData();
  form.append("image", file);
  form.append("bg", bg);
  return postImage("/api/remove", form, "ket-qua.png", signal);
}

/** Black/white mask of the subject. */
export function getMask(file: File, signal?: AbortSignal): Promise<ImageResult> {
  const form = new FormData();
  form.append("image", file);
  return postImage("/api/mask", form, "mat-na.png", signal);
}

export async function runBatch(
  files: File[],
  bg: string,
  output: "cutout" | "mask",
  signal?: AbortSignal,
): Promise<{ blob: Blob; summary: BatchSummary | null }> {
  const form = new FormData();
  for (const f of files) form.append("images", f);
  form.append("bg", bg);
  form.append("output", output);
  const res = await fetch("/api/batch", { method: "POST", body: form, signal });
  if (!res.ok) throw await failure(res);
  return { blob: await res.blob(), summary: parseJsonHeader<BatchSummary>(res, "x-matteforge-summary") };
}
