import { useQuery } from "@tanstack/react-query";
import { Cpu, MonitorCog, TriangleAlert, Unplug } from "lucide-react";
import { getHealth, type Device } from "@/api";

const DEVICE_LABEL: Record<Device, string> = { cpu: "CPU", cuda: "GPU · CUDA", directml: "GPU · DirectML" };

export function HealthBadge() {
  const { data, isError } = useQuery({ queryKey: ["health"], queryFn: getHealth, refetchInterval: 10_000 });

  if (isError) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-danger-soft px-3 py-1 text-sm text-danger">
        <Unplug className="size-4" /> Mất kết nối máy chủ
      </span>
    );
  }
  if (!data) return <span className="text-sm text-fg-muted">Đang kiểm tra…</span>;
  if (!data.model_loaded) {
    return (
      <span title={data.error ?? ""} className="inline-flex items-center gap-1.5 rounded-full bg-warning-soft px-3 py-1 text-sm text-warning">
        <TriangleAlert className="size-4" /> Chưa nạp mô hình
      </span>
    );
  }
  const Icon = data.device === "cpu" ? Cpu : MonitorCog;
  return (
    <span
      title={`${data.models?.find((m) => m.id === data.model)?.label ?? data.model_path} · ${data.model_path} · đầu vào ${data.input_size}px · xử lý đồng thời ${data.jobs} ảnh`}
      className="inline-flex items-center gap-1.5 rounded-full bg-success-soft px-3 py-1 text-sm text-success"
    >
      <Icon className="size-4" /> {data.device ? DEVICE_LABEL[data.device] : "?"} · v{data.version}
    </span>
  );
}

/** Model status for pages that need to warn before uploading. */
export function useModelReady() {
  const { data } = useQuery({ queryKey: ["health"], queryFn: getHealth, refetchInterval: 10_000 });
  return { ready: data?.model_loaded ?? false, error: data?.error ?? null, device: data?.device ?? null };
}
