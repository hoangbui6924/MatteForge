import { useEffect, useState } from "react";
import { LoaderCircle } from "lucide-react";

/** Spinner with a running clock: CPU inference takes seconds, so show that work is ongoing. */
export function Elapsed({ label }: { label: string }) {
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(start);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 200);
    return () => clearInterval(id);
  }, []);
  return (
    <span className="inline-flex items-center gap-2 text-fg-muted">
      <LoaderCircle className="size-5 animate-spin text-primary" />
      {label} · {((now - start) / 1000).toFixed(1)} s
    </span>
  );
}
