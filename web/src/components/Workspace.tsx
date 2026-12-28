import type { ReactNode } from "react";

/** Page frame: a narrow control column on the left, the rest of the screen for images. */
export function Workspace({ side, children }: { side: ReactNode; children: ReactNode }) {
  return (
    <div className="flex min-h-full flex-col md:h-full md:flex-row">
      <aside className="flex shrink-0 flex-col gap-4 border-b border-border bg-surface p-3 md:w-72 md:overflow-y-auto md:border-r md:border-b-0">
        {side}
      </aside>
      <section className="relative h-[75vh] min-w-0 md:h-auto md:flex-1">{children}</section>
    </div>
  );
}

/** Labelled group of controls in the side column. */
export function Group({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <h2 className="text-xs font-semibold tracking-wide text-fg-muted uppercase">{label}</h2>
      {children}
    </div>
  );
}

/** Small "name ... value" rows, for file info and timings. */
export function Facts({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-fg-muted">{k}</dt>
          <dd className="truncate text-right font-mono text-xs leading-5" title={v}>
            {v}
          </dd>
        </div>
      ))}
    </dl>
  );
}
