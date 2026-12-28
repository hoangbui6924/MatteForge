import { useRef, type ReactNode } from "react";
import { isImage } from "@/lib/files";

/** Button that opens the browser's folder dialog and hands back the photos inside (sub-folders included). */
export function FolderButton({ onFiles, disabled, className, children }: { onFiles: (files: File[]) => void; disabled?: boolean; className?: string; children: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button
        type="button"
        disabled={disabled}
        className={className}
        onClick={(e) => {
          e.stopPropagation(); // may sit inside a drop zone that opens the file dialog on click
          input.current?.click();
        }}
      >
        {children}
      </button>
      <input
        ref={(el) => {
          input.current = el;
          el?.setAttribute("webkitdirectory", "");
        }}
        type="file"
        multiple
        hidden
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => {
          const files = [...(e.target.files ?? [])].filter(isImage);
          e.target.value = ""; // picking the same folder again still fires onChange
          if (files.length > 0) onFiles(files);
        }}
      />
    </>
  );
}
