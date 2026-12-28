import { useDropzone } from "react-dropzone";
import { FolderOpen, ImagePlus, ImageUp } from "lucide-react";
import clsx from "clsx";
import { FolderButton } from "@/components/FolderButton";

const ACCEPT = { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"], "image/webp": [".webp"] };

interface Props {
  multiple?: boolean;
  disabled?: boolean;
  onFiles: (files: File[]) => void;
  /** "fill": takes the whole parent (empty page); "tile": a small "add more" cell in a grid */
  variant?: "fill" | "tile";
}

export function DropZone({ multiple = false, disabled = false, onFiles, variant = "fill" }: Props) {
  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    accept: ACCEPT,
    multiple,
    disabled,
    onDrop: (accepted) => accepted.length > 0 && onFiles(accepted),
  });
  const tile = variant === "tile";

  return (
    <div
      {...getRootProps()}
      className={clsx(
        "flex cursor-pointer flex-col items-center justify-center gap-2 border-2 border-dashed text-center transition",
        tile ? "aspect-square rounded-lg p-2" : "h-full rounded-xl p-6",
        isDragActive ? "border-primary bg-primary-soft" : "border-border bg-surface hover:border-primary/60 hover:bg-primary-soft/40",
        disabled && "pointer-events-none opacity-50",
      )}
    >
      <input {...getInputProps()} />
      {tile ? (
        <>
          <ImagePlus className="size-7 text-primary" />
          <p className="text-sm font-medium">{isDragActive ? "Thả vào đây" : "Thêm ảnh"}</p>
        </>
      ) : (
        <>
          <ImageUp className="size-12 text-primary" />
          <p className="text-lg font-medium">
            {isDragActive
              ? "Thả vào đây"
              : multiple
                ? "Kéo thả ảnh hoặc cả thư mục ảnh vào đây, hoặc bấm để chọn ảnh"
                : "Kéo thả một ảnh, hoặc bấm để chọn"}
          </p>
          <p className="text-sm text-fg-muted">JPEG, PNG, WebP · ảnh được xử lý trên máy này, không lưu lại</p>
          {multiple && (
            <FolderButton
              onFiles={onFiles}
              disabled={disabled}
              className="mt-2 inline-flex items-center gap-2 rounded-lg border border-primary bg-surface px-4 py-2 text-sm font-medium text-primary-strong hover:bg-primary-soft"
            >
              <FolderOpen className="size-4" /> Chọn cả thư mục ảnh
            </FolderButton>
          )}
        </>
      )}
      {fileRejections.length > 0 && (
        <p className="text-xs text-danger">
          Bỏ qua {fileRejections.length} file không phải ảnh JPEG/PNG/WebP{tile || fileRejections.length > 5 ? "" : `: ${fileRejections.map((r) => r.file.name).join(", ")}`}
        </p>
      )}
    </div>
  );
}
