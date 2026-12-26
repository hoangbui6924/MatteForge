import { useDropzone } from "react-dropzone";
import { ImageUp } from "lucide-react";
import clsx from "clsx";

const ACCEPT = { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"], "image/webp": [".webp"] };

interface Props {
  multiple?: boolean;
  disabled?: boolean;
  onFiles: (files: File[]) => void;
  compact?: boolean;
}

export function DropZone({ multiple = false, disabled = false, onFiles, compact = false }: Props) {
  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    accept: ACCEPT,
    multiple,
    disabled,
    onDrop: (accepted) => accepted.length > 0 && onFiles(accepted),
  });

  return (
    <div>
      <div
        {...getRootProps()}
        className={clsx(
          "flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed text-center transition",
          compact ? "px-4 py-6" : "px-6 py-16",
          isDragActive ? "border-primary bg-primary-soft" : "border-border bg-surface hover:border-primary/60",
          disabled && "pointer-events-none opacity-50",
        )}
      >
        <input {...getInputProps()} />
        <ImageUp className={clsx("text-primary", compact ? "size-7" : "size-10")} />
        <div>
          <p className="font-medium">
            {isDragActive ? "Thả ảnh vào đây" : multiple ? "Kéo thả nhiều ảnh, hoặc bấm để chọn" : "Kéo thả một ảnh, hoặc bấm để chọn"}
          </p>
          <p className="mt-1 text-sm text-fg-muted">JPEG, PNG, WebP · ảnh được xử lý trên máy này, không lưu lại</p>
        </div>
      </div>
      {fileRejections.length > 0 && (
        <p className="mt-2 text-sm text-danger">
          Bỏ qua {fileRejections.length} file không phải ảnh JPEG/PNG/WebP: {fileRejections.map((r) => r.file.name).join(", ")}
        </p>
      )}
    </div>
  );
}
