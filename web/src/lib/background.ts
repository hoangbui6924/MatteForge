export type Background = { kind: "transparent" } | { kind: "color"; color: string };

export const TRANSPARENT: Background = { kind: "transparent" };

export const PRESETS: { label: string; bg: Background }[] = [
  { label: "Trong suốt", bg: TRANSPARENT },
  { label: "Trắng", bg: { kind: "color", color: "#ffffff" } },
  { label: "Xanh ảnh thẻ", bg: { kind: "color", color: "#4a90d9" } },
  { label: "Đen", bg: { kind: "color", color: "#000000" } },
];

/** Value of the `bg` form field the Rust server expects. */
export function toParam(bg: Background): string {
  return bg.kind === "transparent" ? "transparent" : normalizeHex(bg.color);
}

/** "#ABC" / "abc" / "#aabbcc" -> "#aabbcc"; anything else -> "#ffffff". */
export function normalizeHex(input: string): string {
  let h = input.trim().replace(/^#/, "").toLowerCase();
  if (/^[0-9a-f]{3}$/.test(h)) h = [...h].map((c) => c + c).join("");
  return /^[0-9a-f]{6}$/.test(h) ? `#${h}` : "#ffffff";
}

export function sameBackground(a: Background, b: Background): boolean {
  return toParam(a) === toParam(b);
}

/**
 * Put a transparent cutout on a solid color in the browser, for an instant preview/download
 * after the user changes the color. The Rust server does the same in batch mode.
 */
export async function flattenOnColor(png: Blob, color: string): Promise<Blob> {
  const bitmap = await createImageBitmap(png);
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Trình duyệt không hỗ trợ canvas 2D");
  ctx.fillStyle = normalizeHex(color);
  ctx.fillRect(0, 0, bitmap.width, bitmap.height);
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  return canvas.convertToBlob({ type: "image/png" });
}
