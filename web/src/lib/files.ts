// Picking photos from folders and naming the results.

const IMAGE = /\.(jpe?g|png|webp)$/i;

/** Folder pickers return every file; keep the photos the server can read. */
export const isImage = (f: File) => IMAGE.test(f.name);

/**
 * Path of the file inside the folder the user picked ("ao/anh1.jpg"), or just its name.
 * The folder dialog sets `webkitRelativePath`; a dropped folder gets `relativePath`/`path` from
 * react-dropzone ("./ao/anh1.jpg" or "/ao/anh1.jpg").
 */
export function relPath(f: File): string {
  const x = f as File & { relativePath?: string; path?: string };
  const p = f.webkitRelativePath || x.relativePath || x.path || f.name;
  return p.replace(/^\.?\/+/, "");
}

/** "ao/anh1.jpg" -> "ao/anh1.png"; a second "ao/anh1.webp" -> "ao/anh1 (2).png". */
export function outputName(path: string, used: Set<string>): string {
  const base = path.replace(/\.[^./]*$/, "");
  let name = `${base}.png`;
  for (let k = 2; used.has(name.toLowerCase()); k++) name = `${base} (${k}).png`;
  used.add(name.toLowerCase());
  return name;
}

/** Top folder shared by every path, if any: used to name the zip file. */
export function commonFolder(paths: string[]): string | null {
  const tops = new Set(paths.map((p) => (p.includes("/") ? p.split("/")[0] : "")));
  const [only] = tops;
  return tops.size === 1 && only ? only : null;
}

interface DirHandle {
  getDirectoryHandle(name: string, o: { create: boolean }): Promise<DirHandle>;
  getFileHandle(name: string, o: { create: boolean }): Promise<{ createWritable(): Promise<{ write(b: Blob): Promise<void>; close(): Promise<void> }> }>;
}
type DirPicker = (o?: { mode?: "readwrite"; id?: string }) => Promise<DirHandle>;

/** Chrome and Edge can write straight into a folder the user picks. */
export const canSaveToFolder = () => typeof window !== "undefined" && "showDirectoryPicker" in window;

/** Ask for a folder, then write each result there, keeping sub-folders. Returns false if the user cancels. */
export async function saveToFolder(entries: AsyncIterable<{ name: string; blob: Blob }>, onFile?: (n: number) => void): Promise<boolean> {
  let root: DirHandle;
  try {
    root = await (window as unknown as { showDirectoryPicker: DirPicker }).showDirectoryPicker({ mode: "readwrite", id: "matteforge-out" });
  } catch {
    return false; // dialog closed
  }
  let n = 0;
  for await (const { name, blob } of entries) {
    const parts = name.split("/");
    let dir = root;
    for (const p of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(p, { create: true });
    const w = await (await dir.getFileHandle(parts[parts.length - 1], { create: true })).createWritable();
    await w.write(blob);
    await w.close();
    onFile?.(++n);
  }
  return true;
}
