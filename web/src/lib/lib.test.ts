import { describe, expect, it } from "vitest";
import { normalizeHex, sameBackground, toParam, TRANSPARENT } from "./background";
import { filenameFromDisposition, formatBytes } from "./download";
import { formatEstimate, secondsPerImage } from "@/components/ModelPicker";
import { commonFolder, outputName, relPath } from "./files";
import { crc32, makeZip } from "./zip";

describe("background", () => {
  it("builds the server parameter", () => {
    expect(toParam(TRANSPARENT)).toBe("transparent");
    expect(toParam({ kind: "color", color: "#1E90FF" })).toBe("#1e90ff");
  });
  it("normalizes hex colors", () => {
    expect(normalizeHex("abc")).toBe("#aabbcc");
    expect(normalizeHex("#00ff00")).toBe("#00ff00");
    expect(normalizeHex("nope")).toBe("#ffffff");
  });
  it("compares backgrounds", () => {
    expect(sameBackground({ kind: "color", color: "#FFF" }, { kind: "color", color: "#ffffff" })).toBe(true);
    expect(sameBackground(TRANSPARENT, { kind: "color", color: "#ffffff" })).toBe(false);
  });
});

describe("download", () => {
  it("reads the UTF-8 file name the Rust server sends", () => {
    const h = `attachment; filename="_nh_th_.png"; filename*=UTF-8''%E1%BA%A3nh%20th%E1%BA%BB.png`;
    expect(filenameFromDisposition(h)).toBe("ảnh thẻ.png");
  });
  it("falls back to the plain name", () => {
    expect(filenameFromDisposition(`attachment; filename="a.png"`)).toBe("a.png");
    expect(filenameFromDisposition(null)).toBeNull();
  });
  it("formats sizes", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
  });
});

describe("estimate", () => {
  it("speaks in seconds under a minute, minutes above", () => {
    expect(formatEstimate(1)).toBe("khoảng 5 giây");
    expect(formatEstimate(6 * 0.9)).toBe("khoảng 5 giây");
    expect(formatEstimate(23)).toBe("khoảng 25 giây");
    expect(formatEstimate(100 * 5.4)).toBe("khoảng 9 phút");
  });
  it("is faster on the GPU and with the fast model", () => {
    expect(secondsPerImage("cuda", "quality")).toBeLessThan(secondsPerImage("cpu", "quality"));
    expect(secondsPerImage("cpu", "fast")).toBeLessThan(secondsPerImage("cpu", "quality"));
  });
});

describe("zip", () => {
  it("computes the standard CRC-32", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
  });
  it("writes a stored archive with UTF-8 names", async () => {
    const zip = await makeZip([{ name: "ảnh/a.png", blob: new Blob(["hello"]) }], new Date(2026, 11, 28, 10, 0, 0));
    const b = new Uint8Array(await zip.arrayBuffer());
    const v = new DataView(b.buffer);
    expect(v.getUint32(0, true)).toBe(0x04034b50);
    expect(v.getUint16(6, true)).toBe(0x0800);
    expect(v.getUint32(14, true)).toBe(crc32(new TextEncoder().encode("hello")));
    const end = b.length - 22;
    expect(v.getUint32(end, true)).toBe(0x06054b50);
    expect(v.getUint16(end + 10, true)).toBe(1);
    expect(v.getUint32(end + 16, true)).toBe(30 + new TextEncoder().encode("ảnh/a.png").length + 5);
  });
});

describe("files", () => {
  it("names results as PNG and avoids clashes", () => {
    const used = new Set<string>();
    expect(outputName("ao/anh1.jpg", used)).toBe("ao/anh1.png");
    expect(outputName("ao/anh1.webp", used)).toBe("ao/anh1 (2).png");
    expect(outputName("ao.v2/anh", used)).toBe("ao.v2/anh.png");
  });
  it("finds the shared top folder", () => {
    expect(commonFolder(["ao/a.jpg", "ao/x/b.jpg"])).toBe("ao");
    expect(commonFolder(["a.jpg", "ao/b.jpg"])).toBeNull();
  });
  it("reads the path of a dropped file", () => {
    const f = Object.assign(new File(["x"], "a.jpg"), { path: "./ao/a.jpg" });
    expect(relPath(f)).toBe("ao/a.jpg");
  });
});
