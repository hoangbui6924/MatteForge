import { describe, expect, it } from "vitest";
import { normalizeHex, sameBackground, toParam, TRANSPARENT } from "./background";
import { filenameFromDisposition, formatBytes } from "./download";
import { formatEstimate, secondsPerImage } from "@/components/ModelPicker";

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
