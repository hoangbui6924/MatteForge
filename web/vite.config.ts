import path from "node:path";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";

// Rust server (crates/server); override with API_URL=http://127.0.0.1:9000 if needed
const API = process.env.API_URL ?? "http://127.0.0.1:8080";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "src") },
  },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
  server: {
    port: 5173,
    proxy: { "/api": API },
  },
  // the Rust binary embeds this folder (rust-embed)
  build: { outDir: "dist", emptyOutDir: true },
});
