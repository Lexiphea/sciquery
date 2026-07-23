import { resolve } from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "/static/js/",
  build: {
    outDir: "src/sciquery/api/static/js",
    emptyOutDir: true,
    rollupOptions: {
      input: resolve(import.meta.dirname, "frontend/app.ts"),
      output: {
        entryFileNames: "app.js",
        chunkFileNames: "chunks/[name]-[hash].js",
        assetFileNames: "assets/[name]-[hash][extname]",
      },
    },
  },
  test: {
    environment: "jsdom",
    include: ["frontend-tests/**/*.test.ts"],
    restoreMocks: true,
  },
});
