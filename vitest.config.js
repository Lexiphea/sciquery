import { resolve } from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: { "/static": resolve("src/sciquery/api/static") },
  },
  test: {
    environment: "jsdom",
    include: ["frontend-tests/**/*.test.js"],
    restoreMocks: true,
  },
});
