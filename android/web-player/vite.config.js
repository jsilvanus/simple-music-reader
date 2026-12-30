import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  build: {
    outDir: "../app/src/main/assets/web",
    emptyOutDir: true,
    target: "es2020",
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 12000,
  },
});
