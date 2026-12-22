import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { VITE_API_PROXY_CHANGE_ORIGIN } from "./src/studio-proxy";

const frontendRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  root: resolve(frontendRoot),
  base: "./",
  plugins: [react()],
  build: {
    outDir: resolve(frontendRoot, "../web"),
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/@xyflow")) return "graph-vendor";
          if (id.includes("node_modules/react") || id.includes("node_modules/scheduler")) return "react-vendor";
          return undefined;
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8880",
        // Preserve the browser-facing authority (normally :5173). The local API
        // compares Origin with Host for mutating requests as a CSRF safeguard.
        changeOrigin: VITE_API_PROXY_CHANGE_ORIGIN,
      },
    },
  },
});
