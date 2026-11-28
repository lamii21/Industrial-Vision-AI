/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies /api to the FastAPI backend (default http://localhost:8000;
// override with IVAI_API_URL, e.g. to point at a second backend instance).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": process.env.IVAI_API_URL ?? "http://localhost:8000" } },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/setupTests.ts"] },
});
