import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs separately (uvicorn on :8000); in production it serves this build.
const api = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/health": api, "/schedule": api, "/summary": api } },
  build: { outDir: "dist", emptyOutDir: true },
});
