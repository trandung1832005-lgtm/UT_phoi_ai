import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Khi chạy dev, chuyển /api và /ws sang backend FastAPI ở cổng 8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true },
    },
  },
});
