import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const sseProxyOptions = {
  target: 'http://127.0.0.1:8000',
  changeOrigin: true,
  timeout: 0,
  proxyTimeout: 0,
  configure: (proxy: { on: (event: string, fn: (...args: never[]) => void) => void }) => {
    proxy.on('proxyRes', (proxyRes: { headers: Record<string, string | string[] | undefined> }) => {
      if (String(proxyRes.headers['content-type'] ?? '').includes('text/event-stream')) {
        proxyRes.headers['cache-control'] = 'no-cache';
        proxyRes.headers['x-accel-buffering'] = 'no';
      }
    });
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': sseProxyOptions,
      '/v1': sseProxyOptions,
      '/health': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
