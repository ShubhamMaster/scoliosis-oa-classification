import { defineConfig, loadEnv, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

/**
 * Keeps `src/theme/theme.generated.css` in sync with `src/theme/tokens.js`.
 * Editing a token triggers a regeneration and an HMR update, so re-theming is
 * instant during development and guaranteed correct in the production build.
 */
function themePlugin(): Plugin {
  const tokensPath = resolve(__dirname, 'src/theme/tokens.js');
  let generate: () => Promise<string>;

  return {
    name: 'orthoscan-theme',
    async buildStart() {
      ({ generateTheme: generate } = await import('./scripts/generate-theme.mjs'));
      await generate();
    },
    configureServer(server) {
      server.watcher.add(tokensPath);
      server.watcher.on('change', async (file) => {
        if (resolve(file) !== tokensPath) return;
        await generate();
        server.ws.send({ type: 'full-reload' });
        server.config.logger.info('  theme tokens regenerated', { timestamp: true });
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  // VITE_API_PROXY (e.g. in .env.local) points the dev proxy at a backend on another port.
  const apiTarget = loadEnv(mode, __dirname, '').VITE_API_PROXY || 'http://127.0.0.1:8000';
  return {
  plugins: [themePlugin(), react()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src'),
    },
  },
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      // Talk to FastAPI through the dev server so the browser sees one origin.
      '/api': {
        target: apiTarget,
        changeOrigin: true,
      },
    },
  },
  build: {
    target: 'es2020',
    cssCodeSplit: true,
    sourcemap: false,
    reportCompressedSize: false,
    rollupOptions: {
      output: {
        // Split the router/React runtime from app code so a page change never
        // re-downloads the framework.
        manualChunks: {
          vendor: ['react', 'react-dom', 'react-router-dom'],
        },
      },
    },
  },
};
});
