import path from 'path';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig, type Plugin } from 'vite';

import runtimeErrorOverlay from '@replit/vite-plugin-runtime-error-modal';

// The learning site is generated from the chess-trainer source (docs/*.md and
// chess_trainer/*.py). This plugin regenerates src/generated/content.ts before
// every build and dev start, and re-runs it whenever a source file changes so
// the preview stays in sync while you edit the trainer.
function contentGenPlugin(): Plugin {
  const trainerDir = path.resolve(import.meta.dirname, '..', '..', 'chess-trainer');
  let generate: () => { chapters: number; modules: number };
  return {
    name: 'chess-trainer-content-gen',
    async buildStart() {
      ({ generate } = await import('./scripts/content-gen.mjs'));
      generate();
    },
    configureServer(server) {
      server.watcher.add(trainerDir);
      const onChange = (file: string) => {
        if (file.startsWith(trainerDir) && (file.endsWith('.md') || file.endsWith('.py'))) {
          try {
            generate();
            server.ws.send({ type: 'full-reload' });
          } catch (err) {
            server.config.logger.error(`content-gen failed: ${String(err)}`);
          }
        }
      };
      server.watcher.on('add', onChange);
      server.watcher.on('change', onChange);
      server.watcher.on('unlink', onChange);
    },
  };
}

const rawPort = process.env.PORT;

if (!rawPort) {
  throw new Error(
    'PORT environment variable is required but was not provided.',
  );
}

const port = Number(rawPort);

if (Number.isNaN(port) || port <= 0) {
  throw new Error(`Invalid PORT value: "${rawPort}"`);
}

const basePath = process.env.BASE_PATH;

if (!basePath) {
  throw new Error(
    'BASE_PATH environment variable is required but was not provided.',
  );
}

export default defineConfig({
  base: basePath,
  plugins: [
    contentGenPlugin(),
    react(),
    tailwindcss(),
    runtimeErrorOverlay(),
    ...(process.env.NODE_ENV !== 'production' &&
    process.env.REPL_ID !== undefined
      ? [
          await import('@replit/vite-plugin-cartographer').then((m) =>
            m.cartographer({
              root: path.resolve(import.meta.dirname, '..'),
            }),
          ),
          await import('@replit/vite-plugin-dev-banner').then((m) =>
            m.devBanner(),
          ),
        ]
      : []),
  ],
  resolve: {
    alias: {
      '@': path.resolve(import.meta.dirname, 'src'),
      '@assets': path.resolve(
        import.meta.dirname,
        '..',
        '..',
        'attached_assets',
      ),
    },
    dedupe: ['react', 'react-dom'],
  },
  root: path.resolve(import.meta.dirname),
  build: {
    outDir: path.resolve(import.meta.dirname, 'dist/public'),
    emptyOutDir: true,
  },
  server: {
    port,
    strictPort: true,
    host: '0.0.0.0',
    allowedHosts: true,
    fs: {
      // The generator reads files from ../../chess-trainer; allow Vite to serve
      // the workspace root so nothing is blocked during dev.
      allow: [path.resolve(import.meta.dirname, '..', '..')],
    },
  },
  preview: {
    port,
    host: '0.0.0.0',
    allowedHosts: true,
  },
});
