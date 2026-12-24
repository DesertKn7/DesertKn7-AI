import { mkdir } from 'node:fs/promises';
import { build } from 'esbuild';

await mkdir('desktop-dist', { recursive: true });
await build({
  entryPoints: ['server.ts'],
  outfile: 'desktop-dist/server.mjs',
  bundle: true,
  platform: 'node',
  format: 'esm',
  packages: 'external',
  target: 'node22',
});
