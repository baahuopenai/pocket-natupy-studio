import { defineConfig } from 'vite';
import { common } from './vite.shared.ts';
/** The list of this page's programs, so that a visitor who wants to talk offline can fetch all of them (app/main.ts, others). */
const programs = {
  name: 'list-of-programs',
  generateBundle(this: { emitFile(f: object): void }, _: unknown, files: Record<string, unknown>) {
    this.emitFile({
      type: 'asset',
      fileName: 'files.json',
      source: JSON.stringify(Object.keys(files).filter(f => /^assets\//.test(f) && !/ort-wasm.*\.wasm$/.test(f))),
    });
  },
};
// The example app: everything darlow.me/avatar can do, as a website of your own. BASE is the folder it is served from.
export default defineConfig({
  ...common,
  plugins: [...common.plugins, programs],
  root: 'app',
  envDir: '..',
  base: process.env.BASE ?? './',
  build: { outDir: '../app-dist', emptyOutDir: true, assetsInlineLimit: 0, target: 'es2022' },
  server: { fs: { allow: ['..'] } },
  define: { __BUILD__: JSON.stringify(process.env.npm_package_version ?? '1') },
});
