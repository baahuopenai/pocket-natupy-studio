import { defineConfig } from 'vite';
import { common } from './vite.shared.ts';
// The library: dist/pocket-avatar.js and the files beside it. They find each other wherever you put the folder.
export default defineConfig({
  ...common,
  base: './',
  publicDir: false,
  build: {
    target: 'es2022',
    assetsInlineLimit: 0,
    rollupOptions: {
      input: { 'pocket-avatar': 'src/element.ts' },
      preserveEntrySignatures: 'exports-only',
      output: { entryFileNames: '[name].js' },
    },
  },
  server: { open: '/examples/' },
});
