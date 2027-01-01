import { fileURLToPath } from 'node:url';

/** Google's face finder reports to Google how often and how fast it was used. Not here: nothing leaves the visitor's device. */
export const silent = {
  name: 'silent-mediapipe',
  enforce: 'pre' as const,
  transform(code: string, id: string) {
    if (!id.includes('tasks-vision') || !code.includes('odml.pa.googleapis.com')) return;
    const out = code.replace(/this\.\w+\.send\(\{url:"https:\/\/odml\.pa\.googleapis\.com\/v1\/log"/, '(()=>{})({url:""');
    if (out.includes('odml.pa.googleapis.com')) throw new Error('The face finder reports to Google again: look at vite.shared.ts.');
    return { code: out, map: null };
  },
};
/** They come from src/assets.ts instead: 60 MB that would make this folder heavy. */
const light = {
  name: 'without-runtimes',
  generateBundle(_: unknown, files: Record<string, unknown>) {
    for (const f in files) if (/ort-wasm.*\.wasm$/.test(f)) delete files[f];
  },
};
/** transformers.js gets the runtime this project has anyway (src/brain/ort.ts). */
const oneRuntime = {
  name: 'one-runtime',
  enforce: 'pre' as const,
  resolveId: (id: string, from?: string) =>
    id === 'onnxruntime-web/webgpu' && from?.includes('@huggingface/transformers')
      ? fileURLToPath(new URL('./src/brain/ort.ts', import.meta.url))
      : null,
};
export const common = {
  plugins: [silent, light, oneRuntime],
  worker: { format: 'es' as const, plugins: () => [silent, light, oneRuntime] },
  optimizeDeps: { exclude: ['@mediapipe/tasks-vision', 'onnxruntime-web', '@huggingface/transformers'] },
};
