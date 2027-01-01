// The program that runs the networks, for the threads that need it.
import type * as Ort from 'onnxruntime-web/webgpu';
import { runtime as from } from '../assets';
import slimJs from '../ort/ort-wasm-simd-threaded.jspi.mjs?url';
import wideJs from '../ort/ort-wasm-simd-threaded.asyncify.mjs?url';

/** `pages`: the most memory it may take, 64 KB each, see ort.mjs. */
export async function runtime(pages: number) {
  (globalThis as any).ortPages = pages;
  const small = typeof (WebAssembly as any).Suspending === 'function'; // half the memory where the browser can do it
  const ort = small ? ((await import('onnxruntime-web/jspi')) as typeof Ort) : await import('onnxruntime-web/webgpu');
  ort.env.wasm.wasmPaths = small
    ? { mjs: slimJs, wasm: `${from('ort')}ort-wasm-simd-threaded.jspi.wasm` }
    : { mjs: wideJs, wasm: `${from('ort')}ort-wasm-simd-threaded.asyncify.wasm` };
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = 'error';
  return ort;
}
