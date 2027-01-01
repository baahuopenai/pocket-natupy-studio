// Stands in for onnxruntime-web/webgpu inside transformers.js (see vite.shared.ts): the slim build with half the memory where the browser can run it.
import { runtime } from '../assets';
import type * as Ort from 'onnxruntime-web/webgpu';
import slimJs from '../ort/ort-wasm-simd-threaded.jspi.mjs?url';
import wideJs from '../ort/ort-wasm-simd-threaded.asyncify.mjs?url';
const small = typeof (WebAssembly as any).Suspending === 'function',
  at = (u: string) => new URL(u, self.location.href).href;
const ort = small ? ((await import('onnxruntime-web/jspi')) as unknown as typeof Ort) : await import('onnxruntime-web/webgpu');
export const paths = small
  ? { mjs: at(slimJs), wasm: `${runtime('ort')}ort-wasm-simd-threaded.jspi.wasm` }
  : { mjs: at(wideJs), wasm: `${runtime('ort')}ort-wasm-simd-threaded.asyncify.wasm` };

// The big files come one after the other, and each leaves the page's memory the moment the graphics chip has it. Without this a phone holds all of them twice.
let free = () => {},
  before: Promise<void> = Promise.resolve();
const turns = new Map<string, Promise<void>>(); // a file is asked for more than once
/** Waits until the part of the model before this one is on the chip. */
export function turn(part: string): Promise<void> {
  let mine = turns.get(part);
  if (!mine) {
    const last = before;
    let done!: () => void;
    before = new Promise(r => {
      done = r;
    });
    turns.set(
      part,
      (mine = last.then(() => {
        free = done;
      })),
    );
  }
  return mine;
}
const create = ort.InferenceSession.create as (...a: any[]) => Promise<any>;
(ort.InferenceSession as any).create = async (model: any, options: any) => {
  try {
    return await create.call(ort.InferenceSession, model, options);
  } finally {
    for (const e of options?.externalData ?? [])
      if (e.data?.buffer) {
        try {
          e.data.buffer.transfer?.(0);
        } catch {
          /* Then it goes by itself later. */
        }
      }
    if (options?.externalData) options.externalData = undefined;
    free();
  }
};
export const { InferenceSession, Tensor, env } = ort;
export default ort;
