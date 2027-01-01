// The page's side of the brain on the device: starts it, asks it, ends it.
import { crew } from '../assets';
import worker_ from './worker.ts?worker&url';
import type { AskBrain, TellBrain, Turn } from './worker';
import type { Kind } from './stock';
let worker: Worker | undefined,
  kind: Kind | undefined,
  up: Promise<void> | undefined,
  count = 0;
let told: (t: TellBrain) => void = () => {},
  broke: (why: Error) => void = () => {};
const send = (a: AskBrain, move: Transferable[] = []) => worker!.postMessage(a, move);

/** Can this browser run it? Asked once. */
export const able = (() => {
  let it: Promise<boolean> | undefined;
  return () =>
    (it ??= (async () => {
      try {
        const a = await (navigator as any).gpu?.requestAdapter();
        return !!a?.features.has('shader-f16') && a.limits.maxStorageBufferBindingSize >= 120e6 && 'caches' in self;
      } catch {
        return false;
      }
    })());
})();
export function begin(k: Kind): Promise<void> {
  if (up && kind === k) return up;
  end();
  kind = k;
  const mine = (worker = crew(worker_));
  up = new Promise<void>((ok, no) => {
    const fail = (e: Error) => {
      no(e);
      broke(e);
      if (worker === mine) end();
    };
    mine.onmessage = ({ data }: MessageEvent<TellBrain>) => {
      if ('ready' in data) ok();
      else if ('failed' in data && data.job === undefined) fail(new Error(data.failed));
      else told(data);
    };
    mine.onerror = e => fail(new Error(e.message || 'the thread ended'));
  });
  up.catch(() => {});
  send({ open: k });
  return up;
}
export function end() {
  worker?.terminate();
  worker = up = kind = undefined;
  broke(new Error('ended'));
  broke = told = () => {};
}

/** The answer, sentence by sentence. */
export async function* say(
  q: { system: string; past: Turn[]; said: string; look?: ImageBitmap; most?: number },
  stop: AbortSignal,
): AsyncGenerator<string> {
  await up;
  const job = ++count,
    lines: string[] = [];
  let over = false,
    bad: Error | undefined,
    wake = () => {};
  told = t => {
    if (!('job' in t) || t.job !== job) return;
    if ('line' in t) lines.push(t.line);
    else {
      over = true;
      if ('failed' in t) bad = new Error(t.failed);
    }
    wake();
  };
  broke = e => {
    bad = e;
    over = true;
    wake();
  };
  const quit = () => {
    over = true;
    lines.length = 0;
    if (worker) send({ stop: true });
    wake();
  };
  if (stop.aborted) {
    q.look?.close();
    return;
  }
  stop.addEventListener('abort', quit, { once: true });
  send({ job, ...q }, q.look ? [q.look] : []);
  try {
    for (;;) {
      while (lines.length) yield lines.shift()!;
      if (over) {
        if (bad && !stop.aborted) throw bad;
        return;
      }
      await new Promise<void>(r => {
        wake = r;
      });
    }
  } finally {
    stop.removeEventListener('abort', quit);
  }
}
