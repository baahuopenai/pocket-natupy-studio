// The door to think.ts: takes messages from the first moment on, also while the runtime is still being loaded.
import { told } from '../assets';
import type { AskBrain, TellBrain } from './think';
export type { AskBrain, TellBrain, Turn } from './think';
const inside = told.then(() => import('./think'));
self.onmessage = ({ data }: MessageEvent<AskBrain>) => {
  inside.then(
    m => m.take(data),
    e => postMessage({ failed: String(e?.message ?? e) } satisfies TellBrain),
  );
};
