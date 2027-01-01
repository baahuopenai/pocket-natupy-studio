import mouth_worker_ from './mouth.worker.ts?worker&url';
import { crew } from '../assets';
/** The thread that knows what the lips do; see mouth.worker.ts. Without it the lips are those of the motion network. */
type Heard = { lips: Float32Array; motion?: Float32Array };
export class Mouth {
  private crew = crew(mouth_worker_);
  private jobs = new Map<number, (x: Heard | undefined) => void>();
  private last = 0;
  private broken = false;
  constructor() {
    this.crew.onmessage = ({ data }: MessageEvent<{ id: number; out?: Heard; failed?: string }>) => {
      if (data.failed) console.warn('mouth', data.failed);
      this.jobs.get(data.id)?.(data.out);
      this.jobs.delete(data.id);
    };
    this.crew.onerror = e => {
      console.warn('mouth', e.message);
      this.stop();
    };
  }
  async say(sound: Float32Array, skip: number, n: number) {
    return (await this.ask(sound, skip, n))?.lips;
  }
  /** The lips, and the movement of everything else, for a ready-made person. */
  ask(sound: Float32Array, skip: number, n: number, want?: { cond: Float32Array; kp: Float32Array }): Promise<Heard | undefined> {
    if (this.broken) return Promise.resolve(undefined);
    return new Promise(ok => {
      this.jobs.set(++this.last, ok);
      this.crew.postMessage({ id: this.last, sound, skip, n, want });
    });
  }
  stop() {
    this.broken = true;
    this.crew.terminate();
    for (const ok of this.jobs.values()) ok(undefined);
    this.jobs.clear();
  }
}
