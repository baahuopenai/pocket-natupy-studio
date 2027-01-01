import type { HeardPhone } from './lipsync/follow';
export type Mouths = Record<string, number>;
export function liveFace(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
): {
  plan(s: unknown[]): unknown[];
  mouth(l: unknown[], t: number): Mouths;
  box(x: number, y: number): void;
  start(look: () => Mouths | null): void;
  stop(): void;
  readonly drawn: number;
} | null;
export function signs(phones: readonly HeardPhone[]): unknown[];
