// Text to the numbers of a sentencepiece "unigram" model: the split with the best score wins.
export interface Pieces {
  ids: Map<string, number>;
  scores: number[];
  longest: number;
  unknown: number;
  bytes: number[];
  prefix: boolean;
}
export function readPieces(data: Uint8Array): Pieces {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength),
    text = new TextDecoder();
  function* fields(at: number, end: number): Generator<[number, number, number]> {
    // number, value or start, end
    const varint = () => {
      let x = 0,
        m = 1,
        b;
      do {
        b = data[at++];
        x += (b & 127) * m;
        m *= 128;
      } while (b & 128);
      return x;
    };
    while (at < end) {
      const tag = varint(),
        kind = tag & 7,
        n = Math.floor(tag / 8);
      if (kind === 0) yield [n, varint(), 0];
      else if (kind === 2) {
        const long = varint(),
          from = at;
        at += long;
        yield [n, from, at];
      } else {
        const from = at;
        at += kind === 5 ? 4 : 8;
        yield [n, from, at];
      }
    }
  }
  const out: Pieces = { ids: new Map(), scores: [], longest: 1, unknown: 0, bytes: [], prefix: true };
  for (const [n, from, to] of fields(0, data.length)) {
    if (n === 3) for (const [k, v] of fields(from, to)) if (k === 3) out.prefix = !!v;
    if (n !== 1) continue;
    let piece = '',
      score = 0,
      type = 1;
    for (const [k, a, b] of fields(from, to)) {
      if (k === 1) piece = text.decode(data.subarray(a, b));
      if (k === 2) score = view.getFloat32(a, true);
      if (k === 3) type = a;
    }
    const id = out.scores.push(score) - 1;
    if (type === 2) out.unknown = id;
    if (type === 6) out.bytes[parseInt(piece.slice(3, 5), 16)] = id;
    if (type === 1 || type === 4) {
      out.ids.set(piece, id);
      out.longest = Math.max(out.longest, [...piece].length);
    }
  }
  return out;
}
export function toPieces(p: Pieces, text: string): number[] {
  const plain = text.normalize('NFKC').replace(/\s+/g, ' ').trim();
  if (!plain) return [];
  const c = [...((p.prefix ? ' ' : '') + plain)].map(x => (x === ' ' ? '▁' : x)),
    n = c.length;
  const best = new Float64Array(n + 1).fill(-Infinity),
    from = new Int32Array(n + 1),
    id = new Int32Array(n + 1);
  const low = Math.min(...p.scores) - 10;
  best[0] = 0;
  for (let i = 0; i < n; i++) {
    let one = false;
    for (let k = 1, s = ''; k <= p.longest && i + k <= n; k++) {
      s += c[i + k - 1];
      const at = p.ids.get(s);
      if (at === undefined) continue;
      if (k === 1) one = true;
      if (best[i] + p.scores[at] > best[i + k]) {
        best[i + k] = best[i] + p.scores[at];
        from[i + k] = i;
        id[i + k] = at;
      }
    }
    if (!one && best[i] + low > best[i + 1]) {
      best[i + 1] = best[i] + low;
      from[i + 1] = i;
      id[i + 1] = -1;
    }
  }
  const out: number[] = [];
  for (let i = n; i > 0; i = from[i]) {
    if (id[i] >= 0) out.unshift(id[i]);
    else if (p.bytes.length) out.unshift(...Array.from(new TextEncoder().encode(c[i - 1]), b => p.bytes[b]));
    else out.unshift(p.unknown);
  }
  return out;
}
