// The starters of onnxruntime ask for 4 GB of address space each, and iPhones refuse the second or third (WebKit 255103, "Out of memory").
// This writes copies into src/ort/ in which every thread says how much it needs: globalThis.ortPages (64 KB each). Run after an update: node ort.mjs
import fs from 'node:fs';
const from = 'node_modules/onnxruntime-web/dist/',
  was = 'new WebAssembly.Memory({initial:256,maximum:65536,shared:!0})';
fs.mkdirSync('src/ort', { recursive: true });
for (const kind of ['', '.jspi', '.asyncify']) {
  const name = `ort-wasm-simd-threaded${kind}.mjs`,
    text = fs.readFileSync(from + name, 'utf8');
  if (text.split(was).length !== 2) throw new Error(`${name} has changed`);
  fs.writeFileSync(
    `src/ort/${name}`,
    text.replace(was, 'globalThis.ortMemory=new WebAssembly.Memory({initial:256,maximum:globalThis.ortPages||65536,shared:!0})'),
  );
}
