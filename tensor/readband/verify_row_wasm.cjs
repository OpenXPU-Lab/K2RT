const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');

const [receipt, ...images] = process.argv.slice(2);
const original = fs.readFileSync(receipt);
assert.equal(original.length, 4096 * 4 * 6);

function sample(i) {
  let x = (i + 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return 1 + ((x ^ (x >>> 16)) & 127);
}

for (const image of images) {
  const binary = fs.readFileSync(image);
  const { exports: kernel } = new WebAssembly.Instance(new WebAssembly.Module(binary));
  const input = 2 * 1024 * 1024 + 64;
  const bytes = 4096 * 4096 * 4;
  const output = input + bytes + 128;
  const end = output + 4096 * 4 + 64;
  kernel.memory.grow(Math.ceil((end - kernel.memory.buffer.byteLength) / 65536));
  const words = new Float32Array(kernel.memory.buffer, input, 4096 * 4096);
  const memory = Buffer.from(kernel.memory.buffer);
  const guards = [input - 64, input + bytes, output - 64, output + 4096 * 4];
  for (const x of guards) memory.fill(0xe7, x, x + 64);
  for (let i = 0; i < words.length; i++) words[i] = sample(i);
  const inputHash = crypto.createHash('sha256').update(memory.subarray(input, input + bytes)).digest('hex');
  const result = memory.subarray(output, output + 4096 * 4);
  result.fill(0x7b);
  assert.equal(kernel.run(input, output, 15), 0);
  assert.equal(kernel.output_moves(), 0);
  assert(result.every((n) => n === 0x7b));
  const reads = kernel.run(input, output, 16);
  const writes = kernel.output_moves();
  const control = kernel.sample_control();
  const tile = bytes / reads;
  assert([1024, 2048, 4096, 8192].includes(tile));
  assert.equal(writes, 256);
  if (control) {
    for (let row = 0; row < 4096; row++) {
      assert.equal(result.readFloatLE(row * 4), sample(row * 4096) + sample(row * 4096 + 2048));
    }
    assert(!result.equals(original.subarray(0, result.length)));
  } else {
    for (let rep = 0; rep < 6; rep++) assert(result.equals(original.subarray(rep * result.length, (rep + 1) * result.length)));
  }
  for (const x of guards) assert(memory.subarray(x, x + 64).every((n) => n === 0xe7));
  assert.equal(crypto.createHash('sha256').update(memory.subarray(input, input + bytes)).digest('hex'), inputHash);
  console.log(JSON.stringify({image, mode: 'WebAssembly source replay', inputBytes: bytes,
    fp32Rows: 4096, cols: 4096, readRequests: reads, tile, writeRequests: writes,
    kind: control ? 'sample control' : 'row sum', oracleWordsEqual: control ? 4096 : 4096 * 6,
    guards: guards.length, invalidGeometryRejected: true}));
}
