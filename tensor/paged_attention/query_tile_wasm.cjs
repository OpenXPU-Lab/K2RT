const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const [image, evidence] = process.argv.slice(2);
const { exports: kernel } = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(image)));
const round = (n, width) => Math.ceil(n / width) * width;
function run(request, arena, size, table) {
  const q = 1024 * 1024 + 64;
  const a = q + request.length + 128;
  const y = a + arena.length + 128;
  const end = y + size + 64;
  const pagesNeeded = Math.max(0, Math.ceil((end-kernel.memory.buffer.byteLength)/65536));
  if (pagesNeeded) kernel.memory.grow(pagesNeeded);
  const mem = Buffer.from(kernel.memory.buffer);
  mem.fill(0xcd, q-64, end);
  request.copy(mem, q);
  arena.copy(mem, a);
  kernel.run(q, request.length, a, arena.length, y, size, table);
  assert(mem.subarray(q, q+request.length).equals(request));
  assert(mem.subarray(a, a+arena.length).equals(arena));
  for (const [p, n] of [[q, request.length], [a, arena.length], [y, size]]) {
    assert(mem.subarray(p-64,p).every((v) => v===0xcd));
    assert(mem.subarray(p+n,p+n+64).every((v) => v===0xcd));
  }
  return [Buffer.from(mem.subarray(y,y+size)), Array.from({length: 5}, (_, i) => kernel.count(i))];
}

const file = (folder, name) => fs.readFileSync(path.join(evidence, folder, name));
const req = file('a1','request.bin');
const arena = file('a1','arena.bin');
const expected = file('a1','result.bin');
const [actual, dma] = run(req, arena, expected.length, 64);
assert(actual.equals(expected));
assert(actual.equals(file('t1','actual.f32')));
assert.deepEqual(dma, [56320,1536,193536,196608,393216]);
for (let n=1; n<8; n++) {
  const tail = Buffer.from(req.subarray(0,64+n*12*576));
  tail.writeUInt32LE(n,4);
  const bad = Buffer.from(arena);
  for (let h=0; h<4; h++) bad.fill(0xff,64+(h*8+n)*576,64+(h*8+8)*576);
  assert(run(tail,bad,n*24*1024,64)[0].equals(expected.subarray(0,n*24*1024)));
}
console.log(JSON.stringify({realWords:actual.length/4, bitwise:true, futureMutations:7,
  requestRead:dma[0], mapRead:dma[1], kvRead:dma[2], spillRead:dma[3], outputWrites:dma[4]}));

function analytic(rows, shapes) {
  const page=256, slots=Math.ceil(rows/page), table=round(slots*4,64);
  const pages=Buffer.alloc(table+slots*page*576), prefix=new Int32Array(rows+1);
  for (let row=0; row<rows; row++) {
    const logical=Math.floor(row/page), slot=slots-1-logical;
    pages.writeUInt32LE(slot,logical*4);
    const base=table+(slot*page+row%page)*576;
    const value=row%127-63;
    prefix[row+1]=prefix[row]+value;
    for (let b=0; b<8; b++) {
      const v=base+272+b*34;
      pages.writeUInt16LE(0x3c00,v);
      pages.fill(value&255,v+2,v+34);
    }
  }
  for (const [start,count] of shapes) {
    const query=Buffer.alloc(64+count*576);
    [start,count,1,1,page,slots].forEach((n,i) => query.writeUInt32LE(n,i*4));
    const [y,counts]=run(query,pages,count*2048,table);
    let total=0;
    for (let t=0; t<count; t+=4) total+=start+Math.min(t+4,count);
    assert.equal(counts[2],total*576);
    for (let t=0; t<count; t++) {
      const n=start+t+1;
      for (let j=0; j<512; j++) assert(Math.abs(y.readFloatLE((t*512+j)*4)-prefix[n]/n)<1e-5);
    }
    console.log(JSON.stringify({analyticStart:start, queries:count, words:y.length/4, kvRead:counts[2]}));
  }
}
analytic(4352,[[0,1],[253,2],[254,3],[254,4],[253,5],[4094,9],[4090,127],[4090,128]]);
analytic(200192,[[200188,4]]);
console.log('PASS generated kernel through freestanding host transport');
