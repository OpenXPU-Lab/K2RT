// Standalone host controls. No imports from the device or SDK.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const folder = process.argv[2];
const read = name => fs.readFileSync(path.join(folder,name));
const plan = JSON.parse(read("manifest.json"));
const mod = new WebAssembly.Module(read("host-wasm.bin"));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const e = new WebAssembly.Instance(mod).exports;
const buf = Buffer.from(e.memory.buffer);
const g = 262144, a = g+64, b = a+16384, y = b+16384, done = y+16384;
const [an,bn,yn] = ["a","b","y"].map(k => BigInt(plan.layouts[k].min_bytes));
assert(an<16384n && bn<16384n && yn+16n<16384n);
const dims = plan.global_size;
const left = read("a.bin"), right = read("b.bin");
assert.equal(BigInt(left.length),an);
assert.equal(BigInt(right.length),bn);
left.copy(buf,a);
right.copy(buf,b);
buf.writeBigUInt64LE(BigInt(dims[0]),g);
buf.writeBigUInt64LE(BigInt(dims[1]),g+8);
buf.writeBigUInt64LE(BigInt(dims[0]+1),g+16);
buf.writeBigUInt64LE(BigInt(dims[1]),g+24);
const out = buf.subarray(y,y+Number(yn)+16);
const clean = Buffer.alloc(out.length,0x52);
clean.copy(out);
e.oracle(a,b,y);
const expected = Buffer.from(out);
function save(key) {
    if (process.argv[3]==="build") fs.writeFileSync(path.join(folder,key+".bin"),out);
    else assert.deepEqual(out,read(key+".bin"));
}
save("oracle");
for (let route=0;route<2;route++) {
    clean.copy(out);
    const args = [route,g,a,an,b,bn,y,yn,done];
    e.reset(route,0);
    for (const [i,v] of [[0,2],[1,0],[1,g+16],[2,0],[3,an-1n],[5,bn-1n],[7,yn-1n],
                         [4,a],[6,a],[6,y+1],[3,2n**64n-1n]]) {
        const bad = args.slice();
        bad[i]=v;
        buf.writeUInt32LE(43,done);
        assert.equal(e.k2rt_opencl_affine(...bad),-1);
        assert.equal(buf.readUInt32LE(done),0);
        assert.equal(e.count(),0);
        assert.deepEqual(out,clean);
    }
    const failure=Math.min(2,plan.graphs);
    e.reset(route,failure);
    assert.equal(e.k2rt_opencl_affine(...args),-6);
    assert.equal(buf.readUInt32LE(done),failure-1);
    assert.equal(e.count(),failure);
    assert.deepEqual(out,clean);
    e.reset(route,0);
    assert.equal(e.k2rt_opencl_affine(...args),0);
    assert.equal(buf.readUInt32LE(done),plan.graphs);
    assert.equal(e.count(),plan.graphs);
    assert.deepEqual(out,expected);
    assert.deepEqual(buf.subarray(a,a+left.length),left);
    assert.deepEqual(buf.subarray(b,b+right.length),right);
    save("route"+route);
}
