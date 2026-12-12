"""Reproduce an upstream ONNX node fixture from the locked distribution."""
import hashlib
import pathlib
import struct
import sys
import zipfile

origin = "onnx/backend/test/data/node/test_matmulinteger/"
root = pathlib.Path(__file__).resolve().parent / "onnx"
root.mkdir(exist_ok=True)
wheel = pathlib.Path(sys.argv[1])
if hashlib.sha256(wheel.read_bytes()).hexdigest() != "92b9d2dece41cc84213dbbfd1acbc2a28c27108c53bd28ddb6d1043fbfcbd2d5":
    raise ValueError("expected the pinned ONNX 1.19.1 wheel")

# Parse just the single-byte TensorProto wire keys and sizes in this fixture.
# Reject any change to shape, scalar type, names, length or encoding.
def tensor(z, file, name, dims, dtype):
    blob = z.read(origin + "test_data_set_0/" + file)
    prefix = b"".join(bytes([8,d]) for d in dims) + bytes([16,dtype,66,len(name)]) + name
    n = (4 if dtype == 6 else 1)
    for d in dims:
        n *= d
    if not blob.startswith(prefix + bytes([74,n])) or len(blob) != len(prefix) + n + 2:
        raise ValueError(file)
    (root / file).write_bytes(blob)
    return blob[-n:]

with zipfile.ZipFile(wheel) as z:
    (root / "LICENSE").write_bytes(z.read("onnx-1.19.1.dist-info/licenses/LICENSE"))
    (root / "model.onnx").write_bytes(z.read(origin + "model.onnx"))
    a = tensor(z,"input_0.pb",b"A",(4,3),2)
    b = tensor(z,"input_1.pb",b"B",(3,2),2)
    az = tensor(z,"input_2.pb",b"a_zero_point",(1,),2)
    bz = tensor(z,"input_3.pb",b"b_zero_point",(1,),2)
    expected = tensor(z,"output_0.pb",b"Y",(4,2),6)

values = struct.unpack("<8i",expected)
control = tuple(sum((a[3*i+k]-az[0])*(b[2*k+j]-bz[0]) for k in range(3))
                for i in range(4) for j in range(2))
if values != control:
    raise ValueError("upstream result did not match independent scalar evaluation")

with (root / "fixture.h").open("w",encoding="ascii",newline="\n") as f:
    f.write("/* Copyright (c) ONNX Project Contributors. K2RT converted test_matmulinteger to C arrays. Apache-2.0. See LICENSE. */\n")
    for name, data in [("a",a),("b",b),("az",az),("bz",bz),("expected",values)]:
        dtype = "int32_t" if name == "expected" else "uint8_t"
        f.write(f"static const {dtype} {name}[] = {{" + ",".join(map(str,data)) + "};\n")
print("ONNX 1.19.1",origin,values)
for path in sorted(root.iterdir()):
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
