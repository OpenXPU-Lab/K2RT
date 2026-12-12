"""Pack the two admitted KL1 images into the fixed HAL ABI and native image table."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess

EXPECTED = ("d1c276182a73dab8836caf8e874a06bfaa8f2fa46e33c875591158e4f19d803a",
            "5e5c947e36ee181febecdc16031a83a9342e9910cd5d011d1aac1b5fecec129e")
ROWS16 = ("d5f7355715daa7bcf6d67ccc449e9c76888331871b6b8a3b505a21cce1486981",
          "35d2b6768240ed940f5555fd97634432172eabfe395c6317441cabd20aa825e4")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("quant.mlir.in"))
    args = parser.parse_args()
    out = args.out.resolve()
    inputs = [(args.images/f"q{i}.bin").read_bytes() for i in (1,2)]
    mlir = args.template.read_text(encoding="utf-8")
    header = ""
    rows16=os.environ.get("K2RT_ROWS16")=="1"
    expected=ROWS16 if rows16 else EXPECTED
    for i, data in enumerate(inputs, 1):
        if sha(data) != expected[i-1]:
            raise ValueError(f"q{i} image identity mismatch")
        mlir = mlir.replace(f"@HEX{i}@",data.hex()).replace(f"@N{i}@",str(len(data)))
        header += f"static const unsigned char q{i}_image[] = {{\n"
        for j in range(0,len(data),16):
            header += ", ".join(f"0x{b:02x}" for b in data[j:j+16]) + ",\n"
        header += "};\n"
    if rows16 != (mlir.count("kl1-pd1-rows16-q")==2):
        raise ValueError("template and physical layout disagree")
    if rows16 and (mlir.count("(%t : !hal.buffer)[%z, %n1024]")!=2 or
                   mlir.count("(%y : !hal.buffer)[%z, %n1024]")!=1):
        raise ValueError("bad rows16 bindings")
    out.mkdir(parents=True,exist_ok=True)
    (out/"quant.mlir").write_text(mlir,encoding="utf-8")
    subprocess.run(["iree-compile","--compile-from=hal","quant.mlir","-o","quant.vmfb"],
                   cwd=out,check=True)
    dump = subprocess.check_output(["iree-dump-module","quant.vmfb"],cwd=out)
    (out/"quant.dump").write_bytes(dump)
    vmfb = (out/"quant.vmfb").read_bytes()
    meta = {"template_sha256":sha(args.template.read_bytes()),"vmfb":{"sha256":sha(vmfb),"size":len(vmfb)}}
    for i, data in enumerate(inputs,1):
        if vmfb.count(data)!=1:
            raise ValueError(f"expected exactly one embedded q{i} image")
        meta[f"q{i}"] = {"sha256":sha(data),"size":len(data),"offset":vmfb.index(data)}
    (out/"qimages.h").write_text(header,encoding="ascii")
    (out/"graph.inc").write_text("static const unsigned char graph[] __attribute__((aligned(64))) = {"
                                  + ",".join(map(str,vmfb))+"};\n",encoding="ascii")
    (out/"pack.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="ascii")
    print(meta)


if __name__=="__main__":
    main()
