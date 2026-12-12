"""Build a dispatcher extension for the installed PyTorch and a built K2RT KL1 library."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import torch
from torch.utils.cpp_extension import include_paths,library_paths

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("libdir",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--resident",action="store_true",help="require resident FP32 support")
    profiles=parser.add_mutually_exclusive_group()
    profiles.add_argument("--card",action="store_true", help="require the logical card backend")
    profiles.add_argument("--legacy",action="store_true", help="build the original small-K profile only")
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    include=here.parents[1]/"include"
    libs=args.libdir.resolve()
    flags=["c++","-shared","-std=c++17","-O2","-g0","-fPIC","-pthread",
           "-D_GLIBCXX_USE_CXX11_ABI="+str(int(torch.compiled_with_cxx11_abi()))]
    flags += ["-I"+str(p) for p in [include,*include_paths()]]
    flags += ["-L"+str(p) for p in [libs,*library_paths()]]
    flags += [str(here/"storage.cpp"),"-Wl,-z,defs","-Wl,-rpath,$ORIGIN","-lk2rt-kl1","-lk2rt",
              "-ltorch_cpu","-ltorch","-lc10","-o",str(args.output)]
    root=here.parents[1]
    tensor_files=[(libs/name).is_file() for name in ("libk2rt_tensor.so","k2rt-tensor-worker")]
    if not args.legacy and (args.resident or any(tensor_files)):
        if not all(tensor_files):
            parser.error("resident tensors require libk2rt_tensor.so and k2rt-tensor-worker")
        flags[1:1]=["-DK2RT_ENABLE_RESIDENT"]
        flags.insert(flags.index("-lk2rt"),"-lk2rt_tensor")
        print("PyTorch resident FP32 enabled",flush=True)
    elif args.resident:
        parser.error("--legacy excludes --resident")
    card_files=[(libs/name).is_file() for name in ("libk2rt_card.so","k2rt-card-worker")]
    use_card=not args.legacy and (args.card or any(card_files))
    if use_card and not all(card_files):
        parser.error("the logical card installation needs both libk2rt_card.so and k2rt-card-worker")
    if use_card:
        flags[1:1]=["-DK2RT_ENABLE_CARD"]
        flags.insert(flags.index("-lk2rt"),"-lk2rt_card")
    print("PyTorch backend:", "logical card plus small-K" if use_card else "legacy small-K",flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        obj=Path(scratch)/"matmul.o"
        subprocess.run(["cc","-std=c11","-O2","-fPIC","-Wall","-Wextra","-Werror",
                        "-I"+str(include),"-I"+str(root/"backends/kl1"),"-c",
                        str(root/"tensor/matmul_integer.c"),"-o",str(obj)],check=True)
        flags[1:1]=["-DK2RT_ENABLE_INT_MM","-I"+str(root/"tensor"),
                    "-I"+str(root/"backends/kl1"),str(obj)]
        subprocess.run(flags,check=True)

if __name__=="__main__":main()

