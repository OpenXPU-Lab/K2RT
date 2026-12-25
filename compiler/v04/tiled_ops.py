"""Shape-polymorphic, ordered FP32 elementwise/row kernels."""
from hashlib import sha256
from itertools import combinations
import json
from .commands import Launch,View,overlaps
from .matrix import kernel,require

PINS={"epilogue":"6b8295e62d97bb249debbed69502a5691defb418829794c08314c16cde282d7d",
      "norm":"624258e8736dc54ff145daef73c2708ab7513c269e6d6a7a0923a8a8b9ca5305"}

def _gate(dims):
    n,=dims
    require(0<n<=4194304 and n%16==0,"unsupported gate geometry")
    return (4*n,)*3

def _norm(dims):
    m,k=dims
    require(0<m<=128 and 0<k<=16384 and k%16==0,"unsupported normalization geometry")
    return 4*m*k,4*k,4*m*k

def op(group,variant):
    require(group in PINS and variant in ("scalar","vector"),"unknown row program")
    if group=="epilogue":
        return kernel("k2rt_matrix_silu_"+variant,3,1,_gate)
    return kernel("k2rt_matrix_rms_"+variant,3,2,_norm)

def rewrite(cmd,group,variant,columns):
    require(isinstance(cmd,Launch) and len(cmd.arguments)==4,"expected a row operation")
    *views,rows=cmd.arguments
    require(all(isinstance(v,View) for v in views) and
            not any(overlaps(a,b) for a,b in combinations(views,2)),"row views overlap")
    require(type(columns) is int and type(rows) is int and columns>0 and rows>0,"invalid input extent")
    shape=(rows*columns,) if group=="epilogue" else (rows,columns)
    operation=op(group,variant)
    require(all(v.owner==cmd.owner and v.offset%64==0 and v.size>=n for v,n in
                zip(views,operation.pointer_spans(shape),strict=True)),"row operand extent")
    return Launch(cmd.owner,operation,tuple(views)+shape)

def catalog(root,group,variant):
    from tools.kl1.extract_image import image
    folder=root/group
    raw=(folder/'review.json').read_bytes()
    require(sha256(raw).hexdigest()==PINS[group],"row image admission")
    record=json.loads(raw)["kernels"][variant]
    program=op(group,variant)
    require(program.symbol==record["symbol"] and record["pc"]==0,"row program identity")
    for arm in ("a","b"):
        payload=(folder/arm/(variant+".bin")).read_bytes()
        elf=(folder/arm/(variant+".elf")).read_bytes()
        require(sha256(payload).hexdigest()==record["sha256"]["bin"] and
                sha256(elf).hexdigest()==record["sha256"]["elf"] and
                len(payload)==record["payload_bytes"] and payload==image(elf),"row image mismatch")
    return {program.symbol:(dict(sha256=record["sha256"]["bin"],pc=0,payload_bytes=len(payload),
                                 elf_sha256=record["sha256"]["elf"]),payload)}
