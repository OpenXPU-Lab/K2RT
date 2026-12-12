"""Substitute admitted SIMD encoders only after plane layouts are final."""
from dataclasses import replace
from hashlib import sha256
from .commands import Launch, check_launch
from .matrix import SCAN, TRIPLE, require

SCAN_VEC=replace(SCAN,symbol="k2rt_matrix_scan_vec")
TRIPLE_VEC=replace(TRIPLE,symbol="k2rt_matrix_encode_triple_vec")
PINS={
    SCAN_VEC: ("scan",1576,"3403ad249a931393ac05905fdb0549bc7eee793403490e711fedf733e316b09e",
               "7dee762351d24f3a8fd22290c584c29c6b3a3fed0f99236e6a210a9f889088e0"),
    TRIPLE_VEC: ("vec",6828,"4e9ae47fd2eaa504f5264ca1d4f4e706f056bf967e1c92df7073e86f320e553a",
                 "fc9d2be7ed3cf19f51ca7646bd7d81f8b2e4300086dfeda59d78395bbdb689c6"),
}

def images(directory):
    admitted={}
    for kind,(name,size,digest,elf) in PINS.items():
        data=(directory/(name+".bin")).read_bytes()
        require(len(data)==size and sha256(data).hexdigest()==digest and
                sha256((directory/(name+".elf")).read_bytes()).hexdigest()==elf,"vector image mismatch")
        admitted[kind.symbol]=(dict(sha256=digest,elf_sha256=elf,payload_bytes=size,pc=0),data)
    return admitted

def transform(steps,caps):
    def lower(step):
        commands=[]
        for op in step.commands:
            if isinstance(op,Launch) and op.kernel in (SCAN,TRIPLE):
                if op.kernel==TRIPLE:
                    k,m,mp=op.arguments[-3:]
                    require(0<k<=16384 and k%64==0 and 1<=m<=mp<=32,"vector geometry")
                op=replace(op,kernel=SCAN_VEC if op.kernel==SCAN else TRIPLE_VEC)
                check_launch(op,op.kernel,caps)
            commands.append(op)
        return replace(step,commands=tuple(commands))
    return tuple(map(lower,steps))
