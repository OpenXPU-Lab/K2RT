"""Pass the standalone CPU mock executable as argv[1]."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/admission'))
from transfer64 import transfer64,check

exe=Path(sys.argv[1])
payload=bytes(range(64))
for src in (0,1):
    data,result=transfer64(src,1-src,payload,worker=exe)
    check(data==payload and [e['pd'] for e in result['endpoints']]==[src,1-src],'transport result')
for case in [(0,0,payload),(1,1,payload),(0,2,payload),(-1,1,payload),(True,0,payload),(0,1,payload[:-1]),(0,1,payload+b'!')]:
    try: transfer64(*case,worker=exe)
    except ValueError: pass
    else: raise AssertionError(case)
for fault in ('owner','pci','alloc','copy','wait','read','mismatch','free'):
    os.environ['K2RT_TEST']=fault
    try: transfer64(0,1,payload,worker=exe)
    except ValueError: pass
    else: raise AssertionError(fault)
print('host mock: 2 directions, 7 argument and 8 lifecycle rejection cases passed')
