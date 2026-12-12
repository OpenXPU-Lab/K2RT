"""Verify dynamic imports of a closed copy-only executable and its owner library."""
import struct

API=set('xpu_current_device xpu_device_get_attr xpu_free xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create xpu_stream_destroy xpu_wait'.split())


def guard(ok,msg):
    if not ok:raise ValueError(msg)


def imports(blob):
    guard(blob.startswith(b'\x7fELF\x02\x01\x01') and struct.unpack_from('<H',blob,18)[0]==62,'ELF64 x86 host')
    offset=struct.unpack_from('<Q',blob,40)[0]
    width,n=struct.unpack_from('<HH',blob,58)
    guard(width==64 and 0<n<512 and offset+width*n<=len(blob),'bad section table')
    secs=[struct.unpack_from('<IIQQQQIIQQ',blob,offset+j*width) for j in range(n)]
    tabs=[s for s in secs if s[1]==11]
    guard(len(tabs)==1 and tabs[0][9]==24,'dynsym')
    sym=tabs[0]
    strings=secs[sym[6]]
    guard(strings[1]==3,'dynstr')
    data=blob[strings[4]:strings[4]+strings[5]]
    found=set()
    for pos in range(sym[4],sym[4]+sym[5],24):
        key,_,_,idx,_,_=struct.unpack_from('<IBBHQQ',blob,pos)
        name=data[key:].split(b'\0',1)[0].decode('ascii')
        if name.startswith('xpu_'):
            guard(idx==0,'unexpected SDK interposition')
            found.add(name)
        guard(name not in ('dlopen','dlsym','dlvsym','dlmopen'),'late SDK resolution')
    return found


def verify(exe,owner,with_stream=True):
    names=imports(exe.read_bytes())
    expected=API if with_stream else API-{'xpu_stream_create','xpu_stream_destroy'}
    guard(names==expected,'expected copy-only XRE imports')
    if owner:
        guard(not imports(owner.read_bytes()),'unexpected SDK dependency in owner')
    return sorted(names)
