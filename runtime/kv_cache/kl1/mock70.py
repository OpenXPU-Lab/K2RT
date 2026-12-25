# SPDX-License-Identifier: Apache-2.0
"""Apply only to a fresh CI work tree after kl1/mock.py --groups."""
from pathlib import Path
import sys


def edit(s, a, b):
    if s.count(a) != 1:
        raise ValueError('mock anchor drift: '+a[:50])
    return s.replace(a, b)


def patch(header, inc):
    # Field 8 and 9 in the fixture are Kp and Np. Keep the FULL plan,
    # including the mock's extra 256 B. Never derive bytes from the new plan.
    header = edit(header, '    int k, n, device;', '''#ifdef K2RT_MOCK70_PAD_BYTES
#error mock padding must not be supplied externally
#endif
#define K2RT_MOCK70_PAD_BYTES 256u
    int k, n, device, kp, np;
    std::size_t scale_offset;''')
    header = edit(header, 'int, int, int pd, int, std::size_t bytes)',
                  'int pk, int pn, int pd, int, std::size_t bytes)')
    header = edit(header, 'device(pd), abi_version(abi)',
                  'device(pd), kp(pk), np(pn), scale_offset(std::size_t(pk/2)*pn), abi_version(abi)')
    header = edit(header, 'size_t prepare_calls{},', 'size_t invalidations{},prepare_calls{},')
    header = edit(header, 'class CommonQ4Workspace {', '''struct Last70 {
    const void *values{}, *scales{};
    int rows{}, kp{}, components{};
};
class CommonQ4Workspace {
    Last70 last70{};''')
    header = edit(header, '    CommonQ4ActivationStatistics activation_statistics()', '''    Last70 quantization() const { return last70; }
    Last70 &mock70() { return last70; }
    CommonQ4ActivationStatistics activation_statistics()''')
    header = edit(header, '    mutable unsigned calls=0;', '''    mutable unsigned calls=0;
    bool captured=false;
    size_t initial_calls=0;
    void reset() noexcept;
    ~CommonQ4ActivationLease() { reset(); }
    CommonQ4ActivationLease()=default;
    CommonQ4ActivationLease(const CommonQ4ActivationLease &)=delete;
    CommonQ4ActivationLease &operator=(const CommonQ4ActivationLease &)=delete;''')
    header = edit(header, 'bool common_q4_prepare(', '''bool common_q4_first56(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,
                       const void *,int,uint64_t,CommonQ4ActivationLease &);
bool common_q4_prepare(''')
    inc = edit(inc, '    return ws && pd==0', '''    return ws && (!captured || (calls && ws->statistics().calls-initial_calls==calls)) &&
        pd==0''')
    inc = edit(inc, '    assert(!i && ws);', '''    if (i || !ws) return {};
    if (captured && fault66==12) return {};''')
    inc = edit(inc, '    ++lease.calls;', '''    ++lease.calls;
    // Preserve logical member numbers, including member 1 in the first call.
    if (lease.captured && fault66==15) throw std::bad_alloc();''')
    inc = edit(inc, '    ++ws.mock66().prepared_matmuls;', '''    if (lease.captured && fault66==14) ws.mock70().scales=nullptr;
    ++ws.mock66().prepared_matmuls;''')
    return header, inc + '\n' + Path(__file__).with_name('first70.inc').read_text(encoding='utf8')


def apply(work):
    work=Path(work).resolve(strict=True)
    h=work/'include/k2rt-ci-common.h'
    i=work/'mock66.inc'
    for f in (h,i):
        if f.resolve()!=f or f.stat().st_nlink!=1:
            raise ValueError('isolated fixture required')
    if (work/'host61.cpp').exists():
        raise ValueError('run before main61/host/prepare.py')
    dense=(work/'dense-mock.cpp').read_text(encoding='utf8')
    for anchor in ('#include "mock66.inc"', 'uint64_t generation; size_t uploads = 0; float scale66',
                   'impl_->k,impl_->n,impl_->k,impl_->n,0,0,impl_->bytes',
                   '    ++launches; ++ws.impl_->stats.calls;'):
        if dense.count(anchor)!=1:
            raise ValueError('not the expected --groups fixture: '+anchor)
    header,inc=patch(h.read_text(encoding='utf8'),i.read_text(encoding='utf8'))
    h.write_bytes(header.encode())
    i.write_bytes(inc.encode())


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('usage: mock70.py WORK')
    apply(sys.argv[1])
