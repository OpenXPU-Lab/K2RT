"""App admission is exact. Check every approved combination and tampering."""
from copy import deepcopy
import unittest
from fleet_app_contract import APP,CONV,OUT,POOL_PAIR,check_bundle,command
from fleet_gate import check_case

def cases():
    yield command('reservations','contend','both','pair')
    for stage in OUT:
        for kind in ('ptq','llvm'):yield command('layer',stage,1,kind)
    for stage in ('audit','single','run'):yield command('ort',stage,1,'optdigits')
    for stage in ('audit','full'):
        for pd in (0,1):yield command('torch',stage,pd,'conv320')
    for stage in CONV:yield command('submit',stage,1,'queue')
    for m in ('bonsai','iree'):
        for n in OUT:yield command(m,n)
    for stage in CONV:
        for pd in (0,1):yield command('conv',stage,pd,'conv320')
    for stage in ('audit','run','warm'):
        for kind in ('ptq','llvm'):yield command('codegen',stage,1,kind)

def plan(cs):
    files={c['mode']+'/'+k:v for c in cs for k,v in APP[c['mode']].items()}
    if cs[0]['mode']=='reservations':files.update(POOL_PAIR)
    return dict(cases=cs,files=files)

class Contracts(unittest.TestCase):
    def test_positive(self):
        for c in cases():
            check_case(c)
            if c['mode']!='layer':check_bundle(plan([c]))
        check_bundle(plan([command(k,544) for k in ('bonsai','iree')]))
    def test_layer(self):
        for n in OUT:
            cs=[command('layer',n,1,k) for k in ('ptq','llvm')]
            check_bundle(plan(cs))
            for invalid in [cs[:1],cs[1:],cs[:1]*2]:
                with self.assertRaises(ValueError):check_bundle(plan(invalid))
            if n==544:check_bundle(plan(cs[::-1]))
            else:
                with self.assertRaises(ValueError):check_bundle(plan(cs[::-1]))
            for c in cs:
                with self.assertRaises(ValueError):check_case({**c,'readbacks':{'y.bin':OUT[n]}})
    def test_all_commands(self):
        for c in cases():
            for key,bad in [('n',True),('offset',1),('pd',False),('argv',c['argv']+['--fake']),
                            ('readbacks',{'bogus.bin':'0'*64}),('expected',[0.0,0.0]),('stage','wrong'),('runtime_s',61),
                            ('stdout_contains',[]),('profile','other')]:
                with self.subTest(name=c['label'],key=key),self.assertRaises(ValueError):
                    check_case({**c,key:bad})
    def test_mixed(self):
        c=command('reservations','contend','both','pair')
        with self.assertRaises(ValueError):check_bundle(plan([c,c]))
        with self.assertRaises(ValueError):check_case({**c,'argv':['reservations/entry.sh','--db','/var/lib']})
        for cs in [[command('bonsai',8),command('iree',8)],
                   [command('iree',544),command('bonsai',1)],
                   [command('bonsai',0),command('conv','audit',0,'conv320')]]:
            with self.assertRaises(ValueError):check_bundle(plan(cs))
    def test_binary_swap(self):
        for c in cases():
            m=plan([c])
            for key in list(m['files']):
                bad=deepcopy(m)
                bad['files'][key]='0'*64
                with self.assertRaises(ValueError):check_bundle(bad)
if __name__=='__main__':unittest.main()
