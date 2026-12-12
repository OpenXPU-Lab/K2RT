"""Fixed workload contracts for each audited fleet entry."""
import sys
from pathlib import Path
from replay import require
from fleet_app_contract import APP,validate_app

POOLED_FILES={'k2rt-pool-fc':'48f55970a538b433f7609cc8bbbe360c3e12d93bae1320882238fbc448acb869',
              'libk2rt.so':'3cbfa32aa07b8fa3a93e313d4ab40afe9631e5ce11e4041e0f19243237a588bf'}

PACKED_OUTPUT=['add80af3b55355673f142132d5e12b0e0952d3946afe850ab0b15c153e178571',
               '2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83']
PACKED_FILES={'k2rt-packed':'93f3a6adbc1288a96189fbb437192c9ef33cb1d2574dd99ec72ce22e19d8f4bc',
              'libk2rt.so':'4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288',
              'ptq.bin':'be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844',
              'i4.bin':'a9a5d223632aa81b94ef5a676549f1b8bf7b8e7ea22ca1245151bab87d21bfeb',
              'x.bin':'8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37',
              'expected.bin':PACKED_OUTPUT[1],
              'bonsai.ptq':'f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4',
              'repacked-i4.bin':'826119c1fed5f6d1697d7cbdb0656e670939ee1d7b90622b29dc7aae803c5322'}
TRANSPORT_FILES={'entry.sh':'c8fc7f01200e4e15d9fb59d5db9e543f6cdd3fdf81eee2cae28a5bff8840e7e0',
                 'transfer.py':'d00f8b4ea49a356d953669ad929739d2cab6365330182f0ca1a9c294b7664079',
                 'k2rt-transfer':'7c2d5157e203535d5fdc1c9d828d6e378470bbd9753aebb45b94044d57439c48',
                 'libk2rt.so':'6725aba9adeb28a1de4dff75b8a90b18a3980b43aab8a0cdc8b52618fffb13e8'}

FC_HASHES={'small':'af47517931f529174ba664cefe09efc488f289456fdc8750a6508675cca54197',
           'medium':'1e0587fff57f1504dcc00c6f52fcb6ba0f0177341ccd3bc66beda7c4cb8c0bd0',
           'large':'5f513053770a6d7a743da3f0c816e68727ebd538299ce7652d833f9d78947d6e'}
REDUCE_HASHES={'small':'931d3539d7a97a978dca9390b626932573c12d1edac145c63613af0c1e2c3713',
               'medium':'63c6ac8036d9b1a58c31e04c688d2c136825a43bbc83998bd5cb9d3ec2b7bfb3',
               'large':'9ba4df14f468ea2c433c8fa1f2c0fc946708bc9d09cf5e42bb270f7df5bbb956'}
SDK_BINS={'fc':'7652d24fc8d72278533f9b7f8a1234f7be793a09ec0d5371f3807d7091b97771',
          'fc4':'8d6927d6ac7e3b64cb1a54164123db36e29cd39e23aa013accaf523900391ce6',
          'reduce':'a44f324ca78b536abe51835ea3d4f80e5e5bac09c3ca19106091a1c0fc6f3af5'}

def scoped_layout(pd):
    require(type(pd) is int and pd in (0,1),'physical endpoint')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/admission'))
    from inspect_kl1 import validate,layout
    legacy=validate(layout('fixed'))
    require(legacy['slots']==[512,384,192,4288,192,2176,256] and
            legacy['order']==['q1','q2','x','w1','tmp','w2','y'] and
            legacy['pci_address']==256 and legacy['model']==0,'fixed layout')
    return dict(legacy,pd=pd)

def expected(mode,n):
    require(type(n) is int and 0<=n<=1797,'bounded request count')
    if mode in ('pool','audit0','audit1'):
        require(n==0,'zero submit')
        return [0,0]
    if mode in ('smoke0','smoke1'):
        require(n==1,'single sentinel')
    elif mode in ('single0','single1','dual'):
        require(n>=2,'workload size')
    else:
        raise ValueError('unrecognized mode')
    if mode=='dual': return [2*((n+1)//2),2*(n//2)]
    return [2*n,0] if mode.endswith('0') else [0,2*n]

def check_counters(changes,want):
    require(set(changes)=={'0','1'} and len(want)==2,'both PDs required')
    for pd,q in changes.items():
        require(len(q)==8 and all(type(v) is int and v>=0 for v in q) and
                sum(q)==want[int(pd)],'unexpected PD'+pd+' queue activity')

def check_case(case):
    mode,n,offset=case['mode'],case['n'],case['offset']
    kind=case.get('variant','fc')
    require(kind in SDK_BINS and (kind=='fc' or mode in ('barrier','fc-run','fc-audit')),'ABI selection')
    require(type(offset) is int and 0<=offset and offset+n<=1797,'input slice')
    if mode in APP:
        return validate_app(case)
    if mode=='pooled':
        stage,pd,profile=case['stage'],case['pd'],case['profile']
        require(type(pd) is int and pd in (0,1) and stage in ('audit','single','run') and
                type(n) is int and n=={'audit':0,'single':1,'run':4}[stage] and offset==0 and
                profile in ('small','medium') and case['argv']==['pooled/k2rt-pool-fc',stage,str(pd),profile]
                and all(type(v) is int for v in case['expected']) and case['expected']==([n,0] if not pd else [0,n])
                and list(case['readbacks'])==['y.bin'] and len(case['readbacks']['y.bin'])==64,'pooled workload')
        return
    if mode in ('packed','transport'):
        profile=case['profile']
        require(type(n) is int and offset==0 and all(type(x) is int for x in case['expected']),'fixed profile')
        if mode=='packed':
            require(n in (0,1) and profile in ('ptq','i4') and case['expected']==[0,n] and
                    case['argv']==['packed/k2rt-packed','run' if n else 'audit',profile] and
                    case['readbacks']=={'y.bin':PACKED_OUTPUT[n]},'packed command or output')
        else:
            require(profile in ('copy','ab','ba') and n==(0 if profile=='copy' else 12) and
                    case['expected']==[n,0] and case['argv']==['transport/entry.sh',profile]
                    and case['readbacks']=={},'transport command')
        return
    if mode=='barrier':
        order=case['order']
        require(order in ('0','1','01','10') and type(n) is int and n==6 and offset==0 and
                case['profile']=='large' and case['argv']==[kind+'/barrier.py',order] and
                case['readbacks']=={} and all(type(v) is int for v in case['expected']) and
                case['expected']==[6*int(str(i) in order) for i in range(2)],'SDK barrier')
        return
    if mode in ('fc-audit','fc-run'):
        pd=case['pd']
        require(type(pd) is int and pd in (0,1) and offset==0,'SDK PD')
        profile=case['profile']
        require(profile in FC_HASHES and type(n) is int and
                n==(0 if mode=='fc-audit' else 1 if profile=='small' else 6),'SDK profile')
        require(case['argv']==[kind+'/k2rt-fc',mode[3:],str(pd),profile],'SDK command')
        hashes=REDUCE_HASHES if kind=='reduce' else FC_HASHES
        require(case['readbacks']==({'y.bin':hashes[profile]} if n else {}),'SDK result pin')
        require(case['expected']==([0,0] if not n else None),'SDK observation mode')
        return
    want=expected(mode,n)
    require(all(type(x) is int for x in case['expected']) and case['expected']==want,'bound task count')
    argv=['pool/entry.sh'] if mode=='pool' else ['sched/entry.sh',mode,str(n),str(offset)]
    require(case['argv']==argv,'entry point or command drift')

def observed(case,changes):
    want=case['expected']
    if want is None:
        require(case['mode']=='fc-run','SDK observation only')
        pd=case['pd']
        want=[0,0]
        want[pd]=sum(changes[str(pd)])
        require(case['n']<=want[pd]<=32*case['n'],'bounded SDK issued counters')
    check_counters(changes,want)
    return want
