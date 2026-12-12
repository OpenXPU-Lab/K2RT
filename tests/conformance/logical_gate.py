"""Strict allowlist and per-PD task gates for the physical card tests."""
import os
import re
from replay import require

FC={
'k2rt-card-bench':'324527a8894eeaced8fabac80341fd6326dc7f9e3845466902a97f780e4ccdf3',
'k2rt-card-worker':'1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd',
'libk2rt.so':'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5',
'libk2rt_card.so':'479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915'}
CAP={
'k2rt-capacity':'a73f99790f362e61fb6ae8619967413c7d9712f74b60f4e1537f19b2dfdd7ca5',
'libk2rt_reduce.so':'d2c10117207862feecc0e7678391349bb507ffeb03909ed7d027690039ddd0bd',
'libk2rt.so':FC['libk2rt.so']}
PINS={'fc':FC,'cap':CAP,'model':{'check.py': '132952cc10d1fdceec2c10245f11860364b4d3550059b934206094ddb2903f90', 'convert.py': '2d7e3fde6f57a56960a775ba92103b9b22a4712a3cedb329053ed17400f7aa11', 'input.bin': '68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2', 'k2rt-card-worker': '1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd', 'libk2rt-ort-card.so': 'd4cd0d8101e7f0f7f6d9ab800d5ef185e89db5fe13d14e7cd3acfa2303e4291d', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': '479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915', 'model.onnx': '1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7', 'run.sh': 'c7f329e1250f60651c78530ee7b52437c64757b7342e652e7bcaf991329b2d47', 'telemetry.py': '73fa1a9d91a1c087fe20a555321e2ffc9b9a753e157a14d3d224c2aaccc9fc1f'}}
PINS['parallel']={'check.py': '132952cc10d1fdceec2c10245f11860364b4d3550059b934206094ddb2903f90', 'convert.py': '2d7e3fde6f57a56960a775ba92103b9b22a4712a3cedb329053ed17400f7aa11', 'input.bin': '68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2', 'k2rt-card-worker': '1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd', 'libk2rt-ort-card.so': '90b52eb81b8f09e451483de190774a0cfbf75c321e59c7293d88e91f687bee6a', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': '479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915', 'model.onnx': '1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7', 'parallel.py': 'e7be6ea6c304e7597dee83a97884fbeda001c7b7ac3c03f22c1a0bdb77ad09ed', 'run.sh': '7213971ef895910e1e443c6b37f548b4ef36fc5717670df7d7e02982975e1511', 'telemetry.py': '8c66bcbae353ff6c5fdb97a10c2dbbd8de96af5856c85b59287502e1db260323'}
PINS['graph']={'libk2rt.so':FC['libk2rt.so'],'k2rt-capacity-graph':'3f4127e46fd5d549fba71f9cee8014886046233c39be63f7fdea087716ab0285'}
PINS['torch']={'check_card.py': '27a07b2b42a745afa482148b1a57fc81c394e4128e7c46fa234eb02688614560', 'check.py': '06c2711f5fee9501d182434f9e6b272fc2b2bb5a1b1b83466bed2d9b024f0a27', 'k2rt_torch.so': '89e4be0b7c213e015a5f330c951b179a3727eca9961038c16d6c2a39d7afac57', 'k2rt-card-worker': '1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd', 'libk2rt_card.so': '479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915', 'libk2rt-kl1.so': 'f9854a7da7069777e189e876326fb501311317f5c2a5aa1bea0de9315a74851e', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'run.sh': '87e80ac1b43341a4ce3045b2f26fe33505c49959c905cb269a1abc5d0ce0b10d'}
PINS['adaptive']={'check.py': '132952cc10d1fdceec2c10245f11860364b4d3550059b934206094ddb2903f90', 'convert.py': '3f70eaf1d1b644c06cc8d034e5f2f3bc17a1e17200f08f90df90b0f32137eb53', 'input.bin': '68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2', 'k2rt-card-worker': '1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd', 'libk2rt-ort-card.so': '04337025587e17161e68005e462a0e2e9c04d626d93fd16f379e05e64c28e4fc', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': '479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915', 'model.onnx': '1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7', 'parallel.py': '51b9f2024ca91c886e31fb44ca49c7873b5a2a5f881fa07dc4ba27c56c47166d', 'run.sh': 'dd28dd001529debd4c5b7e9afa21444577b9ca942db16200e016f8c5a3a4ae0b', 'telemetry.py': '8c66bcbae353ff6c5fdb97a10c2dbbd8de96af5856c85b59287502e1db260323'}
PINS['afc']={'k2rt-card-bench': '324527a8894eeaced8fabac80341fd6326dc7f9e3845466902a97f780e4ccdf3', 'k2rt-card-worker': 'fd0d37377132a95f8565eff35e240e8163d1ebfcb91f24d669978de5c0755dc9', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': 'e936ac79f1179332ef006dd94d7d99ce3b9887295eb791028a4effb99d011354'}
PINS['acap']={'k2rt-capacity': '0fbc61f385fbe0afff800cedc697855cde171605cb4fe27488435eb68821b577', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_reduce.so': '4f7fa1c37472c750cf6635829b828f7910bb96d3ddccf7a91645e00c9e3a0423'}
PINS['contest']={'k2rt-admission': 'b6c7824f2d6e3d52ec3de9195b67e6621add8201f7ed73d25c9a4a9040fdc74b', 'k2rt-card-worker': 'fd0d37377132a95f8565eff35e240e8163d1ebfcb91f24d669978de5c0755dc9', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': 'e936ac79f1179332ef006dd94d7d99ce3b9887295eb791028a4effb99d011354', 'libk2rt_reduce.so': '4f7fa1c37472c750cf6635829b828f7910bb96d3ddccf7a91645e00c9e3a0423'}
PINS['background']={'check.py': '132952cc10d1fdceec2c10245f11860364b4d3550059b934206094ddb2903f90', 'convert.py': '3f70eaf1d1b644c06cc8d034e5f2f3bc17a1e17200f08f90df90b0f32137eb53', 'input.bin': '68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2', 'k2rt-card-worker': '1f24c2f7a820dd14d9909053bda0fb0de615b89b05aadacb0a6207d4d0088fdd', 'libk2rt-ort-card.so': '6ac7bcc4c1a4f4dd6410bb9f9b54ed990a1df21ae65d6508c522d37fa814b86e', 'libk2rt.so': 'e8187000c328793380c85e9c5cb9ea15df90820fdad0f4462f7fad5b6d2e77e5', 'libk2rt_card.so': '479ed424fc361b2aeb5a53518f43b26af22f32a2a0576d5b31b23b8b3c199915', 'model.onnx': '1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7', 'parallel.py': 'babfe2cedb133bb3e9824d89a7467b62cc06ae112afdcebe884c8d8a2e107e2f', 'run.sh': '808e073211e988221ddf285e54a90eb56d8173e49f56c566be5b4db3cb2d9788', 'telemetry.py': 'cf12e407c214421d600263fa0792b65b5b4a61ef6bc117c124f252eac08a62c3'}
PINS['pipeline']={'libk2rt.so':FC['libk2rt.so'],'k2rt-pipeline':'c97d6c932aa095f720c05f5ddbe8c3413a7858f5d404bbeda30b9ddc73c5334a'}
PINS['pcap']={'libk2rt.so':FC['libk2rt.so'],'k2rt-capacity':'f03ffa3d5839828f829651680ecb68574e3b326fdae704f4b38612fb6214d1b8'}
PINS['pgraph']={'libk2rt.so':FC['libk2rt.so'],'k2rt-capacity-graph':'0033863ea99ea81cc696f3eef81ccd4f889aef816dc51143cdcaFd2f04ed918d'.lower()}
PINS['irelease']={
    'inspect-load.py': 'ba631e050656d54a43ed185eb2594adc5a1c1db1d88ecb8bb87c4e6fa7c47b81',
    'k2rt-admission': 'b6c7824f2d6e3d52ec3de9195b67e6621add8201f7ed73d25c9a4a9040fdc74b',
    'k2rt-batch-bench': '3e665c2a23e67490808697506cc4f91b3cc2a4f580c694a72be84bc2a82563a1',
    'k2rt-capacity': '0f14a1d3bc7896d4b9747ec42fc5005ec269b1f62be7d47369b60ff912987e81',
    'k2rt-capacity-graph': 'df89c3e17b7a7dad9f83b6964e58d3c1f0d942abe58c690dff648cc24110d6bf',
    'k2rt-card-bench': '7106f297ffc4ebe1acb2d51caf59f8f4a32df6f14015dab189633e6e8adeb0e8',
    'k2rt-card-worker': 'ddf07c8842c32a68ca0c62657c82bb08eab36eec57f92d19f233a7e6b0afb0cb',
    'k2rt-pipeline': 'c97d6c932aa095f720c05f5ddbe8c3413a7858f5d404bbeda30b9ddc73c5334a',
    'k2rt_torch.so': '89e4be0b7c213e015a5f330c951b179a3727eca9961038c16d6c2a39d7afac57',
    'libk2rt-kl1.so': 'f9854a7da7069777e189e876326fb501311317f5c2a5aa1bea0de9315a74851e',
    'libk2rt-ort-card.so': '6ac7bcc4c1a4f4dd6410bb9f9b54ed990a1df21ae65d6508c522d37fa814b86e',
    'libk2rt.so': '91a34e1826735ca3d97751a95e2fb41afcd2b98f68ae312e174254ffe4fa5ac9',
    'libk2rt_card.so': '522037865092d8ce2ae1038c7d523b8a55994e7611380cdfb1f06ef0ed787a86',
    'libk2rt_reduce.so': '1377dc2294005bd872ac0c767fa15f03e4c3dbfc29699f14c9c3b28dc3e324f1',
    'libk2rt_stage.so': 'c766d39783fbff2283d4fd546fbca666a76b20d48cc59b9e72c3b52738fb8dae',
    'ort-run.sh': 'c831915c45542e25bebf84f9e4288996385fcc4dee16a35dbaf606d64971b88c',
    'ort/check.py': '132952cc10d1fdceec2c10245f11860364b4d3550059b934206094ddb2903f90',
    'ort/convert.py': '3f70eaf1d1b644c06cc8d034e5f2f3bc17a1e17200f08f90df90b0f32137eb53',
    'ort/input.bin': '68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2',
    'ort/model.onnx': '1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7',
    'ort/parallel.py': 'babfe2cedb133bb3e9824d89a7467b62cc06ae112afdcebe884c8d8a2e107e2f',
    'ort/telemetry.py': 'cf12e407c214421d600263fa0792b65b5b4a61ef6bc117c124f252eac08a62c3',
    'torch-run.sh': '57dc73fee80ca35e211dec8c01e4e82728adc5215dd13ffb6bf3864c44843939',
    'torch/check.py': '06c2711f5fee9501d182434f9e6b272fc2b2bb5a1b1b83466bed2d9b024f0a27',
    'torch/check_card.py': '27a07b2b42a745afa482148b1a57fc81c394e4128e7c46fa234eb02688614560',
}
PINS['frelease']={**PINS['irelease'],
    'k2rt-pipeline':'ab720b5c414b3746a3c5aa2da8aecb391c90edd32da0e211cc44f58f8fa37e25',
    'libk2rt_stage.so':'524ce79735639b9dace3153bd8242ee92834b8820bb5426a66e3b7afa6c24ab5',
}
ROOT=os.environ["K2RT_LOGICAL_WORK_ROOT"]
SDK=os.environ["K2RT_SDK_ROOT"]
INTEGRATED=('bfc','batch','bcontest','ibg','imodel','itorch','icap','igraph','ipipe')
def package(mode):
    if mode=='fpipe':return 'frelease'
    return 'irelease' if mode in INTEGRATED else mode
def env(mode):
    mode=package(mode)
    return dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=os.path.expanduser("~"),LC_ALL='C',
          LD_LIBRARY_PATH=f'{ROOT}/{mode}:{SDK}/xre/so:{SDK}/xdnn/so')
def matrix(stage,m,policy):
    n,k=(256,128) if m==32 else (4096,4096)
    require(m in (32,1024,2048,4096) and policy in ('pd0','pd1','auto','split_n','split_m'),'profile')
    count={'audit':0,'single':1,'host':9 if m<4096 else 7,'device':9 if m<4096 else 7}[stage]
    count_pd=count+int(stage=='device')
    pds={'pd0':[0],'pd1':[1],'split_n':[0,1],'split_m':[0,1],
         'auto':[0,1] if stage=='device' else [min((0,1), key=lambda i: (59826,53319)[i]+(m*n*k-1)//(44353,43889)[i])]}[policy]
    return dict(mode='fc',label=policy,argv=['fc/k2rt-card-bench',stage,str(m),str(n),str(k),policy,str(count)],
                expected=[count_pd if pd in pds else 0 for pd in range(2)],runtime_s=60)
def capacity(stage):
    require(type(stage) is int and stage in (0,1,8,32,64),'capacity stage')
    return dict(mode='cap',label='reduce',argv=['cap/k2rt-capacity',str(stage)],expected=[stage,stage],runtime_s=180)
def model(stage,policy):
    require(policy in ('auto','quota'),'model strategy')
    n={'audit':0,'single':1,'run':15}[stage]
    return dict(mode='model',label=policy,argv=['model/run.sh',policy,stage],
                expected=[n if policy=='quota' else 0,n],runtime_s=90)
def graph(stage):
    require(type(stage) is int and stage in (0,1,8,32,64),'graph stage')
    return dict(mode='graph',label='graph',argv=['graph/k2rt-capacity-graph',str(stage)],expected=[stage*2,stage*2],runtime_s=180)
def parallel(stage,policy):
    require(policy in ('shared','replicas'),'parallel model strategy')
    n={'audit':0,'single':1,'run':15}[stage]
    return dict(mode='parallel',label=policy,argv=['parallel/run.sh',policy,stage],
                expected=[n,n] if policy=='replicas' else [0,2*n],runtime_s=90)
def extra(mode,stage,policy=None):
    if mode=='imodel':
        c=model(stage,policy)
        c['argv'][0]='ort-run.sh'
    elif mode in ('itorch','ibg','icap','igraph'):
        old={'itorch':'torch','ibg':'background','icap':'pcap','igraph':'pgraph'}[mode]
        c=extra(old,stage,policy)
        if mode in ('itorch','ibg'):
            c['argv'][0]='torch-run.sh' if mode=='itorch' else 'ort-run.sh'
    elif mode in ('afc','bfc'):
        require(stage in ('audit','single') and policy=='split_n','FC arbitration')
        c=matrix(stage,32,policy)
    elif mode in ('acap','pcap'):
        require(stage in (0,1),'capacity arbitration')
        c=capacity(stage)
    elif mode=='pgraph':
        c=graph(stage)
    elif mode in ('contest','bcontest'):
        require(stage==0,'zero launches only')
        c=capacity(stage)
        c.update(label='contest',argv=['contest/k2rt-admission','0'])
    elif mode=='background':
        require(policy in ('fixed','background','eager'),'background profile')
        n={'audit':0,'single':3,'run':31,'burst':16}[stage]
        want=[n//2,n-n//2] if policy=='eager' else None if policy=='background' and stage=='run' else [0,n]
        c=dict(label=policy,argv=['background/run.sh',policy,stage],expected=want,runtime_s=120)
    elif mode=='torch':
        require(stage in ('audit','single'),'torch stages')
        c=model(stage,policy)
    else:
        require(mode=='adaptive' and policy in ('fixed','adaptive','eager'),'concurrency')
        n={'audit':0,'single':1,'run':15}[stage]
        want=[0,0] if not n else [0,2*n+1] if policy=='fixed' else [n,n+1] if policy=='eager' else None
        c=dict(label=policy,argv=['adaptive/run.sh',policy,stage],expected=want,runtime_s=120)
    c.update(mode=mode)
    c['argv'][0]=package(mode)+'/'+c['argv'][0].split('/')[-1]
    return c
def calibration(stage,training='pipeline'):
    require(stage in (2,5,8) and training in ('pipeline','fpipe'),'stage for calibration')
    return [f'evidence/{training}-{stage}-{o}-01/{label}' for o,label in
        [('ab','local'),('ab','pipe'),('ba','pipe'),('ba','local')]]
def pipeline(stage,policy,route=None,mode='pipeline',training=None):
    require(mode in ('pipeline','fpipe') or (mode=='ipipe' and policy in ('local','pipe')),'pipeline release')
    require(type(stage) is int and stage in (0,2,5,8) and policy in ('local','pipe','auto'),'pipeline workload')
    if mode=='fpipe' and policy=='auto':
        require(stage==8 and (training=='fpipe' or (training=='pipeline' and route=='local')),'profile test')
    else:
        require(training is None,'unexpected calibration source')
    if policy!='auto':
        require(route is None or route==policy,'diagnostic route')
        route=policy
    require(route in ('local','pipe'),'predicted placement')
    n=max(2,stage)
    files=[ROOT+'/'+rel for rel in calibration(stage,training or 'pipeline')] if policy=='auto' else []
    tasks=[stage,stage] if route=='pipe' else [2*(stage//2),2*(stage-stage//2)]
    low=[512*n,2] if route=='pipe' else [512*(n//2),512*(n-n//2)]
    return dict(mode=mode,label=policy,argv=[package(mode)+'/k2rt-pipeline',str(stage),policy,*files],
                route=route,min_pages=low,expected=tasks,runtime_s=90,**({'training':training} if training else {}))
def batch(stage,m,policy,order):
    if stage=='run':
        require(m==4096 and policy in ('pd0','pd1','auto') and order in ('ab','ba'),'batch comparison')
        want=[28,0] if policy=='pd0' else [0,28] if policy=='pd1' else [28,28]
    else:
        require(m==32 and policy=='split_n' and order=='ab','batch audit')
        want=[{'audit':0,'single':1,'pair':2}[stage]]*2
    return dict(mode='batch',label=policy,argv=[package('batch')+'/k2rt-batch-bench',stage,str(m),policy,order],
                expected=want,runtime_s=120)
def check_case(c):
    a=c['argv']
    mode=c['mode']
    if mode=='batch':reference=batch(a[1],int(a[2]),a[3],a[4])
    elif mode in ('pipeline','ipipe','fpipe'):reference=pipeline(int(a[1]),a[2],c['route'],mode,c.get('training'))
    elif mode in ('torch','adaptive','background','itorch','ibg','imodel'):reference=extra(mode,a[2],a[1])
    elif mode in ('acap','contest','pcap','pgraph','bcontest','icap','igraph'):reference=extra(mode,int(a[1]))
    elif mode in ('afc','bfc'):reference=extra(mode,a[1],a[5])
    elif mode=='fc':reference=matrix(a[1],int(a[2]),a[5])
    elif mode in ('model','parallel'):reference=(model if mode=='model' else parallel)(a[2],a[1])
    else:reference=(capacity if mode=='cap' else graph)(int(a[1]))
    require(c==reference,'invalid workload')
def check_bundle(m):
    mode=m['cases'][0]['mode']
    require(all(c['mode']==mode for c in m['cases']),'mixed window')
    unit=package(mode)
    required={unit+'/'+k:v for k,v in PINS[unit].items()}
    if mode in ('pipeline','fpipe') and m['cases'][0]['label']=='auto':
        require(len(m['cases'])==1,'single calibrated execution')
        for directory in calibration(int(m['cases'][0]['argv'][1]),m['cases'][0].get('training','pipeline')):
            key=directory+'/calibration.bin'
            required[key]=m['files'][key]
    require({k:v for k,v in m['files'].items() if not k.startswith('guard-')}==required,'bundle identity')
    require(m['runtime_files'][0]['sha256']=='9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0'
        and m['runtime_files'][1]['sha256']=='a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e','runtime')
    require(all(re.fullmatch(r'[A-Za-z0-9_./-]+',k) and '..' not in k and not k.startswith('/') for k in m['files']),'paths')
def check_counters(changes,want):
    require(set(changes)=={'0','1'} and len(want)==2,'both PDs required')
    for pd,q in changes.items():
        require(len(q)==8 and all(type(v) is int and v>=0 for v in q) and
                sum(q)==want[int(pd)],'unexpected PD'+pd+' queue activity')
def observed(case,changes,receipt=None):
    want=case['expected']
    if case['mode'] in ('adaptive','background','ibg'):
        profile,stage=case['argv'][1:]
        require(receipt['profile']==profile and receipt['stage']==stage,'adaptive receipt')
        launches=[0,0]
        for i,state in enumerate(receipt['after']):
            owners=state['latest']['owners']
            require(len(owners)==1 and owners[0]['pd']==1-i and state['closed']==1,'adaptive owners')
            launches[1-i]=owners[0]['launches']
        if want is None:
            n={'single':1,'run':15}[stage]
            require(profile==('background' if case['mode']=='ibg' else case['mode']) and receipt['concurrency'] is None and
                    int(stage=='run')<=launches[0]<=n and sum(launches)==2*n+1,'adaptive call count')
            want=launches
        require(want==launches,'per PD launches')
    check_counters(changes,want)
    return want
def admission(devices):
    for pd,q in devices.items():
        require((q['page_bytes'],q['total_pages'])==(131072,64512) and
                0<=q['hbm_pages']<=40960 and q['total_pages']-q['hbm_pages']>=16384,'PD '+pd+' memory gate')
