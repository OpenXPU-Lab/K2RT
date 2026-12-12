"""Validate frozen application manifests using caller-supplied, bundle-relative inputs."""
from replay import require
GGUF='inputs/bonsai.gguf'
W5='inputs/conv320'
COMMON={'libk2rt.so':'4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288',
        'ptq.bin':'be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844',
        'x.bin':'8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37'}
APP={
 'reservations':{'entry.sh':'b0b824858198afce104b780f793a8d84ddb7dad5d2a60dcac106b6f9ac15e8d7',
                 'window.py':'10d768e1982f4ec52c80af420c9672c31131117ca0ed3a99c98eb0835c936317',
                 'reserve.py':'4bf3601dee8726b2eb60363231adaff19ab9e530b6c61966e3d13ec54a2217aa'},
 'submit':{'k2rt-submit':'853040e0949b6c1a8b27b8f4c9711f368b2caeeaf67e19436a14f000b6751fcf',
           'libk2rt.so':COMMON['libk2rt.so']},
 'bonsai':{**COMMON,'k2rt-gate':'21a686937ba1b3d8aa248f896ce246dfab31ef76e0cb139ac85cb57557ae64c9'},
 'iree':{**COMMON,'k2rt-gate':'64ad0b0672b9ebafd2d511019f4c0986289a048b5b508297ca78498e1c48dc2e'},
 'conv':{'k2rt-conv':'9fa2266782c182168b1bba282e5fff48993fb4ccf655dbdcd5a8108782956e32',
    'libk2rt.so':'3cbfa32aa07b8fa3a93e313d4ab40afe9631e5ce11e4041e0f19243237a588bf'},
 'codegen':{**COMMON,'k2rt-codegen':'d8d6f1c87de27c186a1038ab6b94b9a6219c4e9ac9ea7969afea1de2590d1d05',
    'llvm.bin':'4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25',
    'expected.bin':'2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83',
    'bonsai.ptq':'f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4'}}
OUT={0:'38723a2e5e8a17aa7950dc008209944e898f69a7bd10a23c839d341e935fd5ca',
     1:'6f33e053e850419d42d90d780a53103e8c6808751e221499d227d5cfa69f837a',
     8:'9c8abffdc339074b3f014d9a00e789faad4ebf226fe3619da38a107e6a6a0ebc',
     544:'e6e2d71767e8bcaebdd5576993c16033052d8c41d0de360039fcf96950754aab'}
IMAGE_OUT={'ptq':{0:'add80af3b55355673f142132d5e12b0e0952d3946afe850ab0b15c153e178571',
                  1:APP['codegen']['expected.bin'],6:'bdab486770cb68207da620274bafa40b2178da001c30ea0fe43c7b8cade3a62f'},
           'llvm':{0:'5dec520a7765b98483edad2fa2efc130ee94987ad8e2e0e394339a24ec5bb197',
                   1:'d448876e7eb78150be40ede6679b3c9c659675f8d7e6784bcb957f00925cf15d',
                   6:'1ccc5bf2fd8fed5004e536748d7d1272501add9bada73304a5c371582b417d0a'}}
EMPTY='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
POOL_PAIR={'pool/k2rt-pool':'8b10c42092b6e3d780a74c13fd24bbfdfed3d64553a2a5c0eb14bd4fa71fdf45',
           'pool/libk2rt.so':'6725aba9adeb28a1de4dff75b8a90b18a3980b43aab8a0cdc8b52618fffb13e8',
           'pool/pair.py':'feed4df15400c62904cb7cd7e134bff64c05e2e37d6ffd4fb7da3d8ab839252d'}
APP['layer']={**COMMON,'llvm.bin':APP['codegen']['llvm.bin'],
              'k2rt-gate':'8862706caa62112be6a48694c179a2fec02c70af18e0c12b7ab7035f4de7a63d'}
LAYOUT={
    'ptq':{0:'a08a95ce2c2ba6bab3877957a07c3573eebd249f5381deb9f1b39e6132aa90df',
           1:IMAGE_OUT['ptq'][1],
           8:'19bbca7eab99feab275760a06526b56dd453a7813c8ff702ac4e79a3612025a8',
           544:'a112ab45cc036c7df3e2cbfdf80ddd40949b9a46171189f56970ebd67bba9c7d'},
    'llvm':{0:'36817d8d21a47540ac84423b62b502a714313cccbd654d85876ec1ad3bdc6099',
            1:IMAGE_OUT['llvm'][1],
            8:'85dfd51ff2b93f33996897d46e6d40ab13f203e6146253d9a575d91ab9dead4b',
            544:'9ad9b676407129936a138cd09c61895b1b4af7c54e7e39ed2d552a6858a2a849'}}
APP['torch']={**APP['conv'],
    'torch_entry.sh':'0e0c994034b79d5bcfcf046127ba02b772694b664b0e2c0b8fe8602c137a278e',
    'torch_case.py':'f0794940ae915f4b6ff94d97d076a85a3d52dc43b50fea7948edee29b999cbb3',
    'torch_conv.py':'4fb902e29ac2e59373d464d5a6863c2abb515bf5352db59d92bd0d164b2a524b'}
FRAMEWORK_INFO='f45f743246e6407cdfe82259e1b0d69a4c5607fef56ea2ac4b91eb3bb027df54'
ORT_REF='ac2e41b3538dd8264ac1ef1946a5df3284e8d7cfd71d0b834c0f4e22b10f2f6c'
APP['ort']={'check.py':'ab16d7b335f3b755016ca50f13f340b925d00ab12c461a5162fa52c0ddc53d51',
   'convert.py':'9f049ea4512b5fcd4b7499ce15f6a72376080039c30811009ff83e6f6b8da5d1',
   'input.bin':'68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2',
   'libk2rt-ort-pool.so':'91462c9b88bfc6f316cc9310a12c381b327fe407745aa67eb9215854d679fe30',
   'libk2rt.so':APP['conv']['libk2rt.so'],
   'model.onnx':'1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7',
   'run.sh':'8361262ca259e1f7ad499caf0defdc24c72c1641799df803975f473b387b0bc6'}
SCORES={'audit':EMPTY,'single':'d082384bc17484a49864f33d14e3094d76272cebe6613b3cf205199be5705931',
        'run':'3a3ce3f59f88ffe2bc1364a1450201c7b5f6fb07b9098bd934150d0f0eac0fbb'}
SUBMIT={0:EMPTY,1:'fa853c1576b43f553dbb07014a8419ed9a6954e81af2815995293e102270a7ae',
        128:'09a215aa1cd59cfa2e41f48f32bdc0e4e28f1c7bb8ac4e325599e5387c80999e'}
CONV={'audit':{'dots.f32':EMPTY,'y.f32':EMPTY},
      'single':{'dots.f32':'5319eb07fac0fe607c8ec97846322559827822ba59250c6daa3463d5f296b487',
                'y.f32':'807c538684eb981bfaf23f23d2b711e012c9ff42cf72a615deca18cf6fa7df48'},
      'full':{'dots.f32':'aaa322ad85ec7bbd3b7d22f250bba835637c0800333bc0081f1735502b9d8bb7',
              'y.f32':'b8e409e13b6c4a27d4f3b7c232573b7dc4198a96f3ea1f5e9e73e8728d568f47'}}
def command(mode,stage,pd=1,profile='gate'):
    if mode=='reservations':
        require(stage=='contend' and pd=='both' and profile=='pair','one cooperating pair')
        return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=0,argv=['reservations/entry.sh'],
            label='paired',offset=0,expected=[0,0],readbacks={},runtime_s=60,
            stdout_contains=['"status": "PASS_RESERVATIONS"'])
    if mode=='layer':
        require(type(stage) is int and stage in OUT and pd==1 and profile in LAYOUT,'full gate profile')
        return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=stage,
            argv=['layer/k2rt-gate',str(stage),profile,GGUF],label=profile,offset=0,expected=[0,stage],
            readbacks={'y.bin':OUT[stage],'physical.bin':LAYOUT[profile][stage]},runtime_s=60,
            stdout_contains=[f'PASS pd=1 tiles={stage} binds=1 launches={stage} allocations=4 frees=4 guards=8'])
    if mode=='ort':
        require(stage in SCORES and pd==1 and profile=='optdigits','ORT profile')
        n={'audit':0,'single':1,'run':15}[stage]
        correct,rows={0:(0,0),1:(122,128),15:(1755,1797)}[n]
        return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=n,argv=['ort/run.sh','1',stage],
            label='pd1',offset=0,expected=[0,n],readbacks={'y.bin':SCORES[stage]},runtime_s=90 if n==15 else 60,
            stdout_contains=[f'PASS ort-pooled pd=1 calls={n} correct={correct}/{rows}'])
    if mode=='torch':
        require(stage in ('audit','full') and pd in (0,1) and profile=='conv320','torch profile')
        n=32 if stage=='full' else 0
        return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=n,argv=['torch/torch_entry.sh',stage,str(pd)],
            label='pd'+str(pd),offset=0,expected=[0,n] if pd else [n,0],readbacks=CONV[stage] if n else {},runtime_s=60,
            stdout_contains=[f'PASS torch-conv pd={pd} stage={stage} calls={n}'])
    if mode=='submit':
        require(stage in ('audit','single','full') and pd==1 and profile=='queue','queue profile')
        n={'audit':0,'single':1,'full':128}[stage]
        return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=n,argv=['submit/k2rt-submit',stage],
            label='pd1',offset=0,expected=[0,2*n],readbacks={'outputs.bin':SUBMIT[n]},runtime_s=30,
            stdout_contains=[f'PASS submit pd=1 graphs={n} launches={2*n} waits={n} allocations=7 frees=7'])
    if mode in ('bonsai','iree'):
        require(type(stage) is int and stage in OUT and pd==1 and profile=='gate','gate tile bound')
        n=stage
        argv=[mode+'/k2rt-gate',str(n),GGUF]
        digest={'y.bin':OUT[n]}
        label=mode
        msg=f'PASS pd=1 tiles={n} binds=1 launches={n} allocations=4 frees=4 guards=8'
    elif mode=='conv':
        require(stage in CONV and pd in (0,1) and profile=='conv320','conv profile')
        n={'audit':0,'single':1,'full':32}[stage]
        argv=['conv/k2rt-conv',stage,str(pd),W5]
        digest=CONV[stage]
        label='pd'+str(pd)
        msg=f'PASS conv pd={pd} calls={n} positions={n*128} filters=320'
    else:
        require(mode=='codegen' and pd==1 and profile in IMAGE_OUT and stage in ('audit','run','warm'),'codegen profile')
        n={'audit':0,'run':1,'warm':6}[stage]
        argv=['codegen/k2rt-codegen',stage,profile]
        digest={'y.bin':IMAGE_OUT[profile][n]}
        label=profile
        msg=f'PASS pd=1 kind={profile} binds=1 launches={n} allocations=4 frees=4 guards=8'
    return dict(mode=mode,stage=stage,pd=pd,profile=profile,n=n,argv=argv,label=label,offset=0,
                expected=[0,n] if pd else [n,0],readbacks=digest,stdout_contains=[msg],runtime_s=60)

def validate_app(case):
    require((type(case['pd']) is int or (case['mode']=='reservations' and case['pd']=='both')) and
            type(case['n']) is int and all(type(x) is int for x in case['expected']) and
            case==command(case['mode'],case['stage'],case['pd'],case['profile']),'application command or counter identity')

def check_bundle(manifest):
    families={c['mode'] for c in manifest['cases']}
    if not families.intersection(APP):return
    require((len(families)==1 and families<=set(APP)) or families=={'bonsai','iree'},'mixed applications')
    require(len(manifest['cases'])<=2 and len({c['stage'] for c in manifest['cases']})==1,'stage ordering')
    if len(families)>1:require(manifest['cases'][0]['stage']==544,'paired interval')
    if families=={'layer'}:
        order=[c['profile'] for c in manifest['cases']]
        require(order==['ptq','llvm'] or (manifest['cases'][0]['n']==544 and order==['llvm','ptq']),'paired layer order')
    want={m+'/'+k:v for m in families for k,v in APP[m].items()}
    if families=={'reservations'}:
        require(len(manifest['cases'])==1,'single reservations window')
        want.update(POOL_PAIR)
    require(want=={k:v for k,v in manifest['files'].items() if not k.startswith('guard-')},'application files')
