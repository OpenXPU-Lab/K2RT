# SPDX-License-Identifier: Apache-2.0
"""Offline binding and receipt arithmetic. No native loader or submission."""
from contextlib import ExitStack
import re
import hashlib,json,math,mmap,os,stat,struct,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def need(ok,msg):
    if not ok:raise ValueError(msg)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def _decode_record(b, bound):
    def unique(items):
        obj=dict(items)
        need(len(items)==len(obj),'duplicate fields')
        return obj
    need(len(b)<=bound,'record size')
    return json.loads(b,object_pairs_hook=unique)
def decode(b):
    return _decode_record(b,65536)
def parse(path):
    with open(path,'rb') as f:return decode(f.read(65537))
def sha(data):return hashlib.sha256(data).hexdigest()
def stamp(fp):
    st=os.fstat(fp.fileno())
    need(stat.S_ISREG(st.st_mode),'regular file')
    return [st.st_dev,st.st_ino,st.st_size,*divmod(st.st_mtime_ns,10**9),*divmod(st.st_ctime_ns,10**9)]
def layout(layers,ff,m,*,capacity=256):
    need(type(m) is int and 1<=m<=64,'short row count')
    return _storage(layers,ff,m,capacity)


def _storage(layers,ff,m,capacity):
    """Shared arithmetic after short or wide admission has selected a legal row count."""
    need(type(layers) is int and 0<layers<=64 and type(ff) is int and ff in (5632,6144)
         and type(capacity) is int and (capacity in (256,512) or
             (capacity in (768,1024) and m in (128,129))),'layout')
    packed=layers*18*(2*2048**2+2*2048*256+3*2048*ff)//32
    private=capacity*(1024*layers+4+8*m)+(2*layers+1)*8192
    scratch=12*m*(2048+ff)
    reserved=packed+private+scratch+2*8192*m+512*(7*layers+4)
    arena=(reserved+4095)//4096*4096
    need(arena<=2<<30,'arena')
    return dict(private=private,scratch=scratch,reserved=reserved,packed=packed,arena=arena)


def role(t):
    return [t.name,t.offset,t.size,t.shape[0],t.shape[1] if len(t.shape)==2 else 1,
            {'F32':0,'Q4_0':2,'Q6_K':14}[t.dtype]]
def physical_source(program,model_stamp,input_stamp,m,*,capacity=256):
    src=_source_fields(program,model_stamp,input_stamp,m,capacity)
    src.update(layout(src['layers'],src['ff'],m,capacity=capacity))
    return src


def _source_fields(program,model_stamp,input_stamp,m,capacity):
    kv=program.kv
    layers=len(program.layers)
    f=program.layers[0].matrices[4].shape[1]
    need(kv.capacity==capacity and kv.max_append==m and program.vocab<=131072 and
         (kv.dim,kv.heads,kv.kv_heads) in ((128,16,2),(64,32,4)) and
         all(l.matrices[4].shape[1]==f for l in program.layers),'variant')
    roles=[role(t) for l in program.layers for t in (*l.matrices,*l.norms)]
    roles.extend(map(role,(program.final_gamma,program.embedding,program.head)))
    need(model_stamp[2]==program.file_bytes,'model bytes')
    return dict(v=73,model=model_stamp,input=input_stamp,ids=1,layer=0,layers=layers,m=m,
          d=kv.dim,h=kv.heads,hk=kv.kv_heads,ff=f,eps=program.epsilon_bits,base=program.rope.freq_base_bits,
          scale=kv.scale_bits,header=program.header_bytes,vocab=program.vocab,roles=roles)

PROJECTIONS=('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down')


def projection_shapes(s):
    l,f,v=(s[x] for x in ('layers','ff','vocab'))
    roles=s['roles']
    need(len(roles)==9*l+3,'roles')
    shapes=((2048,2048),(2048,256),(2048,256),(2048,2048),(2048,f),(2048,f),(f,2048))
    for layer in range(l):
        for i,(name,(k,n)) in enumerate(zip(PROJECTIONS,shapes)):
            a,_,length,rows,cols,typ=roles[9*layer+i]
            need((a,length,rows,cols,typ)==(f'blk.{layer}.{name}.weight',k*n*18//32,k,n,2),'projection')
    need(roles[-2][2:]==[1152*v,2048,v,2] and roles[-1][2:]==[1680*v,2048,v,14],'endpoints')
    return shapes

def word_list(x,n):
    return type(x) is list and len(x)==n and all(type(i) is int and 0<=i<1<<64 for i in x)


def stack_owner(report, src, model_sha256):
    """Common short graph/generation fields. Validate counters, never infer a launch."""
    b = report.get('binding')
    count = 7*src['layers']
    need(word_list(b, 3+count) and min(b)>0 and b[2]==int(model_sha256[:16],16)
         and len(set(b[3:]))==count, 'binding')
    for key, size in (('paths',8),('workspace',4),('arena',3)):
        need(word_list(report.get(key), size), key)
    live, peak, backings = report['arena']
    need(live==src['reserved'] and live<=peak<=src['arena'] and backings==1, 'arena')
    return dict(binding=b, paths=report['paths'], workspace=report['workspace'],
                arena=report['arena'], roots=[4,4,7,0,0,0])


def source_wire(src):
    """Match the field order in Source::describe(), which the guarded CLI compares as text."""
    keys = ('v','model','input','ids','layer','layers','m','d','h','hk','ff','eps','base',
            'scale','header','vocab','arena','reserved','packed','scratch','private','roles')
    need(set(keys)==set(src), 'source fields')
    return {k:src[k] for k in keys}


def audit(src,binding,ops,samples):
    """ops contain (stage,pos,m,selection). m=0 is a rollback to pos."""
    layers=src['layers']
    need(len(samples)==len(ops)+1 and len(ops)>0,'missing sample')
    need(word_list(binding,3+7*layers) and min(binding)>0 and
         len(set(binding[3:]))==7*layers,'binding')
    calls=rows=committed=discarded=cuts=0
    fences=0
    paths=[0]*8
    peak=[0]*4
    journal=[]
    for j,snapshot in enumerate(samples):
        if j:
            stage,pos,m,pick=ops[j-1]
            if not m:
                need(pos<committed,'truncate')
                discarded+=committed-pos
                cuts+=1
            else:
                need(pos==committed and 1<=m<=src['m'] and pick in (0,1,2),'position')
                rows+=m
                calls+=1
            committed=pos+m
        done=calls*layers
        cursor,dense,flash,kv,ws,buckets=snapshot
        need(word_list(ws,4) and word_list(dense,8) and dense[-1]>=fences and word_list(buckets,8)
             and all(a>=b for a,b in zip(buckets,paths)),'workspace, fences, paths')
        expected=[[binding[0],binding[1],1+calls*(layers+2)+cuts,committed],
            [7*layers,7*layers,src['packed'],0,7*done,0,0,dense[-1]],
            [done,done,done,done,rows*layers,7*done],
            [done,done,1024*rows*layers,done,calls,rows,cuts,discarded],ws,buckets]
        need(canonical(snapshot)==canonical(expected),'sample drift at '+str(j))
        if not j:
            need(not any(buckets),'nonfresh Dense paths')
        else:
            before=samples[j-1]
            if not m:
                # Only the cursor and the two truncation fields advance.
                need(snapshot[1:3]==before[1:3] and snapshot[4:]==before[4:],
                     'cut mutated data-plane statistics')
            delta=lambda k:[a-b for a,b in zip(snapshot[k],before[k])]
            ds=delta(1)
            fs=delta(2)
            ks=delta(3)
            # Source formula for ROW58 scratch demand, independent of pool growth.
            pad=(committed+255)//256*256
            want=m*src['h']*(4*pad+8*src['d']+32)
            journal.append(dict(stage=stage,position=pos,m=m,selection=pick,revision=cursor[2],
                uploads=ds[0],dense_calls=ds[4],flash_calls=fs[1],flash_rows=fs[4],
                k=ks[0],v=ks[1],written_bytes=ks[2],completed_layers=ks[3],commits=ks[4],
                accepted_rows=ks[5],cuts=ks[6],discarded=ks[7],fences=ds[7],paths=delta(5),
                workspace=ws,logical_flash_request=want))
        peak=list(map(max,zip(peak,ws)))
        paths=buckets
        fences=dense[-1]
    return dict(weights=samples[0][1][:4],initial=samples[0][4],first=samples[1][4],
                last=samples[-1][4],max_sampled=peak,log=journal)

class Stream:
    def __init__(self,fp,pin,width):
        self.file=fp
        self.pin=pin
        self.size=4*width
        self.seen=hashlib.sha256()
        self.teacher={}

    def take(self,key):
        stage,pos=key
        data=self.file.read(self.size)
        need(len(data)==self.size and all(map(math.isfinite,memoryview(data).cast('f'))),'FP32 row')
        self.seen.update(data)
        if stage=='teacher':self.teacher[pos]=data
        if stage in ('replay','restore'):need(data==self.teacher[pos],'stale replay')
        return data

    def finish(self):
        need(not self.file.read(1) and self.seen.hexdigest()==self.pin,'archive')

def nll(x,label):
    best=max(x)
    return (best-x[label])+math.log(math.fsum(math.exp(v-best) for v in x))

NAMES=('prefill','teacher','replay','dirty','restore')
MODES=('ALL','LAST','NONE')


def read(path,pin,n=65536):
    need(not path.is_symlink() and path.is_file(),'regular file')
    with path.open('rb') as fp:data=fp.read(n+1)
    need(len(data)<=n and sha(data)==pin,'file identity')
    return data

def head_rows(plan,event):
    """Physical output rows and CPU consumer rows may differ at the final wave."""
    return int(event[10]>0) if plan.get('selection')==3 else event[10]


def entries(report):
    """Preserve both a row's causal frontier and its actual batch extent."""
    p=report['plan']['prefix']
    for event,e in enumerate(report['events']):
        if e[0]==5:continue
        stage,at,src,m,pick,rev=e[:6]
        for j in range(m-head_rows(report['plan'],e),m):
            pos=at+j
            yield dict(stage=NAMES[stage],position=pos,source=src+j,visible_rows=pos+1,
                event=event,revision=rev,start=at,m=m,pick=MODES[pick],local=j,
                padded_keys=((at+m+255)//256)*256,
                target_index=pos+1 if stage<2 and pos+1<p+6 else None)

def save_private(folder,report,selected):
    # Only call after authenticating both entire streams including unused suffixes.
    folder.mkdir(mode=0o700,parents=False,exist_ok=False)
    def write(name,blob):
        fd=os.open(folder/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
        with os.fdopen(fd,'wb') as fp:
            need(fp.write(blob)==len(blob),'short write')
            fp.flush()
            os.fsync(fp.fileno())
    for pos,pair in selected.items():
        for name,data in zip(('hidden','scores'),pair):
            write(str(pos)+'.'+name+'.f32',data)
    data=canonical(report).encode()
    write('index.json',data)
    return sha(data)


def capture_all(folder,pin,review,*,wide,take):
    need(sys.byteorder=='little','FP32 LE')
    pins=decode(read(folder/'positions.json',pin))
    need(set(pins)=={'model','input','plan','receipt','hidden','scores','contract','identity'} and
         all(type(v) is str and re.fullmatch('[0-9a-f]{64}',v) for v in pins.values()),'pins')
    r=decode(read(folder/'receipt.json',pins['receipt']))
    stats=review(r,pins)
    p=r['plan']
    v,tokens=p['source']['vocab'],p['prefix']
    raw=read(folder/'ids.i32',pins['input'],tokens*4)
    ids=[x for x, in struct.iter_unpack('<i',raw)]
    need(len(ids)==tokens and all(0<=x<v for x in ids),'ids')
    need(type(take) in (tuple,list) and len(take)<=32 and all(type(i) is int and 0<=i<tokens for i in take)
         and len(set(take))==len(take),'requested subset')
    picked={}
    index=[]
    hit=[]
    loss=[]
    with ExitStack() as stack:
        streams=[]
        for name,width in [('hidden',2048),('scores',v)]:
            f=folder/(name+'.f32')
            need(f.is_file() and not f.is_symlink(),'regular file')
            streams.append(Stream(stack.enter_context(f.open('rb')),pins[name],width))
        for i,q in enumerate(entries(r)):
            need(i==q['source']==q['position'] and q['stage']=='prefill','position')
            h,z=(s.take(('prefill',i)) for s in streams)
            q['target_index']=i+1 if i+1<tokens else None
            if i+1<tokens:
                values=memoryview(z).cast('f')
                label=ids[i+1]
                hit.append(int(max(range(v),key=values.__getitem__)==label))
                loss.append(nll(values,label))
                q['target_nll']=loss[-1]
            q.update(returned=i,visible=sha(raw[:4*(i+1)]),hidden=sha(h),scores=sha(z))
            if wide:
                q.update(head_event=q['event'],head_rows=q['m'],query_tile=q['local']//128,
                     query_rows=min(128,q['m']-128*(q['local']//128)),final_norm='stack')
            if i in take:picked[i]=(h,z)
            index.append(q)
        for s in streams:s.finish()
    need(len(index)==tokens and len(loss)==tokens-1 and set(picked)==set(take),'coverage')
    route=dict(prefix=tokens,selection='ALL',dirty=0,capacity=p['capacity'],vocab=v,source=pins['model'],
               identity=pins['identity'],contract=pins['contract'],receipt=pins['receipt'],
               plan=pins['plan'],input=pins['input'],binding=r['binding'])
    if wide:
        route.update(edition=p['edition'], width=p['source']['m'],head='cpu-q6_k-4',mask=0,capture=0)
    summary=dict(first=0,last=tokens-1,primary=tokens,complete_512=tokens==512,targets=tokens-1,
                 top1_hits=sum(hit),nll_sum=math.fsum(loss),replay_checked=0,restore_checked=0,
                 physical_kv=False,price=None)
    standard=None if tokens!=512 else dict(start=256,stop=511,targets=255,top1_hits=sum(hit[256:]),
                                           nll_sum=math.fsum(loss[256:]))
    return dict(route=route,summary=summary,stats=stats,index=index,standard=standard),picked
