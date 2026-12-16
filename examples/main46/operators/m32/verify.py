# SPDX-License-Identifier: Apache-2.0
"""Public digest and arithmetic replay. Does not read weights or access hardware."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
def check(ok, name):
    if not ok:
        raise ValueError(name)

def load(name, digest):
    data = (root / name).read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, name)
    return json.loads(data)

def verify():
    d = load('device53.json','baa2c7f6fa587e4473941014b7348457271d4597a9c06b3185b863e8769a9169')
    e = load('reads53.json','c99972d6d35a0def916c23841aec8f7687411f25566b1b89024fa22911ca8d17')
    images = load('images.json', e['images'])
    check(set(images) == {'mac32','append','fold32','gather','scatter'}, 'images')
    check((d['stage'],d['price_eligible'],d['reads'])==('DEVICE',False,64),'scope')
    check(len(d['samples']) == len(e['reads']) == 2,'events')
    for i,(role,k,n) in enumerate((('gu',2048,1024),('down',512,2048))):
        t = d['samples'][i]
        check((t['role'],t['k'],t['n'],t['rows']) == (role,k,n,32),'shape')
        check((t['launches'],t['waits']) == (18,1) and
              t['physical_delta']==[[0]*6+[18,0],[0]*8],'queue')
        check(t['same_order_mismatches']==0,'mismatch')
        block = e['reads'][i]
        check(len(block)==32 and len({r['name'] for r in block})==16,'read count')
        check(sum(r['length'] for r in block)==2*15685632,'footprint')
        outputs = {}
        for pre, post in zip(block[:16],block[16:]):
            name = pre['name']
            check((pre['phase'],post['phase'],pre['storage'])==('pre','post','input'),'order')
            check(post['name']==name and post['length']==pre['length'],'region')
            if post['storage']=='input':
                check(pre['sha256']==post['sha256'] and pre['body']==post['body'],'immutable')
                continue
            check(post['storage']=='stored' and name.startswith('m32_'+role+'_'),'ownership')
            key = name.rsplit('_',1)[1]
            suffix = {'dst':'y','meta':'ar'}.get(key,key)
            expected = e['gold']['m32/'+role+'_'+suffix+'.bin']
            check(post['length']==expected['bytes']+512 and post['body']==expected['sha256'],'gold')
            outputs[name] = post['body']
        check(len(outputs)==5 and outputs==t['output_sha256'],'output digests')
        ns = t['submit_ns'] + t['wait_ns']
        check(0<ns==t['submit_wait_ns']<=t['abi_ns'] and ns/32==t['projection_ns_per_row'],'time')
        logical = k*n*110//256
        check(t['logical_weight_bytes']==logical and t['wsd_bytes']==k*n*146//256,'bytes')
        check(t['logical_once_GBs']==logical/ns and t['logical_row_equivalent_GBs']==32*logical/ns,'rate')
        print(role, ns, 'ns', logical/ns, 'GB/s logical once')
    check(d['hbm_snapshots_bytes']['after-binding']==[18087936,0],'HBM')
    print('MOE53 DEVICE manifest replay passed, no pricing')

if __name__ == '__main__':
    verify()
