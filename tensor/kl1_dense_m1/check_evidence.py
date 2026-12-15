# SPDX-License-Identifier: Apache-2.0
"""Offline consistency checks on aggregate public evidence and optional cold builds."""
import argparse,csv,hashlib,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def data(name):
    with (root/name).open(encoding='ascii',newline='') as f:return list(csv.DictReader(f))
def run(conv,hc):
    for file,h in (
        ('pilot.csv','79cfac3cb21faa45784aad8c1454b47d0d3fbda01f361badb25d79bb848f877a'),
        ('weights.csv','c681d8bde39b4f3d6dea748bebf16e7a1075984b56bfce5e96040f02a34ef3ca'),
        ('profile.csv','decc74eb70dcd82184210e7f2e6dbc1737ba7d2657a44097290458f40b63a4f4'),
        ('slots.txt','0de7d4c07665fa2f17ec9c4e9ad002a293b1cd85a4312328b5ed6f1dd626af47')):
        check(sha((root/file).read_bytes())==h,file)
    trace=data('profile.csv')
    for g in range(3,10):
        field=f'graph{g}_us'
        total,=[int(row[field]) for row in trace if row['role']=='Total']
        check(sum(int(row[field]) for row in trace if row['role']!='Total')==total,g)
    pilot=data('pilot.csv')
    for arm,n in [('dense03',1),('dense04',2)]:
        rows=[r for r in pilot if r['window']==arm]
        check([r['order'] for r in rows]==['AB','BA','AB','BA'],arm)
        for r in rows:
            check(int(r['launches'])==n and int(r['waits'])==1,arm)
            check(int(r['cpu_total_ns'])==int(r['cpu_encode_ns'])+int(r['cpu_dot_ns']),arm)
            check(int(r['device_total_ns'])>=sum(int(r[k+'_ns']) for k in ('device_encode_pad','upload','op','download')),arm)
            check(int(r['op_ns'])>=int(r['wait_ns'])+int(r['submit_ns']),arm)
        cpu,device=[statistics.median(int(r[k+'_total_ns']) for r in rows) for k in ('cpu','device')]
        print(arm,'CPU ns',cpu,'K200 ns',device,'ratio',round(device/cpu,3))
    records=data('stages/builds.csv')
    check(sorted(r['name'] for r in records)==['gdn_conv','hc_bridge','hc_pre'],'stage set')
    for r in records:
        name=r['name']
        folder=conv if name=='gdn_conv' else hc
        check(sha((root/'stages'/r['source']).read_bytes())==r['source_sha256'],name)
        if folder is None: continue
        for side in ('a','b'):
            base=folder/side/name
            raw=base.with_suffix('.bin').read_bytes()
            check(sha(base.with_suffix('.elf').read_bytes())==r['elf_sha256'],name)
            check(len(raw)==int(r['image_bytes']) and sha(raw)==r['image_sha256'],name)
            n=(len(raw)+63)//64*64
            check(int(r['upload_bytes'])==n and sha(raw.ljust(n,b'\0'))==r['upload_sha256'],name)
        print('checked both builds',name)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--conv',type=Path)
    a.add_argument('--hc',type=Path)
    args=a.parse_args()
    run(args.conv,args.hc)
