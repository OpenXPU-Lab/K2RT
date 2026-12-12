"""Reconcile two historical sysfs endpoints with the present PCI and copy-only records."""
import argparse
import json
from pathlib import Path
from replay import sha,require,read
from scale import audit,SEQUENCE

def check(history,device,fixtures):
    files=[history/'_raw/p00.log',history/'方向C/_raw/c1_10_probe_min.log']
    expected=['acd6638a76a60bbaaacf0cc3d8a24f9fbfe146e15f759c2c80eff81b778192ca',
              'ea88819733061d9e986dc7ff38246a53ca5c3a3e2734099df653a18ee2693cbc']
    require([sha(p.read_bytes()) for p in files]==expected,'historical source hashes')
    initial=read(device/'initial.json')
    pci=initial['pci']
    require((pci['vendor'],pci['device'],pci['bdf'],pci['driver'])==('0x1d22','0x3684','0000:01:00.0','kunlun'),'PCI identity')
    raw,old=[p.read_bytes().decode('utf-16').encode('utf-8') for p in files]
    for pd in [0,1]:
        require(raw.count(f"/{pci['bdf']}/xpu/xpu{pd}".encode())>=1,'historical mapping')
        require(f'P2P pd{pd}->pd{1-pd}'.encode() in old and f'D2H pd{pd}->host  rc=0 match=True first_diff=-1'.encode() in old,'historical observation')
    now=audit(device,fixtures,SEQUENCE)
    one=now['windows']['transfer-01']
    both=now['windows']['allgather-01']
    require(one['pd1_tasks']==both['pd1_tasks']==0,'transfer counts')
    for receipt in one['cases'].values():
        require(receipt['payload']==receipt['bridge_D2H']==receipt['bridge_H2D']==receipt['seed_H2D']==receipt['verification_D2H']==64,'payload accounting')
        for ep in receipt['endpoints']:
            require(ep['bdf']==pci['bdf'] and ep['H2D']==ep['D2H']==64 and ep['wait_default']==ep['freed']==1,'per-endpoint receipt')
    return dict(historical=[dict(path=p.relative_to(history).as_posix(),sha256=h) for p,h in zip(files,expected)],
                current_boot=now['boot'],pci=pci['bdf'],same_physical_function=True,logical_pds=[0,1],
                link_observed=[pci['current_link_speed'],pci['current_link_width']],native_peer_verified=False,
                hardware_p2p_invoked=False,transport='explicit host staging',directions=['0→1','1→0'],
                transfer_payload_per_direction=64,transfer_io_including_seed_and_verification_per_direction=256,
                allgather_input_per_rank=64,allgather_output_per_rank=128,allgather_io_per_rank=384,
                allgather_sha256=both['cases']['pair']['sha256'],compute_tasks=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('history','device','fixtures'):p.add_argument(k,type=Path)
    args=p.parse_args()
    print(json.dumps(check(args.history,args.device,args.fixtures),indent=2))
