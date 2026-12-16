"""Audit the fixed panel-8 DMA schedule and device byte accounting."""
import json


def shape(k,n):
    groups,tiles=k//32,n//32
    chunks=groups//8
    active=[
        {(tile,base) for tile in range(cluster,tiles,4) for base in range(0,groups,8)}
        for cluster in range(4)
    ]
    output=set()
    for cluster,domain in enumerate(active):
        count=len(domain)
        work=[]
        for t in range(count):
            tile,base=cluster+(t//chunks)*4,t%chunks*8
            item=tile,base
            assert item in domain
            work.append(item)
            assert (tile*groups+base)*1024+8192<=n*k
            assert (tile*chunks+base//8)*1152+1152<=n*(k//256)*36
            assert base*1024+8192<=k*32 and base//8<16
            if base+8==groups:
                assert tile not in output
                output.add(tile)
        assert len(set(work))==count
        for delay in (0,1,2,3,4,5):
            actual={step-delay for step in range(count+5) if 0<=step-delay<count}
            assert len(actual)==count
    assert len(output)==tiles
    raw=n*k//256*136
    old_meta=n*k//256*12
    meta=n*k//256*36
    p=n*k//32*4
    return dict(k=k,n=n,clusters=4,tiles=tiles,chunks_per_tile=chunks,
        max_per_controller_steps=len(active[0])+5,logical_weight_stream_bytes=n*k,raw_gguf_bytes=raw,
        original_packed_bytes=n*k+old_meta,ew_packed_bytes=n*k+meta,extra_metadata_bytes=meta-old_meta,
        removed_p_write_bytes=p,removed_p_read_bytes=p,net_gm_bytes_removed=2*p-(meta-old_meta),
        l2_1_staged_bytes=4352,l1e_max_vec_exclusive=264,l1e_max_bytes=264*64)


if __name__=="__main__":
    print(json.dumps([shape(2048,12288),shape(4096,2048)],indent=2))
