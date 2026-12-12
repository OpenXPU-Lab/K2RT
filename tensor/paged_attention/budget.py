"""No timing estimates. Single-sequence resident payloads before any debug traffic."""
import json

def cost(n,reuse):
    page=256
    slots=(n+4+255)//256
    capacity=page*slots
    tables=(slots+15)//16*64
    end=n+3
    rows=end-reuse
    layers=16
    tasks=12
    waves=((n-reuse+7)//8+3)*layers
    pairs=layers*24*(end*(end+1)-reuse*(reuse+1))//2
    maps=sum((t+4095)//4096 for t in range(reuse+1,end+1))*tasks*layers
    h2d_q=layers*rows*tasks*576+waves*64
    h2d_kv=layers*(rows*4*576+(tables if reuse==0 else 0))
    return dict(prompt=n,reuse=reuse,content=4,committed_kv=end,capacity=capacity,layer_pages=slots,
                arena_one=tables+capacity*4*576,arena_16=layers*(tables+capacity*4*576),
                launches=waves,pairs=pairs,h2d_q=h2d_q,h2d_kv=h2d_kv,h2d=h2d_q+h2d_kv,
                d2h_pv=rows*layers*24*1024,
                gm_read_kv=pairs//2*576,gm_read_maps=maps*64,
                gm_read_query=waves*16*64+rows*layers*tasks*576)
if __name__=="__main__":
    print(json.dumps(dict(planning_only=True,device=False,stages=[cost(n,r)
          for n,a in [(16,8),(256,128),(4096,2048),(200000,199936)] for r in [0,a]]),indent=2))
