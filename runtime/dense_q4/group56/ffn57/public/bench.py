# SPDX-License-Identifier: Apache-2.0
"""Apply to the disposable QUEUE56 independent component harness. This is
a diagnostic only. Each layout runs both segmented and tail on identical X."""
from pathlib import Path
from hashlib import sha256
p=Path('bench.cpp')
if sha256(p.read_bytes()).hexdigest()!='a0ccd713fea777a5f47892aa5ab6e0af0f6cec720abe5fbc14c59b22f0b2a751':
    raise ValueError('expected unmodified QUEUE56 FFN')
s=p.read_text()
def edit(x,y):
    global s
    if s.count(x)!=1:raise ValueError(x)
    s=s.replace(x,y)
edit('    const auto ff=number', '    require(plan || diag,"diagnostic only");\n    const auto ff=number')
edit('const std::string order=diag?"ABC":"ABCABBABAABBCCBCBBCACCACAAC";',
     '''require(pair,"set K2RT_QUEUE56_PAIR=1");
        const std::string order="ABCDEFGHI";
        const auto fixed=v;''')
edit('            const auto pre=', '''            v=fixed;
            int reuse=-1;
            if(arm>='D'){
                // D:E X in H and Y in G, F:G X in H and Y in U, H:I X in Y.
                if(arm<='G'){
                    reuse=arm<='E'?0:1;
                    v.x=v.h;v.x.offset+=64;
                    v.y[2]=v.y[reuse];v.y[2].offset+=64;
                }else v.x=v.y[2];
                check(transfer(ctx,static_cast<char*>(v.x.root)+v.x.offset,input.data(),b.io,
                               kunlun::host_to_device),"alias input");
            }
            const auto pre=''')
edit("v.segmented=arm=='B';","v.segmented=(arm-'A')%2;")
edit("            phase(arm=='A'?",'''            const std::string stage=std::string("ffn57_")+arm;
            if(arm>='D')phase(stage.c_str());
            else phase(arm=='A'?''')
edit('else ok=kunlun::common_q4_queue56', '''else if(arm>='D')ok=kunlun::common_q4_queue57(*ctx->workspace,kernel,v,r);
                else ok=kunlun::common_q4_queue56''')
edit('                if(!runs){','''                if(reuse>=0 && j==reuse){
                    auto expected=gold[j];
                    std::memcpy(expected.data()+16,gold[3].data(),b.io);
                    require(!std::memcmp(expected.data(),data,bytes),"overwritten projection and Y");
                }else if(reuse>=0 && j==3){
                    require(std::all_of(data,data+bytes/4,[](uint32_t z){return z==guard_word;}),"unused Y slot");
                }else if(!runs){''')
edit(r'\"arms\":[\"original\",\"segmented\",\"tail\"]',r'\"diagnostic57\":\"ABCDEFGHI\"')
edit(r'\"same_words_per_comparison\"',r'\"slot_words_per_read\"')
p.write_text(s)
