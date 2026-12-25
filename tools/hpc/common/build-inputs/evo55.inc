// SPDX-License-Identifier: MIT
// Include inside q4-common.inc before common_q4_size. No new device ABI.
struct Evo55 {
    int mask=0;
    char route[4][2]{};
    bool trace=false;
    static int slot(int m) { return m==128?0:m==256?1:m==512?2:m==1024?3:-1; }
    static int tiles(int k,int n) {
        int t=(8<<20)/(64*k);
        return std::min(n/64,k==2048?t:(t&~3));
    }
    size_t offset(int k,int n,int block) const {
        return block && (mask&1) ? size_t(tiles(k,n))*64*k : 0;
    }
    size_t extra(int k,int n) const {
        return offset(k,n,1)+((mask&2)?size_t(n-tiles(k,n)*64)*k:0);
    }
    static bool dim(int k,int n) {
        return (k==2048 && (n==256 || n==2048 || n==5632 || n==6144)) ||
               ((k==5632 || k==6144) && n==2048);
    }
    static bool take(const char*& p,char sep,int& value) {
        if (*p<'1'||*p>'9') return false;
        value=0;
        while (*p>='0' && *p<='9') {
            value=value*10+(*p++-'0');
            if(value>16384) return false;
        }
        if(*p!=sep) return false;
        ++p; return true;
    }
    static Evo55 plan(int k,int n) {
        Evo55 r{};
        if (!dim(k,n) || !v7_weight_eligible(k,n) || v7_wave60_eligible(k,n) ||
            v7_wave102_eligible(k,n)!=(k!=2048) || !w8_pp_enabled() ||
            !w8_pt_enabled() || !w8_needs_perrow(k) || !w8_quant_sdnn_enabled() ||
            w8_scratch_force_hbm() || w8_scratch_target_bytes()!=(8u<<20)) return {};
        auto yes=[](const char *var){ auto v=std::getenv(var);return v&&!std::strcmp(v,"1"); };
        r.trace=yes("KUNLUN_HPC55_TRACE");
        const char *p=std::getenv("KUNLUN_HPC55_EVO");
        if(!p || !*p || !std::strcmp(p,"0")) {
            if(k==2048 && n==6144 && yes("KUNLUN_HPC54_AUTO"))
                p="2048x6144x128:direct,2048x6144x512:stage,2048x6144x1024:stage";
            else return {};
        } else if(yes("KUNLUN_HPC54_AUTO")) return {};
        int keys[24][3]{}, used=0;
        for(;;) {
            int a,b,m;
            if (used==24 || !take(p,'x',a)||!take(p,'x',b)||!take(p,':',m)||
                !dim(a,b)) return {};
            const int index=slot(m);
            if(index<0) return {};
            for(int j=0;j<used;++j)
                if(keys[j][0]==a && keys[j][1]==b && keys[j][2]==m) return {};
            keys[used][0]=a; keys[used][1]=b; keys[used++][2]=m;
            const char *q=p;
            while(*p && *p!=',') ++p;
            const bool split=tiles(a,b)<b/64;
            char x=0,y=0;
            if(p-q==6 && !std::memcmp(q,"direct",6)) x=y='d';
            else if(p-q==5 && !std::memcmp(q,"stage",5)) x=y='s';
            else if(split && p-q==2 && q[0]!=q[1] &&
                    std::strchr("dso",q[0]) && std::strchr("dso",q[1])) {
                x=q[0]; y=q[1];
            } else return {};
            if(a==k && b==n) {
                r.route[index][0]=x;
                r.route[index][1]=split?y:0;
                r.mask|=(x!='o'?1:0)|(split&&y!='o'?2:0);
            }
            if(!*p) return r;
            ++p;
        }
    }
};
