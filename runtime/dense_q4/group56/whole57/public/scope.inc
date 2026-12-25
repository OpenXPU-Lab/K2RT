// SPDX-License-Identifier: MIT
// Only borrowed during the synchronous recursive flash_attention call.
struct Block57 {
    const void *k,*v,*mask;
    const Flash4Layout &parent;
    int next=0;
    const void *peaks=nullptr,*first_k=nullptr,*first_v=nullptr;
    Tensor4Layout pk{},pv{};
    static bool same(const Tensor4Layout &a,const Tensor4Layout &b){
        if(a.type!=b.type)return false;
        for(int i=0;i<4;++i)if(a.ne[i]!=b.ne[i]||a.nb[i]!=b.nb[i])return false;
        return true;
    }
    bool part(const void *k_,const void *v_,const void *mask_,const Flash4Layout &p)const{
        int count=std::min(128,parent.q.ne[1]-next);
        Tensor4Layout wanted=parent.mask;wanted.ne[1]=count;
        return count>0 && p.q.ne[1]==count && p.y.ne[2]==count && k==k_ && v==v_ &&
               same(parent.k,p.k)&&same(parent.v,p.v)&&same(wanted,p.mask) &&
               static_cast<const char*>(mask)+size_t(next)*wanted.nb[1]==mask_;
    }
    bool consume(const void *k_,const void *v_,const Tensor4Layout &a,const Tensor4Layout &b,
                 const void *buffer,int rows){
        if(next<0 || next>=parent.q.ne[1] || rows!=std::min(128,parent.q.ne[1]-next))return false;
        if(!next){pk=a;pv=b;peaks=buffer;first_k=k_;first_v=v_;}
        if(!buffer || !k_ || !v_ || peaks!=buffer || first_k!=k_ || first_v!=v_ ||
            !same(pk,a) || !same(pv,b))return false;
        next+=rows;
        return true;
    }
};
struct Borrow57 {
    Block57 *&where;
    Borrow57(Block57 *&slot,Block57 *b):where(slot){require(!slot);where=b;}
    ~Borrow57(){where=nullptr;}
    Borrow57(const Borrow57&)=delete;
    Borrow57& operator=(const Borrow57&)=delete;
};
