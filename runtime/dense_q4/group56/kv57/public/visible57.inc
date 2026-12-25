// SPDX-License-Identifier: MIT
// Both CL programs use the ordinary stream of synchronous Flash. The 1 KiB
// temporary contains two 64-word arrays and two separate reducer outputs.
static void visible57(FlashState &s,int id,const void *k,const void *v,const void *mask,
                      const Tensor4Layout &pk,const Tensor4Layout &pv,const Flash4Layout &p){
    load_kernel(s.visible57_scan,"kunlun-kv-max-visible57",id);
    load_kernel(s.visible57_reduce,"kunlun-kv-max-reduce",id);
    native_reserve(s.visible57_partial,id,1024);
    void *peaks=s.peaks->data();
    auto buf=static_cast<char*>(s.visible57_partial->data());
    void *km=buf,*vm=buf+256,*kg=buf+512,*vg=buf+768;
    int hm=p.mask.type==InputType::f16;
    int none=-1,count=64,zero=0;
    native_launch(s.visible57_scan,{native_arg(k),native_arg(v),native_arg(mask),native_arg(km),
        native_arg(pk.ne[1]),native_arg(p.q.ne[1]),native_arg(pk.ne[0]),native_arg(pk.ne[2]),
        native_arg(pk.nb[1]),native_arg(pk.nb[2]),native_arg(pv.nb[1]),native_arg(pv.nb[2]),
        native_arg(p.mask.nb[1]),native_arg(hm)},16);
    // Original reducer, no dirty row, no previous maximum, no seed.
    native_launch(s.visible57_reduce,{native_arg(peaks),native_arg(km),native_arg(vm),
        native_arg(zero),native_arg(zero),native_arg(count),native_arg(km),native_arg(vm),
        native_arg(none),native_arg(none),native_arg(kg),native_arg(vg),
        native_arg(none),native_arg(none)},8);
    ++s.visible57_calls;
    s.visible57_rows+=p.q.ne[1];
    s.visible57_half+=hm;
    s.visible57_m1+=p.q.ne[1]==1;
}
