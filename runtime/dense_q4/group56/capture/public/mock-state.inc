// SPDX-License-Identifier: Apache-2.0
// Host-only Common test double; represent initialized bytes, not a device queue.
struct TestBuffer {
    std::vector<unsigned char> bytes;
    void* data()const{return const_cast<unsigned char*>(bytes.data());}
    size_t size()const{return bytes.size();}
};
struct TestActivation {
    std::unique_ptr<TestBuffer> quant,scale;
    uint64_t epoch=0;
    bool valid=false,profile=false,v7_m1=false,w8_pp=false;
    int w8_quant_mode=0;
};
struct CommonQ4Workspace::Impl {
    std::shared_ptr<TestActivation> activation=std::make_shared<TestActivation>();
    int id=-1,last_rows=0,last_kp=0,last_components=0;
    void *last_values=nullptr,*last_scales=nullptr;
    bool pending=false,preparing=false,post_pending=false,crop_pending=false,crop_running=false,
        tp_mode=false,tp_padded_output=false,prepare_only=false,submit_only=false,post_only=false,crop_only=false;
};
struct CommonQ4ActivationLease::Impl {
    int id=-1,k=0,m=0;
    InputType type=InputType::f32;
    uint64_t epoch=0,generation=0;
    const void* input=nullptr;
    size_t input_bytes=0;
    std::shared_ptr<TestActivation> storage;
    std::vector<CommonQ4ActivationChunk> chunks;
};
CommonQ4Workspace::CommonQ4Workspace():impl_(new Impl{}){}
CommonQ4Workspace::~CommonQ4Workspace(){delete impl_;}
CommonQ4ActivationLease::CommonQ4ActivationLease():impl_(new Impl{}){}
CommonQ4ActivationLease::~CommonQ4ActivationLease(){
    if(impl_->storage && impl_->epoch==impl_->storage->epoch)impl_->storage->valid=false;
    delete impl_;
}
bool CommonQ4ActivationLease::matches(int pd,int k,int m,InputType t,uint64_t g)const {
    return t==impl_->type && impl_->id==pd && impl_->k==k && impl_->m==m && impl_->generation==g &&
      (!impl_->storage || (impl_->storage->valid && impl_->storage->epoch==impl_->epoch));
}
size_t CommonQ4ActivationLease::chunks()const{return impl_->chunks.size();}
static auto& mutex=runtime_mutex();
static First56Counts first56_counts{};
static bool v7_gemv_enabled(){return true;}
static bool w8_pp_enabled(){return true;}
static bool w8_pt_enabled(){return true;}
static bool w8_quant_sdnn_enabled(){return true;}
static bool w8_needs_perrow(int){return true;}
size_t aligned(size_t n){return (n+255)&~size_t(255);}
static bool consuming=false;
static void test_quant(CommonQ4Workspace::Impl& s,int pd,int m,int k){
    auto& a=*s.activation;
    ++a.epoch;
    a.valid=false;
    s.id=pd;s.last_rows=m;s.last_components=m==1?1:2;s.last_kp=k;
    a.quant.reset(new TestBuffer);a.scale.reset(new TestBuffer);
    a.quant->bytes.resize(aligned(m==1?k+256:2*m*k));
    a.scale->bytes.resize(aligned(m==1?k/32*4+256:2*m*4+64));
    s.last_values=a.quant->data();s.last_scales=a.scale->data();
    if(m==1)++first56_counts.m1;else ++first56_counts.pp;
    if(reject==11)s.last_components=0;
    if(reject==12)s.last_scales=nullptr;
    if(reject==13)a.quant->bytes.resize(1);
    if(reject==14)++first56_counts.pp;
}
#include "first56.inc"
