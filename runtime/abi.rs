use super::*;

pub(super) type Ptr = *mut c_void;
pub(super) type Const = *const c_void;
pub(super) type Ctx = Ptr;
pub(super) type Open = extern "C" fn(*const Backend,*mut Ctx) -> i32;
type Unary = extern "C" fn(Ctx) -> i32;
type Query = extern "C" fn(Ctx,*mut State) -> i32;
type Close = extern "C" fn(*mut Ctx,*mut State) -> i32;

#[repr(C)]
pub(super) struct Backend {
    pub major:u32, pub bytes:u32, pub pd:u32, pub reserved:u32,
    pub generation:u64, pub stream:u64, pub user:Ptr,
    pub check:Option<extern "C" fn(Ptr,u32,u64,u64)->i32>,
    pub alloc:Option<extern "C" fn(Ptr,u32,u64,*mut u64)->i32>,
    pub release:Option<extern "C" fn(Ptr,u32,u64)->i32>,
    pub upload:Option<extern "C" fn(Ptr,u64,Const,u64)->i32>,
    pub setup:Option<extern "C" fn(Ptr,u32,u64,u64,u64)->i32>,
    pub launch:Option<extern "C" fn(Ptr,u32)->i32>,
    pub wait:Option<extern "C" fn(Ptr,u32)->i32>,
    pub download:Option<extern "C" fn(Ptr,u64,Ptr,u64)->i32>,
    pub destroy:Option<extern "C" fn(Ptr)->i32>,
}
#[repr(C)]
#[derive(Copy,Clone,Default)]
pub(super) struct State {
    pub generation:u64, pub stream:u64, pub serial:u64,
    pub pd:u32, pub channel:u32, pub accepted:u32, pub ambiguous:u32,
    pub failed:u32, pub consumed:u32, pub operation:u32, pub index:u32,
    pub primary:i32, pub drain_error:i32, pub release_error:i32,
    pub release_mask:u32, pub allocated_mask:u32, pub uploaded_mask:u32,
}
#[repr(C)]
pub(super) struct GraphApi {
    major:u32, minor:u32, bytes:u32, reserved:u32,
    pub open:Open,
    pub alloc:extern "C" fn(Ctx,u32,u64,*mut u64)->i32,
    pub upload:extern "C" fn(Ctx,u32,Const,u64)->i32,
    pub launch:extern "C" fn(Ctx,u32,u64,u64,u64)->i32,
    pub wait:Unary,
    pub download:extern "C" fn(Ctx,u32,u64,Ptr,u64)->i32,
    pub query:Query,
    pub fail:extern "C" fn(Ctx,i32)->i32,
    pub drain:Unary, pub close:Close,
}
#[repr(C)]
pub(super) struct BufferApi {
    major:u32, minor:u32, bytes:u32, reserved:u32,
    pub open:Open,
    pub alloc:extern "C" fn(Ctx,u64,*mut u64)->i32,
    pub retain:extern "C" fn(Ctx,u64)->i32,
    pub release:extern "C" fn(Ctx,*mut u64)->i32,
    pub upload:extern "C" fn(Ctx,u64,u64,Const,u64)->i32,
    pub download:extern "C" fn(Ctx,u64,u64,Ptr,u64)->i32,
    pub view:extern "C" fn(Ctx,u64,u64,u64,*mut u64)->i32,
    pub query:Query, pub drain:Unary, pub close:Close,
}
#[repr(C)]
pub struct Request { major:u32, min:u32, max:u32, reserved:u32, capacity:u32 }

pub(super) fn negotiate<T>(req:*const Request,out:Ptr,written:*mut u32,api:&T) -> i32 {
    if written.is_null() { return INVALID; }
    unsafe { written.write(0); }
    if req.is_null() || out.is_null() { return INVALID; }
    let r = unsafe { &*req };
    if r.reserved != 0 || r.min > r.max { return INVALID; }
    let n = size_of::<T>() as u32;
    if r.major != 1 || r.min != 0 || r.capacity < n { return VERSION; }
    unsafe {
        ptr::copy_nonoverlapping((api as *const T).cast::<u8>(),out.cast(),n as usize);
        written.write(n);
    }
    OK
}
#[no_mangle]
pub unsafe extern "C" fn k2rt_q_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&Q_API)
}
#[no_mangle]
pub unsafe extern "C" fn k2rt_buffer_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&BUFFER_API)
}

pub(super) static Q_API: GraphApi = GraphApi {
    major:1, minor:0, bytes:size_of::<GraphApi>() as u32, reserved:0,
    open:q_open, alloc:q_alloc, upload:q_upload, launch:q_launch, wait:q_wait,
    download:q_download, query, fail:q_fail, drain, close,
};
extern "C" fn q_open(b:*const Backend,out:*mut Ctx)->i32 { open(b,out,true) }
// The wider layout belongs to a separately built KL1 profile, never a Cargo default.
#[cfg(k2rt_rows16)]
#[no_mangle]
pub extern "C" fn k2rt_rows16_profile_v1() -> u32 { 1024 }
extern "C" fn q_alloc(c:Ctx,slot:u32,n:u64,out:*mut u64)->i32 {
    #[cfg(k2rt_rows16)]
    const SIZES:[u64;5] = [64,4160,1024,2048,1024];
    #[cfg(not(k2rt_rows16))]
    const SIZES:[u64;5] = [64,4160,64,2048,128];
    access(c,Some(true),|o| {
        let i = slot as usize;
        require(i < 7 && !out.is_null())?;
        let guard = if i < 5 {
            require(n == SIZES[i])?;
            64
        } else {
            require(n <= u32::MAX as u64)?;
            0
        };
        o.allocate(i,n+guard*2)?;
        unsafe { out.write(o.allocations[i].base+guard); }
        Ok(())
    })
}
extern "C" fn q_upload(c:Ctx,i:u32,src:Const,n:u64)->i32 {
    access(c,Some(true),|o| {
        require(i < 7)?;
        o.upload(i as usize,0,src,n)
    })
}
extern "C" fn q_launch(c:Ctx,stage:u32,x:u64,w:u64,y:u64)->i32 {
    access(c,Some(true),|o| o.launch(stage,[x,w,y]))
}
extern "C" fn q_wait(c:Ctx)->i32 {
    access(c,Some(true),|o| if o.queue_target == 0 { o.wait(false) } else { Err(BUSY) })
}
extern "C" fn q_download(c:Ctx,i:u32,off:u64,dst:Ptr,n:u64)->i32 {
    access(c,Some(true),|o| {
        #[cfg(not(feature="code_audit"))]
        require(i < 5)?;
        #[cfg(feature="code_audit")]
        require(i < 5 || (i < 7 && o.graph_ready && !o.graph_started &&
            off == 0 && n == o.allocations[i as usize].len))?;
        o.download(i as usize,off,dst,n)
    })
}
extern "C" fn q_fail(c:Ctx,sdk:i32)->i32 {
    access(c,Some(true),|o| {
        require(sdk != 0)?;
        o.record(BIND_OP,0,sdk)
    })
}

pub(super) static BUFFER_API: BufferApi = BufferApi {
    major:1, minor:0, bytes:size_of::<BufferApi>() as u32, reserved:0,
    open:buffer_open, alloc:buffer_alloc, retain, release, upload, download, view,
    query, drain, close,
};
extern "C" fn buffer_open(b:*const Backend,out:*mut Ctx)->i32 { open(b,out,false) }
extern "C" fn buffer_alloc(c:Ctx,n:u64,out:*mut u64)->i32 {
    access(c,Some(false),|o| {
        require(!out.is_null())?;
        let i = o.allocations.iter().position(|a| !a.occupied()).ok_or(NOMEM)?;
        o.allocate(i,n)?;
        unsafe { out.write(o.allocations[i].id); }
        Ok(())
    })
}
extern "C" fn retain(c:Ctx,id:u64)->i32 {
    access(c,Some(false),|o| {
        o.live()?;
        let i = o.slot(id)?;
        let a = &mut o.allocations[i];
        a.refs = a.refs.checked_add(1).ok_or(NOMEM)?;
        Ok(())
    })
}
extern "C" fn release(c:Ctx,id:*mut u64)->i32 {
    access(c,Some(false),|o| {
        require(!id.is_null())?;
        let i = o.slot(unsafe { id.read() })?;
        if o.s.channel != IDLE { return Err(BUSY); }
        o.identity()?;
        unsafe { id.write(0); }
        o.allocations[i].refs -= 1;
        o.dispose_if_unused(i)
    })
}
extern "C" fn upload(c:Ctx,id:u64,off:u64,src:Const,n:u64)->i32 {
    access(c,Some(false),|o| o.upload(o.slot(id)?,off,src,n))
}
extern "C" fn download(c:Ctx,id:u64,off:u64,dst:Ptr,n:u64)->i32 {
    access(c,Some(false),|o| o.download(o.slot(id)?,off,dst,n))
}
extern "C" fn view(c:Ctx,id:u64,off:u64,n:u64,out:*mut u64)->i32 {
    access(c,Some(false),|o| {
        require(!out.is_null())?;
        o.live()?;
        if o.s.channel != IDLE { return Err(BUSY); }
        let addr = o.allocations[o.slot(id)?].range(off,n)?;
        unsafe { out.write(addr); }
        Ok(())
    })
}
