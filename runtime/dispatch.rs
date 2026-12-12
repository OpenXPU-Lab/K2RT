use super::*;

#[repr(C)]
#[derive(Copy,Clone)]
pub(super) struct Descriptor {
    pub lengths: [u64;4],
    pub code_address: u64,
}
pub(super) struct Binding {
    pub ids: [u64;4],
    descriptor: Descriptor,
}

#[repr(C)]
struct DispatchApi {
    major: u32, minor: u32, bytes: u32, reserved: u32,
    run: extern "C" fn(Ctx,u64,u64,u64,u64) -> i32,
    bind: extern "C" fn(Ctx,u64,u64,u64,u64,*const Descriptor) -> i32,
}
static DISPATCH_API: DispatchApi = DispatchApi {
    major: 1, minor: 0, bytes: size_of::<DispatchApi>() as u32, reserved: 0, run, bind,
};

#[no_mangle]
pub unsafe extern "C" fn k2rt_dispatch_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&DISPATCH_API)
}

fn validate(o:&Owner, ids:[u64;4], d:Descriptor, ready:bool) -> Result<[u64;4],i32> {
    let mut mask = 0u32;
    let mut addresses = [0u64;4];
    for (j,id) in ids.into_iter().enumerate() {
        let i = o.slot(id)?;
        let bit = 1u32 << i;
        require(mask & bit == 0 && o.allocations[i].len == d.lengths[j])?;
        if j == 3 || (ready && j < 2) { require(o.s.uploaded_mask & bit != 0)?; }
        if ready && j == 2 && o.allocations[i].exchange_pins != 0 { return Err(BUSY); }
        mask |= bit;
        addresses[j] = o.allocations[i].base;
    }
    require(addresses[3] == d.code_address)?;
    Ok(addresses)
}

pub(super) extern "C" fn bind(c:Ctx,x:u64,w:u64,y:u64,code:u64,d:*const Descriptor)->i32 {
    access(c,Some(false),|o| {
        require(!d.is_null() && o.binding.is_none() && o.s.channel == IDLE)?;
        o.live()?;
        let descriptor = unsafe { d.read() };
        let ids = [x,w,y,code];
        validate(o,ids,descriptor,false)?;
        o.binding = Some(Binding { ids, descriptor });
        Ok(())
    })
}

pub(super) fn registered(o:&Owner,ids:[u64;4])->Result<[u64;3],i32> {
    if o.b.setup.is_none() || o.b.launch.is_none() { return Err(-9); }
    let binding = o.binding.as_ref().ok_or(INVALID)?;
    require(binding.ids == ids)?;
    let [x,w,y,_] = validate(o,binding.ids,binding.descriptor,true)?;
    Ok([x,w,y])
}

pub(super) extern "C" fn run(c:Ctx,x:u64,w:u64,y:u64,code:u64)->i32 {
    access(c,Some(false),|o| {
        o.live()?;
        require(o.s.channel == IDLE)?;
        let args = registered(o,[x,w,y,code])?;
        o.issue(0,args)?;
        o.wait(false)
    })
}
