//! Typed operation graphs over the existing PD-local Rust arena. Addresses
//! never enter the wire protocol. Only the original provider can see them.
use super::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Op {
    op: u32,
    reserved: u32,
    shape: [u64; 8],
    params: [f32; 4],
    leases: [Lease; 8],
    offsets: [u64; 8],
}

type Issue = extern "C" fn(Ptr, u64, *const Op, *const u64) -> i32;
#[derive(Clone, Copy)]
pub(crate) struct Binding {
    caps: u64,
    issue: Issue,
}

#[repr(C)]
struct Provider {
    major: u32,
    bytes: u32,
    backend: Backend,
    fc_i8: Option<compute::Submit>,
    caps: u64,
    issue: Option<Issue>,
}

#[repr(C)]
#[derive(Default)]
struct Metrics {
    launches: u32,
    waits: u32,
    submit_ns: u64,
    wait_ns: u64,
}

extern "C" fn open_tensors(input: *const Provider, out: *mut Ctx) -> i32 {
    if input.is_null() || out.is_null() { return INVALID; }
    let p = unsafe {
        let h = input.cast::<u32>();
        if h.read()!=1 || h.add(1).read() < size_of::<Provider>() as u32 { return INVALID; }
        &*input
    };
    let Some(issue) = p.issue else { return INVALID };
    if p.backend.pd > 1 || p.fc_i8.is_none() || p.caps == 0 { return INVALID; }
    let mut ctx = ptr::null_mut();
    let result = open_with_compute(&p.backend, &mut ctx, false, p.fc_i8);
    if result != 0 { return result; }
    access(ctx, Some(false), |o| {
        o.tensor_provider = Some(Binding { caps: p.caps, issue });
        unsafe { out.write(ctx) };
        Ok(())
    })
}

#[derive(Clone, Copy)]
enum Role {
    None,
    Read(u64),
    Weight(u64),
    Write(u64),
    Scratch(u64),
}

#[path = "w8a16.rs"]
mod w8a16;
#[cfg(feature="w8_resident")]
#[path = "../../tensor/xdnn/w8_resident/roles.rs"]
mod w8_resident;

fn roles(d: &Op) -> Result<[Role;8], i32> {
    require(d.reserved == 0)?;
    if matches!(d.op, 32 | 33) { return w8a16::roles(d); }
    #[cfg(feature="w8_resident")]
    if matches!(d.op, 34 | 35) { return w8_resident::roles(d); }
    let [m,k,n,rs,cs,a,b,c] = d.shape;
    require(a|b|c == 0 && d.params[2..] == [0.0;2] && d.params.iter().all(|f| f.is_finite()))?;
    let bound = i32::MAX as u64;
    let matrix = |r: u64, c: u64| -> Result<u64,i32> {
        require(r != 0 && c != 0 && r <= bound/c)?;
        Ok(r*c*4)
    };
    let mut x = matrix(m,k)?;
    let mut w = Role::None;
    let mut y = x;
    require(d.op == 10 || (rs == 0 && cs == 0))?;
    require(matches!(d.op, 8 | 9) || n == 0)?;
    match d.op {
        1 | 4 | 6 | 7 | 11 | 12 => (),
        2 | 3 => w = Role::Read(x),
        5 => y = m*4,
        8 | 9 => {
            w = Role::Read(matrix(k,n)?);
            y = matrix(m,n)?;
        }
        10 => {
            require(rs <= bound && cs <= bound)?;
            let span = (m-1)*rs + (k-1)*cs + 1;
            require(span <= bound)?;
            x = span*4;
        }
        13 => w = Role::Read(k*4),
        _ => return Err(-9)
    }
    let mut v = [Role::None;8];
    v[..3].copy_from_slice(&[Role::Read(x),w,Role::Write(y)]);
    Ok(v)
}

#[derive(Default)]
struct Work {
    op: Op,
    addr: [u64;8],
    output: Option<usize>,
    #[cfg(feature="w8_resident")]
    residual: Option<usize>,
    scratch: Option<usize>,
}

fn resolve(arena: &Arena, d: Op, prior: &[Work]) -> Result<Work,i32> {
    let mut job = Work { op:d, ..Work::default() };
    let roles = roles(&d)?;
    for (j, role) in roles.iter().enumerate() {
        let l = &d.leases[j];
        let offset = d.offsets[j];
        let bytes = match *role {
            Role::None => {
                require(l.owner|l.generation|l.id|offset == 0 && l.pd|l.reserved == 0)?;
                continue
            }
            Role::Read(n) | Role::Weight(n) | Role::Scratch(n) | Role::Write(n) => n
        };
        let i = arena.lookup(l)?;
        let block = &arena.blocks[i];
        let addr = block.addr(offset,bytes)?;
        require(addr % 4 == 0)?;
        if matches!(d.op,32|33) || (cfg!(feature="w8_resident") && matches!(d.op,34|35)) {
            require(offset == 0 && bytes == block.len && addr % 256 == 0)?;
        }
        let same_scratch = prior.iter().any(|p| p.scratch == Some(i));
        match role {
            Role::Read(_) | Role::Weight(_) => {
                require(!same_scratch && (block.ready || prior.iter().any(|p| {
                    #[cfg(feature="w8_resident")]
                    if p.residual == Some(i) { return true; }
                    p.output == Some(i)
                })))?;
                if matches!(role,Role::Weight(_)) { require(block.key != 0)?; }
            }
            Role::Write(_) | Role::Scratch(_) => {
                if block.exchange_pins != 0 { return Err(BUSY); }
                require(block.key == 0 && offset == 0 && bytes == block.len)?;
                require(!d.leases.iter().enumerate().any(|(k,b)| k != j && b.id == l.id))?;
                if matches!(role, Role::Write(_)) {
                    #[cfg(feature="w8_resident")]
                    if d.op == 35 && j == 5 {
                        require(!same_scratch && job.residual.replace(i).is_none())?;
                        job.addr[j] = addr;
                        continue;
                    }
                    require(!same_scratch && job.output.replace(i).is_none())?;
                } else {
                    require(job.scratch.replace(i).is_none() &&
                        !prior.iter().any(|p| p.scratch != Some(i) &&
                            p.op.leases.iter().any(|b| b.id == l.id)))?;
                }
            }
            Role::None => return Err(INVALID)
        }
        job.addr[j] = addr;
    }
    require(job.output.is_some())?;
    #[cfg(feature="w8_resident")]
    require((d.op == 35) == job.residual.is_some())?;
    Ok(job)
}

extern "C" fn run(c: Ctx, ops: *const Op, count: u32, out: *mut Metrics) -> i32 {
    access(c,Some(false),|o| {
        require(!ops.is_null() && !out.is_null() && (1..=64).contains(&count))?;
        let binding = o.tensor_provider.ok_or(-9)?;
        if o.s.channel != IDLE { return Err(BUSY); }
        o.live()?;
        let mut work = Vec::new();
        work.try_reserve_exact(count as usize).map_err(|_| NOMEM)?;
        let arena = o.arena()?;
        for i in 0..count {
            let op = unsafe { ops.add(i as usize).read() };
            if op.op >= 64 || binding.caps & (1u64<<op.op) == 0 { return Err(-9); }
            work.push(resolve(arena, op, &work)?);
        }
        let mut metrics = Metrics::default();
        for (i, job) in work.iter().enumerate() {
            o.live()?;
            o.begin(STREAM)?;
            o.queue_target = count;
            let start = Instant::now();
            let error = (binding.issue)(o.b.user,o.s.stream,&job.op,job.addr.as_ptr());
            metrics.submit_ns += start.elapsed().as_nanos() as u64;
            o.record(LAUNCH_OP,i as u32,error)?;
            o.accepted();
            metrics.launches += 1;
        }
        let start = Instant::now();
        o.wait(false)?;
        metrics.wait_ns = start.elapsed().as_nanos() as u64;
        metrics.waits = 1;
        // Until completion the access guard owns every mutable lease. A
        // failed wait keeps the entire arena pinned, including scratch.
        let arena = o.arena()?;
        for job in work {
            #[cfg(feature="w8_resident")]
            if let Some(i) = job.residual {
                arena.blocks[i].ready = true;
                arena.blocks[i].prefix = 0;
            }
            for (slot,ready) in [(job.output,true),(job.scratch,false)] {
                if let Some(i) = slot {
                    arena.blocks[i].ready = ready;
                    arena.blocks[i].prefix = 0;
                }
            }
        }
        unsafe { out.write(metrics); }
        Ok(())
    })
}

extern "C" fn upload(c:Ctx,l:*const Lease,off:u64,src:Const,len:u64) -> i32 {
    access(c,Some(false),|o| {
        require(!src.is_null())?;
        if o.tensor_provider.is_none() { return Err(-9); }
        if o.s.channel != IDLE { return Err(BUSY); }
        let p = o.arena()?;
        let i = p.lookup(l)?;
        let b = &p.blocks[i];
        if b.exchange_pins != 0 { return Err(BUSY); }
        require(b.key == 0 && (off == 0 || (!b.ready && b.prefix == off)))?;
        let (slot,offset) = (p.slot,b.addr(off,len)?-p.base);
        o.upload(slot,offset,src,len)?;
        let p = o.arena()?;
        let b = &mut p.blocks[i];
        b.ready = off + len == b.len;
        b.prefix = if b.ready {0} else {off+len};
        p.stats.h2d_bytes = p.stats.h2d_bytes.saturating_add(len);
        Ok(())
    })
}

#[repr(C)]
struct Api {
    major:u32, minor:u32, bytes:u32, reserved:u32,
    open: extern "C" fn(*const Provider,*mut Ctx)->i32,
    run: extern "C" fn(Ctx,*const Op,u32,*mut Metrics)->i32,
    upload: extern "C" fn(Ctx,*const Lease,u64,Const,u64)->i32,
}
#[no_mangle]
pub unsafe extern "C" fn k2rt_tensor_pool_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&Api {major:1,minor:0,bytes:size_of::<Api>() as u32,reserved:0,
        open:open_tensors,run,upload})
}

extern "C" fn copy_region(c:Ctx,src:*const Lease,src_off:u64,dst:*const Lease,dst_off:u64,len:u64)->i32 {
    access(c,Some(false),|o| {
        if o.s.channel != IDLE { return Err(BUSY); }
        require(!src.is_null() && !dst.is_null() && len!=0 && len<=4*i32::MAX as u64 &&
                (len|src_off|dst_off)%4==0)?;
        let binding=o.tensor_provider.ok_or(-9)?;
        if binding.caps & (1<<10)==0 { return Err(-9); }
        let arena=o.arena()?;
        let from=arena.lookup(src)?;
        let to=arena.lookup(dst)?;
        let input=&arena.blocks[from];
        let output=&arena.blocks[to];
        if output.exchange_pins != 0 { return Err(BUSY); }
        require(from!=to && input.ready && output.key==0 &&
                !output.ready && output.prefix==dst_off)?;
        let x=input.addr(src_off,len)?;
        let y=output.addr(dst_off,len)?;
        let mut job=Op{op:10,..Default::default()};
        job.shape=[1,len/4,0,len/4,1,0,0,0];
        let addresses=[x,0,y,0,0,0,0,0];
        o.live()?;
        o.begin(STREAM)?;
        o.queue_target=1;
        let rc=(binding.issue)(o.b.user,o.s.stream,&job,addresses.as_ptr());
        o.record(LAUNCH_OP,0,rc)?;
        o.accepted();
        o.wait(false)?;
        let b=&mut o.arena()?.blocks[to];
        b.ready=dst_off+len==b.len;
        b.prefix=if b.ready {0} else {dst_off+len};
        Ok(())
    })
}
#[repr(C)]
struct CopyApi {
    major:u32,minor:u32,bytes:u32,reserved:u32,
    copy:extern "C" fn(Ctx,*const Lease,u64,*const Lease,u64,u64)->i32,
}
#[no_mangle]
pub unsafe extern "C" fn k2rt_tensor_copy_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&CopyApi {major:1,minor:0,bytes:size_of::<CopyApi>() as u32,reserved:0,
                                      copy:copy_region})
}
