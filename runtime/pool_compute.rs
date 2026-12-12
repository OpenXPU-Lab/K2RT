//! Synchronous, typed FC borrowing. Addresses exist only in the trusted
//! submit callback. The arena and SDK user remain owned by the Rust owner.
use super::*;
#[path = "pool_batch.rs"]
mod batch;

pub(crate) type Submit = extern "C" fn(Ptr, u64, u32, u32, u32, *const u64) -> i32;

#[repr(C)]
struct Provider {
    major: u32,
    bytes: u32,
    backend: Backend,
    submit: Option<Submit>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fc {
    m: u32,
    n: u32,
    k: u32,
    guard_bytes: u32,
    leases: [Lease; 6],
}

extern "C" fn open_provider(provider: *const Provider, out: *mut Ctx) -> i32 {
    if provider.is_null() { return INVALID; }
    unsafe {
        let header = provider.cast::<u32>();
        if header.read() != 1 || header.add(1).read() < size_of::<Provider>() as u32 {
            return INVALID;
        }
        let p = &*provider;
        if p.submit.is_none() || p.backend.pd > 1 { return INVALID; }
        open_with_compute(&p.backend, out, false, p.submit)
    }
}

fn resolve(p: &Arena, d: &Fc) -> Result<([u64; 6], usize), i32> {
    let (m, n, k, pad) = (u64::from(d.m), u64::from(d.n), u64::from(d.k), u64::from(d.guard_bytes));
    require(m > 0 && n > 0 && k > 0 && matches!(pad, 0 | 256))?;
    // Each element count must also fit a signed SDK matrix index.
    require([m*k, n*k, m*n].into_iter().all(|len| len <= i32::MAX as u64))?;
    let sizes = [m*k, n*k, m*n*4, 16, 16, 16];
    let mut addresses = [0; 6];
    let mut output = 0;
    for (j, l) in d.leases.iter().enumerate() {
        let i = p.lookup(l)?;
        let b = &p.blocks[i];
        // Live ids are unique and the arena never grants overlapping blocks.
        require(!d.leases[..j].iter().any(|prev| prev.id == l.id))?;
        if matches!(j, 2 | 5) && b.exchange_pins != 0 { return Err(BUSY); }
        require(b.len == sizes[j] + 2*pad)?;
        require(b.ready || (j == 2 && pad == 0))?;
        match j {
            1 | 4 => require(b.key != 0)?,
            2 | 5 => require(b.key == 0)?,
            _ => (),
        }
        addresses[j] = b.addr(pad, sizes[j])?;
        if j == 2 { output = i; }
    }
    Ok((addresses, output))
}

extern "C" fn fc_i8(c: Ctx, desc: *const Fc) -> i32 {
    access(c, Some(false), |o| {
        require(!desc.is_null())?;
        let submit = o.pool_submit.ok_or(-9)?; // K2RT_UNSUPPORTED
        if o.s.channel != IDLE { return Err(BUSY); }
        o.live()?;
        let d = unsafe { desc.read() };
        let (addresses, y) = resolve(o.arena()?, &d)?;
        // Reserve before invoking foreign code. access() rejects reentry
        // through submit AND wait. Failures preserve the owner's channel.
        o.begin(STREAM)?;
        let error = submit(o.b.user, o.s.stream, d.m, d.n, d.k, addresses.as_ptr());
        o.record(LAUNCH_OP, 0, error)?;
        o.accepted();
        o.wait(false)?;
        // No drain path publishes a result, even if a later wait succeeds.
        o.arena()?.blocks[y].ready = true;
        Ok(())
    })
}

#[repr(C)]
struct Api {
    major: u32, minor: u32, bytes: u32, reserved: u32,
    open: extern "C" fn(*const Provider, *mut Ctx) -> i32,
    fc_i8: extern "C" fn(Ctx, *const Fc) -> i32,
}

#[no_mangle]
pub unsafe extern "C" fn k2rt_pool_compute_get_api(r: *const Request, out: Ptr, written: *mut u32) -> i32 {
    negotiate(r, out, written, &Api {
        major: 1, minor: 0, bytes: size_of::<Api>() as u32, reserved: 0,
        open: open_provider, fc_i8,
    })
}
