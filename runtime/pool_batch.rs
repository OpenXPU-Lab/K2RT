//! Extension of pool_compute. It runs under the same TLS access guard as fc_i8.
use super::*;
use std::time::Instant;

const MAX: usize = 2;
const TAIL: u32 = 0;
const EACH: u32 = 1;

#[repr(C)]
#[derive(Default)]
struct Metrics {
    launches: u32,
    waits: u32,
    submit_ns: u64,
    wait_ns: u64,
}

extern "C" fn batch(
    c: Ctx,
    desc: *const Fc,
    count: u32,
    mode: u32,
    out: *mut Metrics,
) -> i32 {
    access(c, Some(false), |o| {
        let n = count as usize;
        require(!desc.is_null() && !out.is_null() && (1..=MAX).contains(&n))?;
        require(matches!(mode, TAIL | EACH))?;
        if o.s.channel != IDLE { return Err(BUSY); }
        if o.s.failed != 0 { return Err(FAILED); }
        let submit = o.pool_submit.ok_or(-9)?;
        // Resolve the entire list into private storage before any callbacks.
        let first = unsafe { desc.read() };
        let mut work = [([0u64; 6], 0usize); MAX];
        for i in 0..n {
            let fc = unsafe { desc.add(i).read() };
            require((fc.m, fc.n, fc.k, fc.guard_bytes)
                == (first.m, first.n, first.k, first.guard_bytes))?;
            let (addresses, y) = resolve(o.arena()?, &fc)?;
            for (prev, _) in &work[..i] {
                for j in [1, 3, 4] { require(prev[j] == addresses[j])?; }
                // Each lookup names the start of a live, nonoverlapping
                // lease with identical guard width. Compare across roles too.
                for j in [0, 2, 5] { require(!prev.contains(&addresses[j]))?; }
            }
            work[i] = (addresses, y);
        }
        let mut metrics = Metrics::default();
        for (i, (args, _)) in work[..n].iter().enumerate() {
            o.live()?;
            o.begin(STREAM)?;
            o.queue_target = if mode == TAIL { count } else { 1 };
            let start = Instant::now();
            let err = submit(o.b.user, o.s.stream, first.m, first.n, first.k, args.as_ptr());
            metrics.submit_ns += start.elapsed().as_nanos() as u64;
            o.record(LAUNCH_OP, i as u32, err)?;
            o.accepted();
            metrics.launches += 1;
            if mode == EACH || i + 1 == n {
                let start = Instant::now();
                o.wait(false)?;
                metrics.wait_ns += start.elapsed().as_nanos() as u64;
                metrics.waits += 1;
            }
        }
        // Even EACH publishes no partial output from an interrupted batch.
        let arena = o.arena()?;
        for (_, y) in &work[..n] { arena.blocks[*y].ready = true; }
        unsafe { out.write(metrics); }
        Ok(())
    })
}

#[repr(C)]
struct BatchApi {
    major: u32, minor: u32, bytes: u32, reserved: u32,
    fc_i8: extern "C" fn(Ctx, *const Fc, u32, u32, *mut Metrics) -> i32,
}

#[no_mangle]
pub unsafe extern "C" fn k2rt_pool_batch_get_api(r: *const Request, out: Ptr, written: *mut u32) -> i32 {
    negotiate(r, out, written, &BatchApi {
        major: 1, minor: 0, bytes: size_of::<BatchApi>() as u32, reserved: 0,
        fc_i8: batch,
    })
}
