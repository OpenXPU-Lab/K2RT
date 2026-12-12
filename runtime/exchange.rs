//! Checked read-only views over an existing owner. The view ledger keeps
//! storage pinned independently of the producer's buffer ID or pool lease.
use super::*;

const MAX_RANK: usize = 8;
const CAP_BUFFER: u64 = 1 << 0;
const CAP_POOL: u64 = 1 << 1;
const CAP_SCOPED_ADDRESS: u64 = 1 << 2;
const SOURCE_BUFFER: u32 = 1;
const SOURCE_POOL: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Layout {
    dtype: u32,
    rank: u32,
    reserved: [u32; 2],
    offset: u64,
    shape: [u64; MAX_RANK],
    strides: [i64; MAX_RANK],
}

impl Layout {
    fn span(self, capacity: u64) -> Result<(u64, u64), i32> {
        let width = match self.dtype {
            1 | 2 => 1,
            3 | 4 => 2,
            5 | 6 => 4,
            7 => 8,
            _ => return Err(UNSUPPORTED),
        };
        let rank = self.rank as usize;
        require(rank <= MAX_RANK && self.reserved == [0; 2])?;
        require(self.shape[rank..].iter().all(|&dim| dim == 0))?;
        require(self.strides[rank..].iter().all(|&stride| stride == 0))?;
        require(self.offset <= capacity && self.offset % width == 0)?;
        if self.shape[..rank].contains(&0) {
            return Ok((self.offset, 0));
        }

        let mut low = self.offset;
        let mut high = self.offset;
        for (&dim, &stride) in self.shape[..rank].iter().zip(&self.strides[..rank]) {
            if dim == 1 {
                continue;
            }
            let magnitude = stride.unsigned_abs();
            require(magnitude % width == 0)?;
            let reach = magnitude.checked_mul(dim - 1).ok_or(INVALID)?;
            if stride < 0 {
                low = low.checked_sub(reach).ok_or(INVALID)?;
            } else {
                high = high.checked_add(reach).ok_or(INVALID)?;
            }
        }
        let end = high.checked_add(width).ok_or(INVALID)?;
        require(end <= capacity)?;
        Ok((low, end - low))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    layout: Layout,
    owner: u64,
    generation: u64,
    stream: u64,
    span_offset: u64,
    span_bytes: u64,
    pd: u32,
    source: u32,
}

#[derive(Clone, Copy)]
enum Backing {
    Buffer(usize),
    Pool(u64),
}

#[derive(Clone, Copy)]
struct View {
    info: Info,
    backing: Backing,
    base: u64,
}

#[derive(Default)]
pub(super) struct Ledger {
    views: HashMap<u64, View>,
    published: u64,
    retired: u64,
    peak: u64,
}

impl Ledger {
    pub(super) fn is_empty(&self) -> bool { self.views.is_empty() }
    fn lookup(&self, token: u64) -> Result<View, i32> {
        self.views.get(&token).copied().ok_or(INVALID)
    }
}

impl Owner {
    fn exchange_ready(&mut self) -> Status {
        if self.s.channel != IDLE {
            return Err(BUSY);
        }
        self.live()
    }

    fn make_view(
        &self, ctx: Ctx, layout: Layout, backing: Backing, base: u64, capacity: u64,
    ) -> Result<View, i32> {
        let (span_offset, span_bytes) = layout.span(capacity)?;
        let info = Info {
            layout,
            owner: ctx as usize as u64,
            generation: self.s.generation,
            stream: self.s.stream,
            span_offset,
            span_bytes,
            pd: self.s.pd,
            source: match backing {
                Backing::Buffer(_) => SOURCE_BUFFER,
                Backing::Pool(_) => SOURCE_POOL,
            },
        };
        Ok(View { info, backing, base })
    }

    fn publish_view(&mut self, view: View, out: *mut u64) -> Status {
        self.exchange.views.try_reserve(1).map_err(|_| NOMEM)?;
        let token = fresh()? as u64;
        match view.backing {
            Backing::Buffer(i) => {
                let pins = &mut self.allocations[i].exchange_pins;
                *pins = pins.checked_add(1).ok_or(NOMEM)?;
            }
            Backing::Pool(start) => self.arena()?.pin_exchange(start)?,
        }
        self.exchange.views.insert(token, view);
        self.exchange.published = self.exchange.published.saturating_add(1);
        self.exchange.peak = self.exchange.peak.max(self.exchange.views.len() as u64);
        unsafe { out.write(token); }
        Ok(())
    }
}

extern "C" fn borrow_buffer(c: Ctx, id: u64, layout: *const Layout, out: *mut u64) -> i32 {
    access(c, Some(false), |o| {
        require(!layout.is_null() && !out.is_null())?;
        if o.s.channel != IDLE { return Err(BUSY); }
        let i = o.slot(id)?;
        let a = &o.allocations[i];
        let view = o.make_view(c, unsafe { layout.read() }, Backing::Buffer(i), a.base, a.len)?;
        o.exchange_ready()?;
        o.publish_view(view, out)
    })
}

extern "C" fn borrow_pool(c: Ctx, lease: *const pool::Lease, layout: *const Layout, out: *mut u64) -> i32 {
    access(c, Some(false), |o| {
        require(!layout.is_null() && !out.is_null())?;
        if o.s.channel != IDLE { return Err(BUSY); }
        let (start, len) = o.arena()?.exchange_source(lease)?;
        let view = o.make_view(c, unsafe { layout.read() }, Backing::Pool(start), start, len)?;
        o.exchange_ready()?;
        o.publish_view(view, out)
    })
}

extern "C" fn retain(c: Ctx, token: u64, out: *mut u64) -> i32 {
    access(c, Some(false), |o| {
        require(!out.is_null())?;
        let view = o.exchange.lookup(token)?;
        o.exchange_ready()?;
        o.publish_view(view, out)
    })
}

extern "C" fn info(c: Ctx, token: u64, out: *mut Info) -> i32 {
    access(c, Some(false), |o| {
        require(!out.is_null())?;
        let view = o.exchange.lookup(token)?;
        unsafe { out.write(view.info); }
        Ok(())
    })
}

type Visit = extern "C" fn(Ptr, u64, *const Info) -> i32;

extern "C" fn with_address(
    c: Ctx, token: u64, visitor: Option<Visit>, user: Ptr, result: *mut i32,
) -> i32 {
    access(c, Some(false), |o| {
        require(!result.is_null())?;
        let visitor = visitor.ok_or(INVALID)?;
        let view = o.exchange.lookup(token)?;
        if o.pool_submit.is_some() {
            return Err(UNSUPPORTED);
        }
        o.exchange_ready()?;
        let origin = if view.info.span_bytes == 0 {
            0
        } else {
            view.base + view.info.layout.offset
        };
        let status = visitor(user, origin, &view.info);
        unsafe { result.write(status); }
        Ok(())
    })
}

extern "C" fn release(c: Ctx, token: *mut u64) -> i32 {
    access(c, Some(false), |o| {
        require(!token.is_null())?;
        let id = unsafe { token.read() };
        let view = o.exchange.lookup(id)?;
        if o.s.channel != IDLE {
            return Err(BUSY);
        }
        o.identity()?;
        o.exchange.views.remove(&id);
        o.exchange.retired = o.exchange.retired.saturating_add(1);
        unsafe { token.write(0); }
        match view.backing {
            Backing::Buffer(i) => {
                o.allocations[i].exchange_pins -= 1;
                o.dispose_if_unused(i)
            }
            Backing::Pool(start) => {
                o.arena()?.unpin_exchange(start);
                Ok(())
            }
        }
    })
}

#[repr(C)]
struct Stats {
    owner: u64,
    capabilities: u64,
    live_views: u64,
    peak_views: u64,
    published_views: u64,
    retired_views: u64,
    state: State,
}

extern "C" fn stats(c: Ctx, out: *mut Stats) -> i32 {
    access(c, Some(false), |o| {
        require(!out.is_null())?;
        let ledger = &o.exchange;
        let mut capabilities = CAP_BUFFER;
        if o.pool.is_some() { capabilities |= CAP_POOL; }
        if o.pool_submit.is_none() { capabilities |= CAP_SCOPED_ADDRESS; }
        let report = Stats {
            owner: c as usize as u64,
            capabilities,
            live_views: ledger.views.len() as u64,
            peak_views: ledger.peak,
            published_views: ledger.published,
            retired_views: ledger.retired,
            state: o.s,
        };
        unsafe { out.write(report); }
        Ok(())
    })
}

#[repr(C)]
struct Api {
    major: u32,
    minor: u32,
    bytes: u32,
    reserved: u32,
    borrow_buffer: extern "C" fn(Ctx, u64, *const Layout, *mut u64) -> i32,
    borrow_pool: extern "C" fn(Ctx, *const pool::Lease, *const Layout, *mut u64) -> i32,
    retain: extern "C" fn(Ctx, u64, *mut u64) -> i32,
    info: extern "C" fn(Ctx, u64, *mut Info) -> i32,
    with_address: extern "C" fn(Ctx, u64, Option<Visit>, Ptr, *mut i32) -> i32,
    release: extern "C" fn(Ctx, *mut u64) -> i32,
    stats: extern "C" fn(Ctx, *mut Stats) -> i32,
}

static API: Api = Api {
    major: 1, minor: 0, bytes: size_of::<Api>() as u32, reserved: 0,
    borrow_buffer, borrow_pool, retain, info, with_address, release, stats,
};

/// # Safety
/// The request and output pointers must satisfy the public C header contract.
#[no_mangle]
pub unsafe extern "C" fn k2rt_exchange_get_api(r: *const Request, out: Ptr, written: *mut u32) -> i32 {
    negotiate(r, out, written, &API)
}

#[cfg(test)]
#[path = "exchange_tests.rs"]
mod tests;
