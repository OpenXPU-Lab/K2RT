//! K2RT host owner. All FFI types and caller obligations are in include/.
//! An opaque token is a monotonically assigned key, never a Rust pointer.
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{size_of, ManuallyDrop};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

mod abi;
mod directory;
mod card;
mod exchange;
mod pool;
#[cfg(feature = "dispatch")]
mod dispatch;
#[cfg(feature = "dispatch")]
mod queue;
use abi::*;
#[cfg(test)] mod tests;

const OK: i32 = 0;
const INVALID: i32 = -1;
const VERSION: i32 = -2;
const BUSY: i32 = -3;
const OWNER: i32 = -4;
const FAILED: i32 = -5;
const BACKEND: i32 = -6;
const RELEASE: i32 = -7;
const NOMEM: i32 = -8;
const UNSUPPORTED: i32 = -9;
const ALREADY_OWNED: i32 = -10;
const IDLE: u32 = 0;
const UPLOAD: u32 = 1;
const STREAM: u32 = 2;
const DOWNLOAD: u32 = 3;
const CHECK_OP: u32 = 1;
const ALLOC_OP: u32 = 2;
const UPLOAD_OP: u32 = 3;
const SETUP_OP: u32 = 4;
const LAUNCH_OP: u32 = 5;
const WAIT_OP: u32 = 6;
const DOWNLOAD_OP: u32 = 7;
const BIND_OP: u32 = 8;
const LIMIT: usize = 32;
type Status = Result<(), i32>;
fn rc(s: Status) -> i32 { s.err().unwrap_or(OK) }
fn require(b: bool) -> Status { if b { Ok(()) } else { Err(INVALID) } }

static NEXT: AtomicUsize = AtomicUsize::new(1);
fn fresh() -> Result<usize,i32> {
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |i| i.checked_add(1)).map_err(|_| NOMEM)
}

// One record per allocation. Views are checked against the live record;
// an SDK address is never sufficient to name or dispose of an allocation.
#[derive(Default)]
struct Allocation { id: u64, base: u64, len: u64, refs: u32, exchange_pins: u32 }
impl Allocation {
    fn occupied(&self) -> bool { self.id != 0 }
    fn range(&self, offset: u64, len: u64) -> Result<u64,i32> {
        require(self.occupied() && len != 0 && len <= self.len && offset <= self.len - len)?;
        Ok(self.base + offset)
    }
}

// A process-wide claim in this loaded runtime. Never hold the registry
// lock across a foreign callback. The reservation exists before check()
// and survives thread loss because TLS contains ManuallyDrop<...>.
static CLAIMS: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
struct Claim(usize);
impl Claim {
    fn reserve(user: Ptr) -> Result<Self,i32> {
        let key = user as usize;
        let mut claims = CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
        if claims.contains(&key) { return Err(ALREADY_OWNED); }
        claims.try_reserve(1).map_err(|_| NOMEM)?;
        claims.insert(key);
        Ok(Self(key))
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        CLAIMS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.0);
    }
}

struct Owner {
    _claim: Claim,
    b: Backend,
    s: State,
    graph: bool,
    allocations: [Allocation; LIMIT],
    pool: Option<pool::Arena>,
    pool_submit: Option<pool::compute::Submit>,
    tensor_provider: Option<pool::resident::Binding>,
    exchange: exchange::Ledger,
    // Keep the actual DMA buffers stable even if the map or vector moves.
    staging: Vec<Vec<u8>>,
    graph_ready: bool,
    // Nonzero only for a batch submitted through the queue extension.
    queue_target: u32,
    #[cfg(feature="dispatch")]
    binding: Option<dispatch::Binding>,
    #[cfg(feature="code_audit")]
    graph_started: bool,
}

thread_local! {
    // Losing the owner thread without close is fail-stop. Dropping pending
    // DMA memory during TLS teardown would create a use-after-free.
    static OWNERS: RefCell<HashMap<usize,ManuallyDrop<Box<Owner>>>> = RefCell::new(HashMap::new());
}

fn access(ctx: Ctx, graph: Option<bool>, action: impl FnOnce(&mut Owner) -> Status) -> i32 {
    if ctx.is_null() { return INVALID; }
    OWNERS.try_with(|map| {
        let Ok(mut map) = map.try_borrow_mut() else { return BUSY; };
        let Some(owner) = map.get_mut(&(ctx as usize)) else { return OWNER; };
        if graph.is_some_and(|g| g != owner.graph) { return INVALID; }
        let status = rc(action(owner));
        if owner.s.consumed != 0 {
            if let Some(entry) = map.remove(&(ctx as usize)) {
                drop(ManuallyDrop::into_inner(entry));
            }
        }
        status
    }).unwrap_or(OWNER)
}

fn open(b: *const Backend, out: *mut Ctx, graph: bool) -> i32 {
    open_with_compute(b, out, graph, None)
}
fn open_with_compute(b: *const Backend, out: *mut Ctx, graph: bool,
                     pool_submit: Option<pool::compute::Submit>) -> i32 {
    if b.is_null() || out.is_null() { return INVALID; }
    // The header is the only readable part before checking the capacity.
    let header = b.cast::<u32>();
    if unsafe { header.read() != 1 || header.add(1).read() < size_of::<Backend>() as u32 } {
        return INVALID;
    }
    let b = unsafe { b.read() };
    if b.reserved != 0 || b.generation == 0 || b.stream == 0 || b.user.is_null()
        || b.check.is_none() || b.alloc.is_none() || b.release.is_none()
        || b.upload.is_none() || b.download.is_none() || b.wait.is_none() || b.destroy.is_none()
        || (graph && (b.setup.is_none() || b.launch.is_none())) { return INVALID; }
    OWNERS.try_with(|map| {
        let claim = match Claim::reserve(b.user) {
            Ok(claim) => claim,
            Err(error) => return error,
        };
        let Ok(mut map) = map.try_borrow_mut() else { return BUSY; };
        if b.check.unwrap()(b.user,b.pd,b.generation,b.stream) != 0 { return BACKEND; }
        let Ok(id) = fresh() else { return NOMEM; };
        if map.try_reserve(1).is_err() { return NOMEM; }
        let s = State { pd:b.pd, generation:b.generation, stream:b.stream, ..State::default() };
        let owner = Owner { _claim:claim, b, s, graph, allocations:std::array::from_fn(|_| Allocation::default()),
            pool:None, pool_submit, tensor_provider:None, exchange:exchange::Ledger::default(),
            staging:Vec::new(), graph_ready:false, queue_target:0,
            #[cfg(feature="dispatch")]
            binding:None,
            #[cfg(feature="code_audit")]
            graph_started:false };
        map.insert(id,ManuallyDrop::new(Box::new(owner)));
        unsafe { out.write(id as Ctx); }
        OK
    }).unwrap_or(OWNER)
}

impl Owner {
    fn record(&mut self, op: u32, index: u32, error: i32) -> Status {
        if error == 0 { return Ok(()); }
        if self.s.primary == 0 {
            self.s.operation = op;
            self.s.index = index;
            self.s.primary = error;
        }
        self.s.failed = 1;
        Err(BACKEND)
    }
    fn identity(&mut self) -> Status {
        let b = &self.b;
        self.record(CHECK_OP,0,b.check.unwrap()(b.user,self.s.pd,self.s.generation,self.s.stream))
    }
    fn live(&mut self) -> Status {
        if self.s.failed != 0 { return Err(FAILED); }
        self.identity()
    }
    fn slot(&self, id: u64) -> Result<usize,i32> {
        let i = self.allocations.iter().position(|a| a.id == id && a.refs != 0).ok_or(INVALID)?;
        require(self.pool.as_ref().is_none_or(|p| p.slot != i))?;
        Ok(i)
    }
    fn allocate(&mut self, i: usize, n: u64) -> Status {
        self.live()?;
        let idle = self.s.channel == IDLE;
        let idle = idle || (self.graph && self.s.channel == UPLOAD && self.s.ambiguous == 0);
        require(idle && n != 0 && !self.allocations[i].occupied())?;
        let id = fresh()? as u64;
        let mut base = 0;
        let error = self.b.alloc.unwrap()(self.b.user,i as u32,n,&mut base);
        self.record(ALLOC_OP,i as u32,error)?;
        // Refuse duplicate or overlapping grants. A broken allocator does not
        // give us authority to free the same physical backing a second time.
        if base == 0 || self.allocations.iter().any(|a| a.occupied() &&
            base < a.base.saturating_add(a.len) && a.base < base.saturating_add(n)) {
            return self.record(ALLOC_OP,i as u32,INVALID);
        }
        self.allocations[i] = Allocation { id, base, len:n, refs:1, exchange_pins:0 };
        self.s.allocated_mask |= 1 << i;
        if base % 64 != 0 || base.checked_add(n).is_none() {
            return self.record(ALLOC_OP,i as u32,INVALID);
        }
        Ok(())
    }
    fn release_result(&mut self, bit: usize, error: i32) {
        if error != 0 {
            if self.s.release_error == 0 { self.s.release_error = error; }
            self.s.release_mask |= 1 << bit;
            self.s.failed = 1;
        }
    }
    fn dispose(&mut self, i: usize) -> Status {
        let a = std::mem::take(&mut self.allocations[i]);
        self.s.allocated_mask &= !(1 << i);
        self.s.uploaded_mask &= !(1 << i);
        let error = self.b.release.unwrap()(self.b.user,i as u32,a.base);
        self.release_result(i,error);
        if error == 0 { Ok(()) } else { Err(RELEASE) }
    }
    fn dispose_if_unused(&mut self, i: usize) -> Status {
        let a = &self.allocations[i];
        if a.refs == 0 && a.exchange_pins == 0 { self.dispose(i)?; }
        Ok(())
    }
    // Begin before the *first* possibly enqueuing call. A second launch
    // extends this same stream batch and preserves its accepted prefix.
    fn begin(&mut self, channel: u32) -> Status {
        if self.s.channel == IDLE {
            self.s.serial = self.s.serial.checked_add(1).ok_or(FAILED)?;
            self.s.channel = channel;
            self.s.accepted = 0;
        }
        require(self.s.channel == channel)?;
        self.s.ambiguous = 1;
        Ok(())
    }
    fn accepted(&mut self) {
        self.s.accepted += 1;
        self.s.ambiguous = 0;
    }
    fn complete(&mut self) {
        if let Some(p) = self.pool.as_mut() { p.complete(); }
        self.queue_target = 0;
        self.s.channel = IDLE;
        self.s.ambiguous = 0;
        self.staging.clear();
    }
    fn wait(&mut self, drain: bool) -> Status {
        let ch = self.s.channel;
        let expected = match self.queue_target {
            0 if self.graph => 2,
            0 => 1,
            queued => queued,
        };
        if drain {
            if ch == IDLE { return Ok(()); }
            self.identity()?;
            if ch == STREAM && self.s.accepted != expected {
                self.s.failed = 1;
            }
        } else {
            self.live()?;
            require((ch == STREAM && self.s.accepted == expected) || ch == UPLOAD)?;
        }
        let error = self.b.wait.unwrap()(self.b.user,ch);
        if error != 0 && drain { self.s.drain_error = error; }
        self.record(WAIT_OP,ch,error)?;
        self.complete();
        if self.graph && ch == UPLOAD && self.s.uploaded_mask == 0x7f {
            self.graph_ready = true;
        }
        Ok(())
    }
    fn stage(&mut self, n: u64) -> Result<*mut u8,i32> {
        require(n <= isize::MAX as u64)?;
        let mut bytes = Vec::new();
        self.staging.try_reserve(1).map_err(|_| NOMEM)?;
        bytes.try_reserve_exact(n as usize).map_err(|_| NOMEM)?;
        bytes.resize(n as usize,0);
        let p = bytes.as_mut_ptr();
        self.staging.push(bytes);
        Ok(p)
    }
    fn upload(&mut self, i: usize, off: u64, src: Const, n: u64) -> Status {
        self.start_upload(i,off,src,n)?;
        if self.graph { Ok(()) } else { self.wait(false) }
    }
    fn start_upload(&mut self, i: usize, off: u64, src: Const, n: u64) -> Status {
        if self.allocations[i].exchange_pins != 0 { return Err(BUSY); }
        self.live()?;
        // A legacy synchronous buffer call must not consume a pool ticket.
        if !self.graph && self.s.channel == UPLOAD { return Err(BUSY); }
        #[cfg(feature="dispatch")]
        if self.binding.as_ref().is_some_and(|b| b.ids[3] == self.allocations[i].id) {
            return Err(INVALID);
        }
        require(!src.is_null() && (self.s.channel == IDLE || self.s.channel == UPLOAD))?;
        if self.graph {
            require(self.s.uploaded_mask & (1 << i) == 0 && n == self.allocations[i].len)?;
        }
        let addr = self.allocations[i].range(off,n)?;
        let staging = self.stage(n)?;
        unsafe { ptr::copy_nonoverlapping(src.cast::<u8>(),staging,n as usize); }
        self.begin(UPLOAD)?;
        let error = self.b.upload.unwrap()(self.b.user,addr,staging.cast(),n);
        self.record(UPLOAD_OP,i as u32,error)?;
        self.accepted();
        if off == 0 && n == self.allocations[i].len { self.s.uploaded_mask |= 1 << i; }
        Ok(())
    }
    fn download(&mut self, i: usize, off: u64, dst: Ptr, n: u64) -> Status {
        self.live()?;
        require(self.s.channel == IDLE && !dst.is_null())?;
        let addr = self.allocations[i].range(off,n)?;
        let staging = self.stage(n)?;
        self.begin(DOWNLOAD)?;
        let error = self.b.download.unwrap()(self.b.user,addr,staging.cast(),n);
        self.record(DOWNLOAD_OP,i as u32,error)?;
        self.accepted();
        unsafe { ptr::copy_nonoverlapping(staging,dst.cast::<u8>(),n as usize); }
        self.complete();
        Ok(())
    }
    fn launch(&mut self, stage: u32, args: [u64;3]) -> Status {
        self.live()?;
        if self.queue_target != 0 { return Err(BUSY); }
        require(self.graph_ready && ((stage == 0 && self.s.channel == IDLE) ||
            (stage == 1 && self.s.channel == STREAM && self.s.accepted == 1)))?;
        for (j,arg) in args.iter().enumerate() {
            require(*arg == self.allocations[stage as usize * 2 + j].base + 64)?;
        }
        self.issue(stage,args)
    }
    // Only after validating all bindings. setup is non-enqueuing. Any
    // launch error may nevertheless mean work is already on the stream.
    fn issue(&mut self, stage: u32, args: [u64;3]) -> Status {
        if self.s.channel == IDLE {
            if self.s.serial == u64::MAX { return Err(FAILED); }
            self.s.accepted = 0;
        }
        let error = self.b.setup.unwrap()(self.b.user,stage,args[0],args[1],args[2]);
        self.record(SETUP_OP,stage,error)?;
        #[cfg(feature="code_audit")]
        { self.graph_started = true; }
        self.begin(STREAM)?;
        let error = self.b.launch.unwrap()(self.b.user,stage);
        self.record(LAUNCH_OP,stage,error)?;
        self.accepted();
        Ok(())
    }
}

extern "C" fn query(c: Ctx, state: *mut State) -> i32 {
    access(c,None,|o| {
        require(!state.is_null())?;
        unsafe { state.write(o.s); }
        Ok(())
    })
}
extern "C" fn drain(c: Ctx) -> i32 { access(c,None,|o| o.wait(true)) }
extern "C" fn close(c: *mut Ctx, state: *mut State) -> i32 {
    if c.is_null() || state.is_null() { return INVALID; }
    access(unsafe { c.read() },None,|o| {
        if o.s.channel != IDLE || !o.exchange.is_empty() {
            unsafe { state.write(o.s); }
            return Err(BUSY);
        }
        if let Err(e) = o.identity() {
            unsafe { state.write(o.s); }
            return Err(e);
        }
        o.s.consumed = 1;
        unsafe { c.write(ptr::null_mut()); }
        for i in (0..LIMIT).rev() {
            if o.allocations[i].occupied() { let _ = o.dispose(i); }
        }
        let error = o.b.destroy.unwrap()(o.b.user);
        o.release_result(if o.graph {7} else {31}, error);
        unsafe { state.write(o.s); }
        if o.s.release_error == 0 { Ok(()) } else { Err(RELEASE) }
    })
}
