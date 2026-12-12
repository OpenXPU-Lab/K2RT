//! Queue 1.0 appends validated commands to the owner's single SDK stream.
//! The ticket names the complete tail. Only the backend can prove completion.
use super::*;

const GRAPH: u32 = 1;
const REGISTERED: u32 = 2;
const MAX_LAUNCHES: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Command {
    pub owner: Ctx,
    pub kind: u32,
    pub reserved: u32,
    pub operands: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Default)]
pub(super) struct Ticket {
    pub owner_token: u64,
    pub generation: u64,
    pub stream: u64,
    pub serial: u64,
    pub pd: u32,
    pub through: u32,
}

impl Ticket {
    fn tail(c: Ctx, s: &State) -> Self {
        Self {
            owner_token: c as usize as u64,
            generation: s.generation,
            stream: s.stream,
            serial: s.serial,
            pd: s.pd,
            through: s.accepted,
        }
    }
}

#[repr(C)]
struct Api {
    major: u32, minor: u32, bytes: u32, reserved: u32,
    submit: extern "C" fn(Ctx, *const Command, u32, *mut Ticket) -> i32,
    wait: extern "C" fn(Ctx, *const Ticket) -> i32,
    query: extern "C" fn(Ctx, *mut State) -> i32,
    drain: extern "C" fn(Ctx) -> i32,
}

static API: Api = Api {
    major: 1, minor: 0, bytes: size_of::<Api>() as u32, reserved: 0,
    submit, wait, query, drain,
};

#[no_mangle]
pub unsafe extern "C" fn k2rt_queue_get_api(r: *const Request, out: Ptr, written: *mut u32) -> i32 {
    negotiate(r,out,written,&API)
}

fn check(o: &Owner, c: Ctx, cmd: Command) -> Result<[[u64;3];2], i32> {
    require(cmd.owner == c && cmd.reserved == 0)?;
    let [a,b,d,e,f] = cmd.operands;
    if o.graph {
        require(cmd.kind == GRAPH && o.graph_ready)?;
        for (i,arg) in cmd.operands.into_iter().enumerate() {
            require(arg == o.allocations[i].base + 64)?;
        }
        Ok([[a,b,d],[d,e,f]])
    } else {
        require(cmd.kind == REGISTERED && f == 0)?;
        Ok([dispatch::registered(o,[a,b,d,e])?,[0;3]])
    }
}

pub(super) extern "C" fn submit(c: Ctx, list: *const Command, n: u32, out: *mut Ticket) -> i32 {
    access(c,None,|o| {
        require(!out.is_null() && !list.is_null() && n > 0 && n <= MAX_LAUNCHES)?;
        if o.s.failed != 0 { return Err(FAILED); }
        if o.s.channel != IDLE && o.queue_target == 0 { return Err(BUSY); }
        let width = if o.graph { 2 } else { 1 };
        let target = o.queue_target + width*n;
        require(target <= MAX_LAUNCHES)?;
        // Each v1 owner has exactly one immutable binding. Compare the
        // entire array before calling foreign code. Then issue the validated
        // local copy only, never rereading caller memory across callbacks.
        let cmd = unsafe { list.read() };
        let args = check(o,c,cmd)?;
        for i in 1..n {
            require(unsafe { list.add(i as usize).read() } == cmd)?;
        }
        for _ in 0..n {
            for stage in 0..width {
                o.live()?;
                let result = o.issue(stage,args[stage as usize]);
                if o.s.channel == STREAM { o.queue_target = target; }
                result?;
            }
        }
        unsafe { out.write(Ticket::tail(c,&o.s)); }
        Ok(())
    })
}

pub(super) extern "C" fn wait(c: Ctx, ticket: *const Ticket) -> i32 {
    access(c,None,|o| {
        require(!ticket.is_null() && o.queue_target != 0 && o.s.channel == STREAM)?;
        require(unsafe { ticket.read() } == Ticket::tail(c,&o.s))?;
        o.wait(false)
    })
}
