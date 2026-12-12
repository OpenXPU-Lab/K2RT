//! Snapshot-based logical cards. No SDK calls, addresses or global reservations.
use super::{abi::{negotiate, Ptr, Request}, rc, require, INVALID, NOMEM, OWNER};
use std::mem::size_of;

mod fc;
mod rows;
#[cfg(test)] mod tests;

const UNSUPPORTED: i32 = -9;
const DOMAINS: usize = 2;
const MAX_DESCRIPTORS: usize = 64;
type Result<T> = std::result::Result<T,i32>;
type Bdf = [u8;13];

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Pd {
    bdf: Bdf, reserved: [u8;3],
    pd: u32, sku: u32,
    generation: u64, total_bytes: u64, free_bytes: u64, largest_free: u64,
    gmac_s: u64, h2d_mb_s: u64, d2h_mb_s: u64, launch_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Info {
    ordinal: u32, count: u32, card_count: u32, reserved: u32,
    free_bytes: u64, shardable_bytes: u64, largest_free: u64,
    pds: [Pd;DOMAINS],
}

fn check_bdf(b: Bdf) -> bool {
    b[4] == b':' && b[7] == b':' && b[10] == b'.' && b[12] == 0 &&
    b[8] <= b'1' && b[11] <= b'7' &&
    [0,1,2,3,5,6,8,9,11].into_iter().all(|i| matches!(b[i], b'0'..=b'9' | b'a'..=b'f'))
}

fn normalize(mut d: Pd) -> Result<Pd> {
    require(check_bdf(d.bdf) && d.reserved == [0;3] && d.generation != 0)?;
    require(d.total_bytes > 0 && d.free_bytes <= d.total_bytes && d.largest_free <= d.free_bytes)?;
    if d.sku != 200 || d.pd >= DOMAINS as u32 { return Err(UNSUPPORTED); }
    let rates = [d.gmac_s,d.h2d_mb_s,d.d2h_mb_s,d.launch_ns];
    if rates == [0;4] {
        // Affine fits to FC 4/4 hot medians, independent per domain.
        (d.gmac_s, d.launch_ns) = if d.pd == 0 { (44353,59826) } else { (43889,53319) };
        // Host staging proxy, not a unidirectional link measurement.
        d.h2d_mb_s = 1000;
        d.d2h_mb_s = 1000;
    } else {
        require(!rates.contains(&0))?;
    }
    Ok(d)
}

fn topology(input: &[Pd], ordinal: u32) -> Result<Info> {
    require((1..=MAX_DESCRIPTORS).contains(&input.len()))?;
    let mut sorted = [Pd::default();MAX_DESCRIPTORS];
    for (i,&d) in input.iter().enumerate() {
        sorted[i] = normalize(d)?;
        require(d.generation == input[0].generation)?;
    }
    let sorted = &mut sorted[..input.len()];
    sorted.sort_unstable_by_key(|d| (d.bdf,d.pd));
    let mut card = Info {ordinal,..Info::default()};
    for domains in sorted.chunk_by(|a,b| a.bdf == b.bdf) {
        require(domains.len() <= DOMAINS && domains.windows(2).all(|w| w[0].pd != w[1].pd))?;
        if card.card_count == ordinal {
            for &d in domains {
                card.pds[card.count as usize] = d;
                card.count += 1;
                card.free_bytes = add(card.free_bytes,d.free_bytes)?;
                card.shardable_bytes = add(card.shardable_bytes,d.largest_free)?;
                card.largest_free = card.largest_free.max(d.largest_free);
            }
        }
        card.card_count += 1;
    }
    require(ordinal < card.card_count)?;
    Ok(card)
}

impl Info {
    fn check(&self) -> Result<()> {
        require((1..=DOMAINS as u32).contains(&self.count) &&
            self.ordinal < self.card_count && self.card_count <= MAX_DESCRIPTORS as u32)?;
        let mut canonical = topology(&self.pds[..self.count as usize],0)?;
        require(canonical.card_count == 1)?;
        canonical.ordinal = self.ordinal;
        canonical.card_count = self.card_count;
        require(*self == canonical)
    }
}

fn add(a:u64,b:u64) -> Result<u64> { a.checked_add(b).ok_or(INVALID) }
fn mul(a:u64,b:u64) -> Result<u64> { a.checked_mul(b).ok_or(INVALID) }
fn align256(n:u64) -> Result<u64> { Ok(add(n,255)? & !255) }

extern "C" fn discover(p:*const Pd, n:u32, ordinal:u32, out:*mut Info) -> i32 {
    if p.is_null() || out.is_null() || !(1..=MAX_DESCRIPTORS as u32).contains(&n) { return INVALID; }
    let input = unsafe { std::slice::from_raw_parts(p,n as usize) };
    rc(topology(input,ordinal).map(|card| unsafe { out.write(card) }))
}

// The caller owns aligned, nonoverlapping, initialized inputs. Each entry
// computes locally and publishes a complete result only on success.
fn make<Q,P>(card:*const Info, req:*const Q, out:*mut P, f:fn(&Info,&Q)->Result<P>) -> i32 {
    if card.is_null() || req.is_null() || out.is_null() { return INVALID; }
    unsafe { rc(f(&*card,&*req).map(|v| out.write(v))) }
}
extern "C" fn plan(card:*const Info, req:*const fc::Fc, out:*mut fc::Plan) -> i32 {
    make(card,req,out,fc::choose)
}
extern "C" fn validate(card:*const Info, req:*const fc::Fc, previous:*const fc::Plan) -> i32 {
    if card.is_null() || req.is_null() || previous.is_null() { return INVALID; }
    unsafe {
        rc(fc::choose(&*card,&*req).and_then(|p| if p == *previous { Ok(()) } else { Err(OWNER) }))
    }
}
extern "C" fn plan_rows(card:*const Info, req:*const rows::Rows, out:*mut rows::RowPlan) -> i32 {
    make(card,req,out,rows::place)
}

#[repr(C)]
struct Api {
    major:u32, minor:u32, bytes:u32, reserved:u32,
    discover: extern "C" fn(*const Pd,u32,u32,*mut Info)->i32,
    plan: extern "C" fn(*const Info,*const fc::Fc,*mut fc::Plan)->i32,
    validate: extern "C" fn(*const Info,*const fc::Fc,*const fc::Plan)->i32,
    plan_rows: extern "C" fn(*const Info,*const rows::Rows,*mut rows::RowPlan)->i32,
}

#[no_mangle]
pub unsafe extern "C" fn k2rt_card_plan_get_api(r:*const Request,out:Ptr,written:*mut u32) -> i32 {
    negotiate(r,out,written,&Api {
        major:1,minor:0,bytes:size_of::<Api>() as u32,reserved:0,
        discover,plan,validate,plan_rows,
    })
}
