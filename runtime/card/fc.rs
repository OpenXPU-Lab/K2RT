use super::*;

const AUTO:u32 = 0;
const SINGLE:u32 = 1;
const SPLIT_N:u32 = 2;
const SPLIT_M:u32 = 3;
const ANY_PD:u32 = u32::MAX;
const M_TILE:u32 = 32;
const N_TILE:u32 = 128;
const BARRIER_NS:u64 = 58_000;
const HOST_MERGE_MB_S:u64 = 10_000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Fc {
    pub m:u32, pub n:u32, pub k:u32, pub guard_bytes:u32,
    pub mode:u32, pub pin_pd:u32, pub transport:u32, pub objective:u32,
    pub workspace_bytes:u64, pub max_abs_x:u32, pub max_abs_w:u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shard {
    pub pd:u32, pub m0:u32, pub n0:u32, pub m:u32, pub n:u32, reserved:u32,
    pub x_bytes:u64, pub w_bytes:u64, pub y_bytes:u64, pub arena_bytes:u64,
    pub cold_h2d_bytes:u64, pub hot_h2d_bytes:u64, pub d2h_bytes:u64, pub compute_ns:u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Plan {
    pub m:u32, pub n:u32, pub k:u32, pub guard_bytes:u32,
    pub axis:u32, pub count:u32, pub ordinal:u32, pub sku:u32,
    pub generation:u64, pub workspace_bytes:u64, pub replicated_bytes:u64, pub gather_bytes:u64,
    pub cold_ns:u64, pub resident_ns:u64, pub compute_ns:u64, pub merge_ns:u64,
    pub shards:[Shard;DOMAINS],
    pub bdf:Bdf, reserved:[u8;3],
}

fn max_abs(bound:u32) -> Result<u64> {
    require(bound <= 127)?;
    Ok(if bound == 0 { 127 } else { bound as u64 })
}

fn validate_shape(card:&Info,q:&Fc) -> Result<()> {
    card.check()?;
    require(q.m > 0 && q.n > 0 && q.k > 0 && matches!(q.guard_bytes,0|256))?;
    require(q.mode <= SPLIT_M && q.objective <= 2)?;
    let limit = max_abs(q.max_abs_x)? * max_abs(q.max_abs_w)? * u64::from(q.k);
    if q.transport != 0 || q.m % M_TILE != 0 || q.n % N_TILE != 0 ||
        q.k % 128 != 0 || q.k > 4096 || limit > (1<<24) {
        return Err(UNSUPPORTED);
    }
    if q.pin_pd != ANY_PD {
        require(q.mode <= SINGLE)?;
        if !card.pds[..card.count as usize].iter().any(|p| p.pd == q.pin_pd) {
            return Err(UNSUPPORTED);
        }
    }
    // At most two launches. Even a perfect split cannot address more.
    let (m,n,k) = (q.m as u64,q.n as u64,q.k as u64);
    if [m*k,n*k,m*n].into_iter().any(|s| s > card.count as u64 * i32::MAX as u64) {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

fn shard(q:&Fc,d:&Pd,m0:u32,n0:u32,m:u32,n:u32) -> Result<Shard> {
    let (rows,cols,k,g) = (m as u64,n as u64,q.k as u64,q.guard_bytes as u64);
    let (x,w,y) = (rows*k,cols*k,rows*cols);
    if [x,w,y].into_iter().any(|s| s > i32::MAX as u64) { return Err(UNSUPPORTED); }
    let y = y*4;
    // X/W/Y are 64-byte multiples. Round each of the three 16-byte scale
    // arrays to an independent 64-byte lease, including both guards.
    let arena_bytes = align256(add(x+w+y+3*64+12*g,q.workspace_bytes)?)?;
    if arena_bytes > d.largest_free { return Err(NOMEM); }
    let setup = w+32+6*g;
    let hot = x+16+6*g+if g == 0 { 0 } else { y };
    let read = if g == 0 { y } else { x+w+y+48+12*g };
    let compute_ns = add(d.launch_ns,(y/4*k).div_ceil(d.gmac_s))?;
    Ok(Shard {
        pd:d.pd,m0,n0,m,n,reserved:0,x_bytes:x,w_bytes:w,y_bytes:y,arena_bytes,
        cold_h2d_bytes:setup+hot,hot_h2d_bytes:hot,d2h_bytes:read,compute_ns,
    })
}

// No transfer overlap credit. Charge every byte crossing the common PCI
// link, including duplicates and debug copies. One barrier for two workers.
fn estimate(q:&Fc,card:&Info,axis:u32,cut:u32,start:usize) -> Result<Plan> {
    let mut p = Plan {
        m:q.m,n:q.n,k:q.k,guard_bytes:q.guard_bytes,axis,count:if axis==SINGLE {1} else {2},
        ordinal:card.ordinal,sku:card.pds[0].sku,generation:card.pds[0].generation,
        workspace_bytes:q.workspace_bytes,bdf:card.pds[0].bdf,..Plan::default()
    };
    if p.count == 2 {
        p.replicated_bytes = u64::from(if axis==SPLIT_N {q.m} else {q.n})*u64::from(q.k);
        p.gather_bytes = q.m as u64*q.n as u64*4;
        p.merge_ns = (p.gather_bytes*1000).div_ceil(HOST_MERGE_MB_S);
    }
    for i in 0..p.count as usize {
        let d = &card.pds[start+i];
        let s = match (axis,i) {
            (SPLIT_N,0) => shard(q,d,0,0,q.m,cut)?,
            (SPLIT_N,_) => shard(q,d,0,cut,q.m,q.n-cut)?,
            (SPLIT_M,0) => shard(q,d,0,0,cut,q.n)?,
            (SPLIT_M,_) => shard(q,d,cut,0,q.m-cut,q.n)?,
            _ => shard(q,d,0,0,q.m,q.n)?,
        };
        p.shards[i] = s;
        p.compute_ns = p.compute_ns.max(s.compute_ns);
        let read = (s.d2h_bytes*1000).div_ceil(d.d2h_mb_s);
        p.cold_ns += read+(s.cold_h2d_bytes*1000).div_ceil(d.h2d_mb_s);
        p.resident_ns += read+(s.hot_h2d_bytes*1000).div_ceil(d.h2d_mb_s);
    }
    if p.count == 2 { p.compute_ns = add(p.compute_ns,BARRIER_NS)?; }
    let common = add(p.compute_ns,p.merge_ns)?;
    p.cold_ns = add(p.cold_ns,common)?;
    p.resident_ns = add(p.resident_ns,common)?;
    Ok(p)
}

pub(super) fn choose(card:&Info,q:&Fc) -> Result<Plan> {
    validate_shape(card,q)?;
    let mut best:Option<Plan> = None;
    let mut failure = UNSUPPORTED;
    let score = |p:&Plan| match q.objective {
        0 => p.cold_ns, 1 => p.resident_ns, _ => p.compute_ns,
    };
    let mut consider = |candidate:Result<Plan>| -> Result<()> {
        match candidate {
            Ok(p) if best.as_ref().is_none_or(|old| score(&p) < score(old)) => best=Some(p),
            Ok(_) | Err(UNSUPPORTED) => (),
            Err(NOMEM) => failure=NOMEM,
            Err(error) => return Err(error),
        }
        Ok(())
    };
    if q.mode <= SINGLE {
        for i in 0..card.count as usize {
            if q.pin_pd == ANY_PD || q.pin_pd == card.pds[i].pd {
                consider(estimate(q,card,SINGLE,0,i))?;
            }
        }
    }
    if card.count == 2 && q.pin_pd == ANY_PD {
        // Every legal cut of a single output tensor, without padding,
        // cross-PD pointers, duplicate rows or K-reductions.
        for (axis,dim,tile) in [(SPLIT_N,q.n,N_TILE),(SPLIT_M,q.m,M_TILE)] {
            if q.mode == AUTO || q.mode == axis {
                for i in 1..dim/tile { consider(estimate(q,card,axis,i*tile,0))?; }
            }
        }
    }
    best.ok_or(failure)
}
