//! One PD-local arena backed by an ordinary, private owner allocation.
//! Sorted occupied ranges encode every hole, including alignment padding.
//! Removing an entry implicitly coalesces both neighbors without allocating.
use super::*;
#[path = "pool_compute.rs"]
pub(super) mod compute;
#[path = "resident/physical.rs"]
pub(super) mod resident;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Lease {
    owner: u64, generation: u64, id: u64, pd: u32, reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Ticket {
    owner: u64, generation: u64, serial: u64, stream: u64, pd: u32, reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Stats {
    owner: u64, generation: u64, stream: u64, capacity: u64, free_bytes: u64, largest_free: u64,
    pinned_bytes: u64, deferred_bytes: u64, peak_bytes: u64,
    requests: u64, granted: u64, reused: u64, resident_hits: u64, backing_allocs: u64,
    h2d_bytes: u64, d2h_bytes: u64, pd: u32, failed: u32,
}
struct Block {
    start: u64, end: u64, len: u64, key: u64, id: u64, ready: bool,
    prefix: u64,
    exchange_pins: u32,
}
impl Block {
    fn addr(&self, off: u64, n: u64) -> Result<u64,i32> {
        require(n != 0 && n <= self.len && off <= self.len-n)?;
        Ok(self.start+off)
    }
}
pub(super) struct Arena {
    pub slot: usize,
    base: u64,
    blocks: Vec<Block>,
    // Union of all previously granted physical intervals. Holes skipped by
    // alignment never inflate the reuse numerator, even after coalescence.
    used: Vec<(u64,u64)>,
    stats: Stats,
    pending: Option<usize>,
}
impl Arena {
    pub(super) fn exchange_source(&self, lease: *const Lease) -> Result<(u64, u64), i32> {
        let block = &self.blocks[self.lookup(lease)?];
        require(block.ready)?;
        Ok((block.start, block.len))
    }
    pub(super) fn pin_exchange(&mut self, start: u64) -> Status {
        let i = self.exchange_index(start)?;
        let block = &mut self.blocks[i];
        block.exchange_pins = block.exchange_pins.checked_add(1).ok_or(NOMEM)?;
        Ok(())
    }
    pub(super) fn unpin_exchange(&mut self, start: u64) {
        let i = self.exchange_index(start).expect("live exchange pins its block");
        let block = &mut self.blocks[i];
        block.exchange_pins -= 1;
        if block.exchange_pins == 0 && block.id == 0 && block.key == 0 {
            self.remove(i);
        }
    }
    fn exchange_index(&self, start: u64) -> Result<usize, i32> {
        self.blocks.binary_search_by_key(&start, |block| block.start).map_err(|_| INVALID)
    }
    fn lookup(&self, ptr: *const Lease) -> Result<usize,i32> {
        require(!ptr.is_null())?;
        let l = unsafe { ptr.read() };
        let s = &self.stats;
        if (s.owner,s.generation,s.pd)!=(l.owner,l.generation,l.pd) { return Err(OWNER); }
        require(l.id!=0 && l.reserved==0)?;
        self.blocks.iter().position(|b| b.id==l.id).ok_or(INVALID)
    }
    fn find(&self, size: u64, align: u64) -> Result<(usize,u64),i32> {
        let mut cursor = self.base;
        for i in 0..=self.blocks.len() {
            let start = cursor.checked_add(align-1).ok_or(NOMEM)? & !(align-1);
            let limit = self.blocks.get(i).map_or(self.base+self.stats.capacity,|b| b.start);
            if start<=limit && size<=limit-start { return Ok((i,start)); }
            cursor = self.blocks.get(i).map_or(limit,|b| b.end);
        }
        Err(NOMEM)
    }
    fn mark(&mut self, start:u64, end:u64) -> bool {
        let i = self.used.partition_point(|r| r.1 < start);
        if self.used.get(i).is_some_and(|r| r.0<=start && end<=r.1) { return true; }
        let (mut left, mut right)=(start,end);
        let mut j=i;
        while let Some(&(a,b))=self.used.get(j) {
            if a>right { break; }
            left=left.min(a);
            right=right.max(b);
            j+=1;
        }
        self.used.drain(i..j);
        self.used.insert(i,(left,right));
        false
    }
    fn remove(&mut self, i:usize) {
        let b=self.blocks.remove(i);
        self.stats.free_bytes+=b.end-b.start;
        if b.key!=0 { self.stats.pinned_bytes-=b.end-b.start; }
        if let Some(j)=self.pending.as_mut() {
            if i<*j { *j-=1; }
        }
    }
    pub fn complete(&mut self) {
        if let Some(i)=self.pending.take() {
            self.stats.deferred_bytes=0;
            if self.blocks[i].id==0 && self.blocks[i].key==0 &&
                self.blocks[i].exchange_pins==0 { self.remove(i); }
            else { self.blocks[i].ready=true; }
        }
    }
    fn ticket(&self, serial:u64)->Ticket {
        let s=&self.stats;
        Ticket {owner:s.owner,generation:s.generation,serial,stream:s.stream,pd:s.pd,reserved:0}
    }
}
impl Owner {
    pub(super) fn arena(&mut self) -> Result<&mut Arena,i32> { self.pool.as_mut().ok_or(INVALID) }
}
extern "C" fn create(c: Ctx, capacity: u64) -> i32 {
    access(c,Some(false),|o| {
        require(capacity>0 && capacity%64==0 && o.s.pd<=1)?;
        if o.pool.is_some() { return Err(ALREADY_OWNED); }
        let slot=o.allocations.iter().position(|a| !a.occupied()).ok_or(NOMEM)?;
        o.allocate(slot,capacity)?;
        let stats=Stats {owner:c as usize as u64,pd:o.s.pd,generation:o.s.generation,stream:o.s.stream,
            capacity,free_bytes:capacity,backing_allocs:1,..Stats::default()};
        o.pool=Some(Arena {slot,base:o.allocations[slot].base,blocks:Vec::new(),used:Vec::new(),stats,pending:None});
        Ok(())
    })
}
extern "C" fn acquire(c: Ctx, len:u64, alignment:u64, key:u64, src:Const, out:*mut Lease)->i32 {
    access(c,Some(false),|o| {
        require(!out.is_null() && len>0 && alignment>=64 && alignment.is_power_of_two() && (key!=0 || src.is_null()))?;
        let size=len.checked_add(63).ok_or(INVALID)? & !63;
        o.live()?;
        let idle=o.s.channel==IDLE;
        let p=o.arena()?;
        p.stats.requests=p.stats.requests.saturating_add(1);
        if !idle { return Err(BUSY); }
        let id=fresh()? as u64;
        let cached=if key!=0 {p.blocks.iter_mut().find(|b| b.key==key)} else {None};
        if let Some(b)=cached {
            require(src.is_null() && b.len==len && b.start%alignment==0)?;
            if b.id!=0 || b.exchange_pins!=0 { return Err(BUSY); }
            b.id=id;
            p.stats.resident_hits=p.stats.resident_hits.saturating_add(1);
            p.stats.reused=p.stats.reused.saturating_add(1);
        } else {
            require(key==0 || !src.is_null())?;
            let (i,start)=p.find(size,alignment)?;
            let end=start+size;
            p.blocks.try_reserve(1).map_err(|_| NOMEM)?;
            p.used.try_reserve(1).map_err(|_| NOMEM)?;
            if key!=0 {
                let (slot,off)=(p.slot,start-p.base);
                // No lease is published before the weight upload completes.
                // Any ambiguous submission pins the entire failed owner.
                o.upload(slot,off,src,len)?;
                let p=o.arena()?;
                p.stats.h2d_bytes=p.stats.h2d_bytes.saturating_add(len);
                p.stats.pinned_bytes+=size;
            }
            let p=o.arena()?;
            p.blocks.insert(i,Block {start,end,len,key,id,ready:key!=0,prefix:0,exchange_pins:0});
            if p.mark(start,end) { p.stats.reused=p.stats.reused.saturating_add(1); }
            p.stats.free_bytes-=size;
            p.stats.peak_bytes=p.stats.peak_bytes.max(p.stats.capacity-p.stats.free_bytes);
        }
        let s=&mut o.arena()?.stats;
        s.granted=s.granted.saturating_add(1);
        unsafe { out.write(Lease {owner:s.owner,generation:s.generation,id,pd:s.pd,reserved:0}); }
        Ok(())
    })
}
extern "C" fn release(c:Ctx, lease:*mut Lease)->i32 {
    access(c,Some(false),|o| {
        // A failed compute borrows several blocks. Only drain can retire it.
        if o.s.channel==STREAM && o.pool_submit.is_some() { return Err(BUSY); }
        let i=o.arena()?.lookup(lease)?;
        o.identity()?;
        let p=o.arena()?;
        let b=&mut p.blocks[i];
        b.id=0;
        if p.pending==Some(i) { p.stats.deferred_bytes=b.end-b.start; }
        else if b.key==0 && b.exchange_pins==0 { p.remove(i); }
        unsafe { lease.write(Lease::default()); }
        Ok(())
    })
}
extern "C" fn evict(c:Ctx,key:u64)->i32 {
    access(c,Some(false),|o| {
        require(key!=0)?;
        o.live()?;
        if o.s.channel!=IDLE { return Err(BUSY); }
        let p=o.arena()?;
        let i=p.blocks.iter().position(|b| b.key==key).ok_or(INVALID)?;
        if p.blocks[i].id!=0 || p.blocks[i].exchange_pins!=0 { return Err(BUSY); }
        p.remove(i);
        Ok(())
    })
}
extern "C" fn view(c:Ctx,lease:*const Lease,off:u64,n:u64,out:*mut u64)->i32 {
    access(c,Some(false),|o| {
        if o.pool_submit.is_some() { return Err(-9); } // K2RT_UNSUPPORTED
        require(!out.is_null())?;
        o.live()?;
        if o.s.channel!=IDLE { return Err(BUSY); }
        let p=o.arena()?;
        let addr=p.blocks[p.lookup(lease)?].addr(off,n)?;
        unsafe { out.write(addr); }
        Ok(())
    })
}
extern "C" fn submit(c:Ctx,lease:*const Lease,src:Const,n:u64,out:*mut Ticket)->i32 {
    access(c,Some(false),|o| {
        require(!out.is_null() && !src.is_null())?;
        if o.s.channel!=IDLE { return Err(BUSY); }
        let p=o.arena()?;
        let i=p.lookup(lease)?;
        let b=&p.blocks[i];
        if b.exchange_pins!=0 { return Err(BUSY); }
        require(b.key==0 && n==b.len)?;
        let (slot,off)=(p.slot,b.start-p.base);
        let result=o.start_upload(slot,off,src,n);
        if o.s.channel==UPLOAD { o.arena()?.pending=Some(i); }
        result?;
        let serial=o.s.serial;
        let p=o.arena()?;
        p.stats.h2d_bytes=p.stats.h2d_bytes.saturating_add(n);
        unsafe { out.write(p.ticket(serial)); }
        Ok(())
    })
}
extern "C" fn wait(c:Ctx,t:*const Ticket)->i32 {
    access(c,Some(false),|o| {
        require(!t.is_null() && o.s.channel==UPLOAD)?;
        let serial=o.s.serial;
        let p=o.arena()?;
        require(p.pending.is_some() && unsafe {t.read()}==p.ticket(serial))?;
        o.wait(false)
    })
}
extern "C" fn download(c:Ctx,lease:*const Lease,off:u64,dst:Ptr,n:u64)->i32 {
    access(c,Some(false),|o| {
        if o.s.channel!=IDLE { return Err(BUSY); }
        let p=o.arena()?;
        let i=p.lookup(lease)?;
        let b=&p.blocks[i];
        require(b.ready)?;
        let (slot,offset)=(p.slot,b.addr(off,n)?-p.base);
        let result=o.download(slot,offset,dst,n);
        // The backend may retain the device range even on a failed D2H.
        if o.s.channel==DOWNLOAD { o.arena()?.pending=Some(i); }
        result?;
        let s=&mut o.arena()?.stats;
        s.d2h_bytes=s.d2h_bytes.saturating_add(n);
        Ok(())
    })
}
extern "C" fn stats(c:Ctx,out:*mut Stats)->i32 {
    access(c,Some(false),|o| {
        require(!out.is_null())?;
        let failed=o.s.failed;
        let p=o.arena()?;
        let mut s=p.stats;
        let mut cursor=p.base;
        for b in &p.blocks {
            s.largest_free=s.largest_free.max(b.start-cursor);
            cursor=b.end;
        }
        s.largest_free=s.largest_free.max(p.base+s.capacity-cursor);
        s.failed=failed;
        unsafe {out.write(s);}
        Ok(())
    })
}
#[repr(C)]
struct Api {
    major:u32, minor:u32, bytes:u32, reserved:u32,
    create:extern "C" fn(Ctx,u64)->i32,
    acquire:extern "C" fn(Ctx,u64,u64,u64,Const,*mut Lease)->i32,
    release:extern "C" fn(Ctx,*mut Lease)->i32,
    evict:extern "C" fn(Ctx,u64)->i32,
    view:extern "C" fn(Ctx,*const Lease,u64,u64,*mut u64)->i32,
    submit:extern "C" fn(Ctx,*const Lease,Const,u64,*mut Ticket)->i32,
    wait:extern "C" fn(Ctx,*const Ticket)->i32,
    download:extern "C" fn(Ctx,*const Lease,u64,Ptr,u64)->i32,
    stats:extern "C" fn(Ctx,*mut Stats)->i32,
}
#[no_mangle]
pub unsafe extern "C" fn k2rt_pool_get_api(r:*const Request,out:Ptr,written:*mut u32)->i32 {
    negotiate(r,out,written,&Api {major:1,minor:0,bytes:size_of::<Api>() as u32,reserved:0,
        create,acquire,release,evict,view,submit,wait,download,stats})
}
