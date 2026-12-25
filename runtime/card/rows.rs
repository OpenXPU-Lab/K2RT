//! Separate physical allocations, never a synthetic concatenated address.
use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Rows {
    pub budget_bytes:u64, pub rows:u64, pub row_bytes:u64, pub tile_rows:u64,
    pub reserve_bytes:u64, pub max_chunk_bytes:u64, pub overhead_bytes:u64,
    pub mode:u32, pub reserved:u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct RowShard {
    pub pd:u32, reserved:u32,
    pub row0:u64, pub rows:u64, pub chunk_rows:u64, pub chunks:u64,
    pub chunk_bytes:u64, pub charged_bytes:u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct RowPlan {
    pub ordinal:u32, pub count:u32,
    pub generation:u64, pub payload_bytes:u64, pub charged_bytes:u64,
    pub shards:[RowShard;DOMAINS],
    pub bdf:Bdf, reserved:[u8;3],
}

// Use maximal whole tiles within each allocation limit. A final short
// allocation is charged separately. Capacity is in tiles, never bytes.
struct Limit { pd:u32, tiles:u64, per_chunk:u64 }

impl Limit {
    fn new(q:&Rows, d:&Pd, tile_bytes:u64) -> Self {
        let limit = q.max_chunk_bytes.min(d.largest_free) & !255;
        let fit = |cap:u64| (cap & !255).saturating_sub(q.overhead_bytes)/tile_bytes;
        let per_chunk = fit(limit);
        if per_chunk == 0 { return Self {pd:d.pd, tiles:0, per_chunk:0}; }
        // Fits the aligned-down limit by construction.
        let size = (per_chunk*tile_bytes+q.overhead_bytes+255) & !255;
        let available = d.free_bytes.saturating_sub(q.reserve_bytes);
        let tiles = available/size*per_chunk + fit(available%size);
        Self {pd:d.pd,tiles,per_chunk}
    }

    fn shard(&self, q:&Rows, start:u64, tiles:u64) -> Result<RowShard> {
        require(tiles != 0 && tiles <= self.tiles)?;
        let per_chunk = self.per_chunk.min(tiles);
        let chunks = tiles.div_ceil(per_chunk);
        let last = tiles-(chunks-1)*per_chunk;
        let size = |n| align256(add(mul(n,q.row_bytes)?,q.overhead_bytes)?);
        let chunk_rows = mul(per_chunk,q.tile_rows)?;
        let chunk_bytes = size(chunk_rows)?;
        let bytes = add(mul(chunks-1,chunk_bytes)?,size(mul(last,q.tile_rows)?)?)?;
        Ok(RowShard {
            pd:self.pd,reserved:0,row0:mul(start,q.tile_rows)?,rows:mul(tiles,q.tile_rows)?,
            chunk_rows,chunks,chunk_bytes,charged_bytes:add(bytes,q.reserve_bytes)?,
        })
    }
}

pub(super) fn place(card:&Info,q:&Rows) -> Result<RowPlan> {
    card.check()?;
    require(q.reserved == 0 && matches!(q.mode,0|3))?;
    require(q.rows > 0 && q.row_bytes > 0 && q.tile_rows > 0 && q.rows % q.tile_rows == 0)?;
    require(q.budget_bytes > 0 && q.max_chunk_bytes > 0)?;
    let tiles = q.rows/q.tile_rows;
    let payload_bytes = mul(q.rows,q.row_bytes)?;
    let tile_bytes = mul(q.tile_rows,q.row_bytes)?;
    let base = RowPlan {
        ordinal:card.ordinal,generation:card.pds[0].generation,bdf:card.pds[0].bdf,
        payload_bytes,..RowPlan::default()
    };
    let [a,b] = card.pds.map(|d| Limit::new(q,&d,tile_bytes));
    if q.mode == 0 {
        for d in [&a,&b] {
            if d.tiles >= tiles {
                let s = d.shard(q,0,tiles)?;
                if s.charged_bytes <= q.budget_bytes {
                    return Ok(RowPlan {count:1,charged_bytes:s.charged_bytes,
                        shards:[s,RowShard::default()],..base});
                }
            }
        }
    }
    if card.count != 2 || tiles < 2 { return Err(if q.mode == 0 {NOMEM} else {UNSUPPORTED}); }
    let lo = tiles.saturating_sub(b.tiles).max(1);
    let hi = a.tiles.min(tiles-1);
    if lo > hi { return Err(NOMEM); }
    // Prefer a balanced split. If a second partial chunk exceeds the card
    // budget, try the nearest complete chunks plus capacity extrema. This
    // bounded policy may reject exotic tighter packing of unequal fragments.
    let mid = (tiles/2).clamp(lo,hi);
    let left = mid/a.per_chunk*a.per_chunk;
    let right = (tiles-mid)/b.per_chunk*b.per_chunk;
    for cut in [mid,left,left.saturating_add(a.per_chunk),tiles-right,
                (tiles-right).saturating_sub(b.per_chunk),lo,hi] {
        if !(lo..=hi).contains(&cut) { continue; }
        let shards = [a.shard(q,0,cut)?,b.shard(q,cut,tiles-cut)?];
        let charged_bytes = add(shards[0].charged_bytes,shards[1].charged_bytes)?;
        if charged_bytes <= q.budget_bytes {
            return Ok(RowPlan {count:2,charged_bytes,shards,..base});
        }
    }
    Err(NOMEM)
}
