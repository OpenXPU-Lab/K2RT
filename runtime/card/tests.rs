use super::*;
use fc::{choose,Fc};
use rows::{place,Rows};

fn pd(id:u32,cap:u64) -> Pd {
    Pd {pd:id,sku:200,bdf:*b"0000:01:00.0\0",generation:1234,
        total_bytes:cap,free_bytes:cap,largest_free:cap,..Pd::default()}
}
fn card() -> Info {
    topology(&[pd(1,8_455_716_864),pd(0,8_455_716_864)],0).unwrap()
}
fn small() -> Fc {
    Fc {m:32,n:128,k:128,pin_pd:u32::MAX,..Fc::default()}
}
fn large() -> Fc {
    Fc {m:1024,n:4096,k:4096,max_abs_x:64,max_abs_w:64,objective:2,..small()}
}

#[test]
fn identity_and_capacity() {
    let d0 = pd(0,1024);
    let mut d1 = pd(1,2048);
    d1.largest_free = 512;
    let info = topology(&[d1,d0],0).unwrap();
    assert_eq!((info.count,info.card_count,info.pds[0].pd),(2,1,0));
    assert_eq!((info.free_bytes,info.shardable_bytes,info.largest_free),(3072,1536,1024));
    assert_eq!(topology(&[d0,d0],0),Err(INVALID));
    assert_eq!(topology(&[d0,Pd{generation:1,..d1}],0),Err(INVALID));
    assert_eq!(topology(&[Pd{sku:0,..d0}],0),Err(UNSUPPORTED));
    assert_eq!(topology(&[pd(3,1024)],0),Err(UNSUPPORTED));
    assert_eq!(topology(&[Pd{gmac_s:1,..d0}],0),Err(INVALID));
    assert_eq!(topology(&[Pd{largest_free:1025,..d0}],0),Err(INVALID));
    assert_eq!(topology(&[pd(1,u64::MAX),d0],0),Err(INVALID));
    for bdf in [*b"0000:01:20.0\0",*b"0000:01:00.8\0",*b"0000:01:00.0!",*b"0000:gg:00.0\0"] {
        assert_eq!(topology(&[Pd{bdf,..d0}],0),Err(INVALID));
    }
    d1.bdf = *b"0000:00:1a.0\0";
    let first = topology(&[d0,d1],0).unwrap();
    assert_eq!((first.count,first.card_count,first.pds[0].pd),(1,2,1));
    assert_eq!(topology(&[d1,d0],1).unwrap().pds[0].pd,0);
    assert_eq!(topology(&[d1,d0],2),Err(INVALID));
    assert_eq!(choose(&first,&Fc{mode:2,..large()}),Err(UNSUPPORTED));
    assert_eq!(choose(&first,&Fc{pin_pd:0,..small()}),Err(UNSUPPORTED));
    assert_eq!(choose(&Info{card_count:u32::MAX,..info},&small()),Err(INVALID));
}

#[test]
fn input_limits_and_stale_plan() {
    let c = card();
    for q in [Fc{m:31,..small()},Fc{n:192,..small()},Fc{k:32,..small()},
              Fc{transport:1,..small()},Fc{max_abs_w:65,..large()},
              Fc{k:4224,max_abs_w:1,..large()},Fc{n:1<<31,..small()}] {
        assert_eq!(choose(&c,&q),Err(UNSUPPORTED));
    }
    for q in [Fc{workspace_bytes:u64::MAX,..small()},Fc{max_abs_w:128,..small()},
              Fc{mode:2,pin_pd:1,..small()},Fc{guard_bytes:1,..small()}] {
        assert_eq!(choose(&c,&q),Err(INVALID));
    }
    let p = choose(&c,&small()).unwrap();
    assert_eq!(validate(&c,&small(),&p),0);
    {
        let mut fresh = c;
        for d in &mut fresh.pds { d.generation+=1; }
        assert_eq!(validate(&fresh,&small(),&p),OWNER);
        for d in &mut fresh.pds { d.generation-=1; d.bdf[6]=b'2'; }
        assert_eq!(validate(&fresh,&small(),&p),OWNER);
    }
    let mut forged = p;
    forged.shards[0].n0=1;
    assert_eq!(validate(&c,&small(),&forged),OWNER);
}

#[test]
fn transfer_and_arena_contract() {
    let c = card();
    let p = choose(&c,&small()).unwrap();
    assert_eq!((p.count,p.axis,p.shards[0].pd),(1,1,1));
    let s = p.shards[0];
    assert_eq!((s.hot_h2d_bytes,s.cold_h2d_bytes,s.d2h_bytes),(4112,20528,16384));
    assert_eq!(s.arena_bytes,37120);
    let audit = choose(&c,&Fc{guard_bytes:256,pin_pd:0,..small()}).unwrap();
    let s = audit.shards[0];
    // Match the old small pooled FC receipt byte for byte.
    assert_eq!((s.pd,s.hot_h2d_bytes,s.cold_h2d_bytes,s.d2h_bytes),(0,22032,39984,39984));
    assert_eq!(s.arena_bytes,40192);
    assert!(audit.cold_ns > audit.resident_ns && audit.resident_ns > audit.compute_ns);
    assert_eq!(choose(&c,&Fc{objective:0,..large()}).unwrap().count,1);
    assert_eq!(choose(&c,&Fc{objective:1,..large()}).unwrap().count,1);
    assert_eq!(choose(&c,&large()).unwrap().count,2);
}

#[test]
fn exact_cuts_and_asymmetric_cost() {
    let mut c = card();
    c.pds[1].gmac_s = 10_000;
    for axis in [2,3] {
        let q = Fc{mode:axis,..large()};
        let p = choose(&c,&q).unwrap();
        let [a,b] = p.shards;
        assert_eq!((a.pd,b.pd,a.m0,a.n0,p.count),(0,1,0,0,2));
        assert!(a.m*a.n > b.m*b.n);
        assert_eq!(a.m*a.n+b.m*b.n,q.m*q.n);
        assert_eq!(p.gather_bytes,a.y_bytes+b.y_bytes);
        for s in [a,b] {
            assert!(s.m > 0 && s.n > 0 && s.m%32==0 && s.n%128==0);
        }
        if axis==2 {
            assert_eq!((b.m0,b.n0,b.n+a.n,a.m,b.m),(0,a.n,q.n,q.m,q.m));
            assert_eq!(p.replicated_bytes,a.x_bytes);
        } else {
            assert_eq!((b.m0,b.n0,b.m+a.m,a.n,b.n),(a.m,0,q.m,q.n,q.n));
            assert_eq!(p.replicated_bytes,a.w_bytes);
        }
    }
}

#[test]
fn split_over_budget_and_fragmentation() {
    let q = Fc{n:512,..small()};
    let mut d0 = pd(0,1<<20);
    let mut d1 = pd(1,1<<20);
    d0.largest_free=37_120;
    d1.largest_free=102_656;
    let c = topology(&[d1,d0],0).unwrap();
    let p = choose(&c,&q).unwrap();
    assert_eq!((p.axis,p.shards[0].n,p.shards[1].n),(2,128,384));
    assert_eq!(choose(&c,&Fc{mode:1,..q}),Err(NOMEM));
    assert_eq!(choose(&c,&Fc{workspace_bytes:256,..q}),Err(NOMEM));
    assert_eq!(choose(&c,&Fc{guard_bytes:256,..q}),Err(NOMEM));
    assert_eq!(choose(&c,&Fc{mode:3,..q}),Err(UNSUPPORTED));
}

#[test]
fn chunked_rows_eight_gib_and_pressure() {
    let c = card();
    let q = Rows{rows:128*4096,row_bytes:16384,tile_rows:4096,max_chunk_bytes:67_109_376,
        reserve_bytes:64*16896,overhead_bytes:512,budget_bytes:128*67_126_272,..Rows::default()};
    let p = place(&c,&q).unwrap();
    assert_eq!((p.count,p.payload_bytes,p.charged_bytes),(2,1<<33,q.budget_bytes));
    for (i,s) in p.shards.iter().enumerate() {
        assert_eq!((s.row0,s.rows,s.chunks),(i as u64*64*4096,64*4096,64));
        assert_eq!((s.chunk_rows,s.chunk_bytes,s.charged_bytes),(4096,q.max_chunk_bytes,q.budget_bytes/2));
    }
    assert_eq!(place(&c,&Rows{budget_bytes:q.budget_bytes-1,..q}),Err(NOMEM));
    assert_eq!(place(&c,&Rows{max_chunk_bytes:q.max_chunk_bytes-1,..q}),Err(NOMEM));
    assert_eq!(place(&c,&Rows{row_bytes:u64::MAX,..q}),Err(INVALID));
    assert_eq!(place(&c,&Rows{tile_rows:0,..q}),Err(INVALID));
    let ramp = Rows{rows:8192,..q};
    assert_eq!(place(&c,&ramp).unwrap().count,1);
    assert_eq!(place(&c,&Rows{mode:3,..ramp}).unwrap().count,2);
}

#[test]
fn chunked_rows_unequal_tail_and_padding() {
    let mut d = pd(0,8448);
    d.largest_free=1536;
    let c = topology(&[d,pd(1,1024)],0).unwrap();
    let q = Rows {rows:30,row_bytes:256,tile_rows:1,max_chunk_bytes:1536,overhead_bytes:1,
        budget_bytes:9472,..Rows::default()};
    let p = place(&c,&q).unwrap();
    let [a,b] = p.shards;
    assert_eq!((a.rows,a.chunks,a.chunk_rows,a.charged_bytes),(27,6,5,8448));
    assert_eq!(b.row0,a.rows);
    assert_eq!(b.charged_bytes,1024);
}

#[test]
fn two_cards_with_bdf_local_pd_numbers() {
    let [a,b] = card().pds;
    let c = Pd{bdf:*b"0000:11:01.2\0",..a};
    let d = Pd{bdf:c.bdf,..b};
    let devices = [d,b,c,a];
    let first = topology(&devices,0).unwrap();
    let second = topology(&devices,1).unwrap();
    assert_eq!((first.card_count,second.card_count),(2,2));
    assert_eq!((first.pds,second.pds),([a,b],[c,d]));
    assert_eq!(choose(&first,&large()).unwrap().bdf,a.bdf);
    assert_eq!(choose(&second,&large()).unwrap().bdf,c.bdf);
    assert_eq!(topology(&[a,c,b,c],0),Err(INVALID));
    assert_eq!(topology(&[a,b,b,c],1),Err(INVALID));
}
