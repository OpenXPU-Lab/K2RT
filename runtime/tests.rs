use super::*;
use std::ptr::null_mut;
#[cfg(feature="dispatch")]
#[path="queue_tests.rs"]
mod queue_tests;

#[cfg(k2rt_rows16)]
const GRAPH_SIZES: [u64;5] = [64,4160,1024,2048,1024];
#[cfg(not(k2rt_rows16))]
const GRAPH_SIZES: [u64;5] = [64,4160,64,2048,128];

#[derive(Default)]
struct Mock {
    fault: i32,
    bad_identity: bool,
    blocked: bool,
    launches: u32,
    waits: u32,
    frees: u32,
    destroys: u32,
    saved: usize,
    device: [u8; 16],
}

fn fake(p: Ptr) -> &'static mut Mock { unsafe { &mut *p.cast::<Mock>() } }
extern "C" fn check(p: Ptr, pd: u32, generation: u64, stream: u64) -> i32 {
    if fake(p).bad_identity || (pd, generation, stream) != (1, 44, 72) { -11 } else { 0 }
}
extern "C" fn alloc(p: Ptr, i: u32, _: u64, out: *mut u64) -> i32 {
    let f = fake(p);
    if f.fault == 9 && i == 2 { return -90; }
    unsafe { *out = if f.fault == 10 { 8192 } else { 8192 * (1 + i as u64) }; }
    0
}
extern "C" fn free(p: Ptr, i: u32, _: u64) -> i32 {
    fake(p).frees += 1;
    if fake(p).fault == 11 && i == 0 { -110 } else { 0 }
}
extern "C" fn upload(p: Ptr, a: u64, data: Const, n: u64) -> i32 {
    let f = fake(p);
    f.saved = data as usize;
    if f.fault == 1 { return -10; }
    if n <= 16 {
        let off = (a % 8192) as usize;
        unsafe { std::ptr::copy_nonoverlapping(data.cast::<u8>(), f.device.as_mut_ptr().add(off), n as usize) }
    }
    0
}
extern "C" fn setup(p: Ptr, i: u32, _: u64, _: u64, _: u64) -> i32 {
    if fake(p).fault == 3 + i as i32 * 2 { -30 - i as i32 } else { 0 }
}
extern "C" fn launch(p: Ptr, i: u32) -> i32 {
    fake(p).launches += 1;
    if fake(p).fault == 4 + i as i32 * 2 { -40 - i as i32 } else { 0 }
}
extern "C" fn wait(p: Ptr, ch: u32) -> i32 {
    let f = fake(p);
    f.waits += 1;
    if f.blocked || (ch == UPLOAD && f.fault == 2) || (ch == STREAM && f.fault == 7) { -70 } else { 0 }
}
extern "C" fn download(p: Ptr, a: u64, dst: Ptr, n: u64) -> i32 {
    let f = fake(p);
    f.saved = dst as usize;
    if f.fault == 8 { return -80; }
    if n <= 16 {
        let off = (a % 8192) as usize;
        unsafe { std::ptr::copy_nonoverlapping(f.device.as_ptr().add(off), dst.cast::<u8>(), n as usize) }
    }
    0
}
extern "C" fn destroy(p: Ptr) -> i32 { fake(p).destroys += 1; 0 }
fn backend_for(user: Ptr) -> Backend {
    Backend {
        major: 1, bytes: size_of::<Backend>() as u32, pd: 1, reserved: 0, generation: 44, stream: 72,
        user, check: Some(check), alloc: Some(alloc), release: Some(free),
        upload: Some(upload), setup: Some(setup), launch: Some(launch), wait: Some(wait),
        download: Some(download), destroy: Some(destroy)
    }
}
fn open(f: &mut Mock, api: Open) -> Ctx {
    let backend = backend_for((f as *mut Mock).cast());
    let mut c = null_mut();
    assert_eq!(api(&backend, &mut c), OK);
    c
}

fn duplicate(address: usize) -> i32 {
    let mut handle = null_mut();
    let b = backend_for(address as Ptr);
    let status = (Q_API.open)(&b,&mut handle);
    if status != OK { assert!(handle.is_null()); }
    status
}

#[test]
fn global_user_exclusion_survives_pending_and_releases_after_consumption() {
    let mut f = Mock { fault:1,..Mock::default() };
    let address = (&mut f as *mut Mock) as usize;
    let mut c = open(&mut f,BUFFER_API.open);
    let mut s = State::default();
    assert_eq!(std::thread::spawn(move || duplicate(address)).join().unwrap(),-10);
    assert_eq!(duplicate(address),-10);
    let mut id = 0;
    assert_eq!((BUFFER_API.alloc)(c,16,&mut id),OK);
    let data = [0u8;16];
    assert_eq!((BUFFER_API.upload)(c,id,0,data.as_ptr().cast(),16),BACKEND);
    assert_eq!(close(&mut c,&mut s),BUSY);
    assert_eq!(std::thread::spawn(move || duplicate(address)).join().unwrap(),-10);
    assert_eq!(f.destroys,0);
    f.fault=11;
    assert_eq!(drain(c),OK);
    assert_eq!(close(&mut c,&mut s),RELEASE);
    assert_eq!((f.destroys,f.frees),(1,1));
    let mut another = open(&mut f,BUFFER_API.open);
    assert_eq!(close(&mut another,&mut s),OK);
    assert_eq!(f.destroys,2);
}

#[test]
fn lost_thread_cannot_retransfer_backend() {
    // Keep the synthetic backend alive just as the leaked DMA owner would be.
    let address = Box::into_raw(Box::new(Mock::default())) as usize;
    assert_eq!(std::thread::spawn(move || duplicate(address)).join().unwrap(),OK);
    assert_eq!(duplicate(address),-10);
}

#[test]
fn rejected_identity_does_not_keep_a_reservation() {
    let mut f = Mock { bad_identity:true,..Mock::default() };
    let address = (&mut f as *mut Mock) as usize;
    assert_eq!(duplicate(address),BACKEND);
    f.bad_identity=false;
    let mut c = open(&mut f,BUFFER_API.open);
    assert_eq!(close(&mut c,&mut State::default()),OK);
}

#[test]
fn partial_submission_and_transfer_faults_retain_until_proved() {
    for (fault,channel,accepted,ambiguous) in [
        (1,UPLOAD,0,1), (2,UPLOAD,7,0), (3,IDLE,0,0), (4,STREAM,0,1),
        (5,STREAM,1,0), (6,STREAM,1,1), (7,STREAM,2,0), (8,DOWNLOAD,0,1)
    ] {
        let mut f = Mock { fault, ..Mock::default() };
        let a = &Q_API;
        let mut c = open(&mut f, a.open);
        let mut state = State::default();
        let mut addr = [0;7];
        let [x,w,t,v,y] = GRAPH_SIZES;
        let sizes = [x,w,t,v,y,512,512];
        let mut src = [9u8;4288];
        let mut dst = [42u8;128];
        for (i, n) in sizes.into_iter().enumerate() {
            assert_eq!((a.alloc)(c, i as u32, n, &mut addr[i]), OK);
        }
        let mut rc = OK;
        for (i,n) in sizes.into_iter().enumerate() {
            rc = (a.upload)(c,i as u32,src.as_ptr().cast(), n + if i < 5 {128} else {0});
            if rc != OK { break; }
        }
        src.fill(0);
        if fault <= 2 { assert_eq!(unsafe { *(f.saved as *const u8) },9); }
        if rc == OK { rc = (a.wait)(c); }
        if rc == OK { rc = (a.launch)(c,0,addr[0],addr[1],addr[2]); }
        if rc == OK { rc = (a.launch)(c,1,addr[2],addr[3],addr[4]); }
        if rc == OK { rc = (a.wait)(c); }
        if rc == OK { rc = (a.download)(c,4,64,dst.as_mut_ptr().cast(),128); }
        assert_eq!(rc,BACKEND);
        if fault == 8 {
            assert_ne!(f.saved,dst.as_ptr() as usize);
            unsafe { *(f.saved as *mut u8) = 77; }
            assert_eq!(dst[0],42);
        }
        assert_eq!((a.query)(c,&mut state),OK);
        assert_eq!((state.channel,state.accepted,state.ambiguous),(channel,accepted,ambiguous),"fault {fault}");
        let primary = state.primary;
        assert_ne!(primary,0);
        assert_eq!((a.launch)(c,0,addr[0],addr[1],addr[2]),FAILED);
        if channel != IDLE {
            assert_eq!((a.close)(&mut c,&mut state), BUSY);
            f.bad_identity=true;
            assert_eq!((a.drain)(c),BACKEND);
            f.bad_identity=false;
            f.blocked=true;
            assert_eq!((a.drain)(c),BACKEND);
            assert_eq!(f.frees,0);
            f.blocked=false;
            f.fault=0;
            assert_eq!((a.drain)(c),OK);
        }
        assert_eq!((a.close)(&mut c,&mut state), OK);
        assert_eq!((state.primary,state.consumed,f.frees,f.destroys),(primary,1,7,1));
        assert!(c.is_null());
    }
}

#[test]
fn generic_ranges_refs_cross_owner_generation_and_threads() {
    let a = &BUFFER_API;
    let (mut f,mut g) = (Mock::default(),Mock::default());
    let mut c = open(&mut f,a.open);
    let mut other = open(&mut g,a.open);
    let mut s = State::default();
    let mut id = 0;
    let mut addr = 0;
    assert_eq!((a.alloc)(c,16,&mut id),OK);
    assert_eq!((a.view)(c,id,u64::MAX,2,&mut addr),INVALID);
    assert_eq!((a.view)(c,id,8,9,&mut addr),INVALID);
    assert_eq!((a.view)(c,id,8,8,&mut addr),OK);
    assert_eq!(addr,8200);
    assert_eq!((a.retain)(other,id),INVALID);
    let token = c as usize;
    assert_eq!(std::thread::spawn(move || (BUFFER_API.retain)(token as Ctx,id)).join().unwrap(),OWNER);
    assert_eq!((a.retain)(c,id),OK);
    let mut copy = id;
    assert_eq!((a.release)(c,&mut copy),OK);
    assert_eq!((copy,f.frees),(0,0));
    let data = [1u8,2,3,4];
    let mut dst = [0u8;4];
    assert_eq!((a.upload)(c,id,3,data.as_ptr().cast(),4),OK);
    assert_eq!((a.download)(c,id,3,dst.as_mut_ptr().cast(),4),OK);
    assert_eq!(data,dst);
    f.bad_identity=true;
    assert_eq!((a.release)(c,&mut id),BACKEND);
    assert_ne!(id,0);
    assert_eq!((a.close)(&mut c,&mut s),BACKEND);
    assert_eq!(f.frees,0);
    f.bad_identity=false;
    assert_eq!((a.close)(&mut c,&mut s),OK);
    assert_eq!((a.query)(token as Ctx,&mut s),OWNER);
    assert_eq!((a.close)(&mut other,&mut s),OK);
}

#[test]
fn overlapping_allocations_and_partial_open_never_double_free() {
    for fault in [9,10] {
        let mut f = Mock { fault,..Mock::default() };
        let a = &BUFFER_API;
        let mut c = open(&mut f,a.open);
        let mut s = State::default();
        let mut id = 0;
        assert_eq!((a.alloc)(c,16,&mut id),OK);
        if fault == 9 { assert_eq!((a.alloc)(c,16,&mut id),OK); }
        assert_eq!((a.alloc)(c,16,&mut id),BACKEND);
        assert_eq!((a.close)(&mut c,&mut s),OK);
        assert_eq!(f.frees,if fault==9 {2} else {1});
    }
}
#[test]
fn failed_free_consumes_reference_exactly_once() {
    let mut f = Mock {fault:11,..Mock::default()};
    let a = &BUFFER_API;
    let mut c = open(&mut f,a.open);
    let mut id = 0;
    let mut s = State::default();
    assert_eq!((a.alloc)(c,16,&mut id),OK);
    let stale = id;
    assert_eq!((a.release)(c,&mut id),RELEASE);
    assert_eq!(id,0);
    assert_eq!((a.release)(c,&mut id),INVALID);
    assert_eq!((a.retain)(c,stale),FAILED);
    assert_eq!((a.close)(&mut c,&mut s),RELEASE);
    assert_eq!((s.release_error,f.frees),(-110,1));
}

#[cfg(feature = "code_audit")]
#[test]
fn interleaved_code_upload_pins_staging_and_allows_only_prelaunch_full_read() {
    let mut f = Mock::default();
    let a = &Q_API;
    let mut c = open(&mut f,a.open);
    let mut s = State::default();
    let mut ids = [0;7];
    let src = [31u8;4288];
    let mut out = [0u8;64];
    for i in [5,6,0,1,2,3,4] {
        let len = if i<5 { GRAPH_SIZES[i] } else {64};
        assert_eq!((a.alloc)(c,i as u32,len,&mut ids[i]),OK);
        if i>=5 { assert_eq!((a.upload)(c,i as u32,src.as_ptr().cast(),len),OK); }
    }
    assert_eq!((a.download)(c,5,0,out.as_mut_ptr().cast(),64),INVALID);
    assert_eq!((a.close)(&mut c,&mut s),BUSY);
    assert_eq!((s.channel,s.accepted,s.allocated_mask),(UPLOAD,2,127));
    assert_eq!(unsafe { *(f.saved as *const u8) },31);
    for (i,n) in GRAPH_SIZES.into_iter().enumerate() {
        assert_eq!((a.upload)(c,i as u32,src.as_ptr().cast(),n+128),OK);
    }
    assert_eq!((a.wait)(c),OK);
    assert_eq!((a.download)(c,5,1,out.as_mut_ptr().cast(),63),INVALID);
    assert_eq!((a.download)(c,6,0,out.as_mut_ptr().cast(),63),INVALID);
    for i in [5,6] { assert_eq!((a.download)(c,i,0,out.as_mut_ptr().cast(),64),OK); }
    assert_eq!((a.launch)(c,0,ids[0],ids[1],ids[2]),OK);
    assert_eq!((a.launch)(c,1,ids[2],ids[3],ids[4]),OK);
    assert_eq!((a.wait)(c),OK);
    assert_eq!((a.download)(c,5,0,out.as_mut_ptr().cast(),64),INVALID);
    assert_eq!((a.close)(&mut c,&mut s),OK);
    assert_eq!((f.frees,f.waits),(7,2));
}

#[cfg(feature = "dispatch")]
#[test]
fn single_dispatch_uses_the_same_owner_across_partial_failure() {
    for fault in [0,3,4,7] {
        let mut f = Mock::default();
        let a = &BUFFER_API;
        let mut c = open(&mut f,a.open);
        let mut s = State::default();
        let mut ids = [0;4];
        for id in &mut ids { assert_eq!((a.alloc)(c,16,id),OK); }
        let [x,w,y,code] = ids;
        let bytes = [2u8;16];
        assert_eq!(dispatch::run(c,x,w,y,code),INVALID);
        for id in [w,code] {
            assert_eq!((a.upload)(c,id,0,bytes.as_ptr().cast(),16),OK);
        }
        let mut descriptor = dispatch::Descriptor { lengths:[16;4],code_address:8192 };
        assert_eq!(dispatch::bind(c,x,w,y,code,&descriptor),INVALID);
        descriptor.code_address = 4*8192;
        descriptor.lengths[2] = 17;
        assert_eq!(dispatch::bind(c,x,w,y,code,&descriptor),INVALID);
        descriptor.lengths[2] = 16;
        assert_eq!(dispatch::bind(c,x,w,y,code,&descriptor),OK);
        assert_eq!((a.upload)(c,code,0,bytes.as_ptr().cast(),16),INVALID);
        assert_eq!((a.upload)(c,x,0,bytes.as_ptr().cast(),15),OK);
        assert_eq!(dispatch::run(c,x,w,y,code),INVALID);
        assert_eq!(f.launches,0);
        assert_eq!((a.upload)(c,x,0,bytes.as_ptr().cast(),16),OK);
        assert_eq!(dispatch::run(c,x,w,w,code),INVALID);
        assert_eq!(dispatch::run(c,x,w,y,0),INVALID);
        f.fault = fault;
        let rc = dispatch::run(c,x,w,y,code);
        assert_eq!(rc,if fault==0 {OK} else {BACKEND});
        if fault==0 {
            assert_eq!((f.waits,f.launches),(5,1));
        } else {
            assert_eq!(dispatch::run(c,x,w,y,code),FAILED);
            if fault!=3 {
                assert_eq!((a.close)(&mut c,&mut s),BUSY);
                assert_eq!((a.release)(c,&mut ids[3]),BUSY);
                assert_eq!((s.channel,s.accepted,s.ambiguous),(STREAM,(fault==7) as u32,(fault==4) as u32));
                assert_eq!(f.frees,0);
                f.fault=0;
                assert_eq!((a.drain)(c),OK);
            }
        }
        assert_eq!((a.close)(&mut c,&mut s),OK);
        assert_eq!((f.frees,f.destroys),(4,1));
    }
}
