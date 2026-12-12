//! Standalone CPU contract fixture. No SDK, device, or production FFI.
//! rustc --edition=2021 --test -D warnings ownership.rs -o ownership-test
//! ./ownership-test --test-threads=1 --nocapture
#![cfg(test)]
use std::cell::Cell;
use std::rc::Rc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel { Upload, Stream(u32), Download }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Key { pd: u32, generation: u64, channel: Channel, serial: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    Upload, UploadWait, FirstArg, FirstLaunch, SecondArg, SecondLaunch, Wait, Download,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Failure { at: Fault, sdk: i32 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pending {
    key: Key,
    accepted: u8,   // Successfully returned asynchronous kernel calls.
    ambiguous: bool, // An additional call might have been accepted.
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decision { CanConsume, Keep(Pending), Consumed }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Close {
    Busy(Pending),
    Consumed { primary: Option<Failure>, release_error: Option<(usize,i32)> },
    AlreadyConsumed,
}

// Non-cloneable ownership tokens. The observer sees Drop counts, never tokens.
// Data 0..4 includes the shared intermediate at index 2. There is only one
// token for it despite being referenced by both recorded commands.
const GRAPH: usize = 5;
const STREAM: usize = 6;
const INPUT_STAGING: usize = 7;
const OUTPUT_STAGING: usize = 8;
const CODE1: usize = 9;
const CODE2: usize = 10;
const FUNC1: usize = 11;
const FUNC2: usize = 12;
const N: usize = 13;
type Observer = Rc<[Cell<u8>;N]>;
struct Pin { id: usize, drops: Observer }
impl Drop for Pin {
    fn drop(&mut self) {
        let n = &self.drops[self.id];
        assert_eq!(n.replace(1),0,"double disposal");
    }
}

// The supervisor outlives clients. It owns every pin, including uncertain
// release records, until the simulated matching terminal witness arrives.
// A caller only receives copyable metadata. No ticket owns an SDK allocation.
struct Supervisor {
    pd: u32,
    generation: u64,
    serial: u64,
    state: Decision,
    primary: Option<Failure>,
    pins: [Option<Pin>;N],
    release_calls: [u8;N],
    retired: bool,
}
impl Supervisor {
    fn new() -> (Self, Observer) {
        let drops: Observer=Rc::new(std::array::from_fn(|_|Cell::new(0)));
        let pins=std::array::from_fn(|id|Some(Pin{id,drops:drops.clone()}));
        (Self { pd:1,generation:42,serial:0,state:Decision::CanConsume,primary:None,
                pins,release_calls:[0;N],retired:false },drops)
    }
    fn begin(&mut self, ch: Channel) -> Pending {
        assert_eq!(self.state, Decision::CanConsume);
        self.serial=self.serial.checked_add(1).expect("no token reuse");
        let p=Pending { key:Key{pd:self.pd,generation:self.generation,channel:ch,serial:self.serial},
                        accepted:0, ambiguous:true };
        self.state=Decision::Keep(p); // Happens before calling a possibly-queuing SDK API.
        p
    }
    fn fail(&mut self, at: Fault, sdk: i32) -> Result<(),Failure> {
        let f=Failure{at,sdk};
        self.primary=Some(f);
        Err(f)
    }
    fn confirm(&mut self, key: Key) -> bool {
        if !matches!(self.state,Decision::Keep(p) if p.key==key) { return false; }
        self.state=Decision::CanConsume;
        true
    }
    // Both adapters consult this one state. No adapter-local pending bit.
    fn disposition(&self) -> Decision { self.state }

    fn run(&mut self, fault: Option<Fault>) -> Result<(),Failure> {
        assert!(self.primary.is_none() && self.state==Decision::CanConsume);
        let upload=self.begin(Channel::Upload);
        if fault==Some(Fault::Upload) { return self.fail(Fault::Upload,-11); }
        self.state=Decision::Keep(Pending{ambiguous:false,..upload});
        if fault==Some(Fault::UploadWait) { return self.fail(Fault::UploadWait,-12); }
        assert!(self.confirm(upload.key));

        // Parameter setup copies bytes. It does not itself enqueue a kernel.
        if fault==Some(Fault::FirstArg) { return self.fail(Fault::FirstArg,-21); }
        let mut p=self.begin(Channel::Stream(7));
        if fault==Some(Fault::FirstLaunch) { return self.fail(Fault::FirstLaunch,-22); }
        p.accepted=1; p.ambiguous=false; self.state=Decision::Keep(p);
        if fault==Some(Fault::SecondArg) { return self.fail(Fault::SecondArg,-31); }
        p.ambiguous=true; self.state=Decision::Keep(p);
        if fault==Some(Fault::SecondLaunch) { return self.fail(Fault::SecondLaunch,-32); }
        p.accepted=2; p.ambiguous=false; self.state=Decision::Keep(p);
        if fault==Some(Fault::Wait) { return self.fail(Fault::Wait,-41); }
        assert!(self.confirm(p.key));

        let copy=self.begin(Channel::Download);
        if fault==Some(Fault::Download) { return self.fail(Fault::Download,-51); }
        assert!(self.confirm(copy.key));
        Ok(())
    }

    fn close(&mut self, fail_free: Option<usize>) -> Close {
        match self.disposition() {
            Decision::Keep(p)=>return Close::Busy(p),
            Decision::Consumed=>return Close::AlreadyConsumed,
            Decision::CanConsume=>{}
        }
        self.state=Decision::Consumed;
        let mut release_error=None;
        // A wrapper can be consumed while a device release is uncertain.
        // Retain that token, never retry via the consumed wrapper.
        for id in [GRAPH,4,3,2,1,0,STREAM,INPUT_STAGING,OUTPUT_STAGING] {
            self.release_calls[id]+=1;
            if fail_free==Some(id) {
                release_error=Some((id,-61));
            } else {
                drop(self.pins[id].take().expect("unique release"));
            }
        }
        // The two function handles and associated code live in a fixed,
        // generation-bound image table. No undocumented free/delete is modeled.
        Close::Consumed{primary:self.primary,release_error}
    }
    // This is an external proof of generation shutdown and DMA quiescence,
    // not a timeout, a new generation number, or a second xpu_free attempt.
    fn terminal_witness(&mut self,pd:u32,generation:u64) -> bool {
        if self.state!=Decision::Consumed || self.retired ||
            (pd,generation)!=(self.pd,self.generation) { return false; }
        self.retired=true;
        for pin in &mut self.pins { drop(pin.take()); }
        true
    }
}
impl Drop for Supervisor {
    fn drop(&mut self) {
        // Model a fail-stop process boundary if the supervisor is lost.
        // A forgotten pin must never execute a release during unwinding.
        if !self.retired {
            for pin in &mut self.pins { if let Some(p)=pin.take() { std::mem::forget(p); } }
        }
    }
}
fn untouched(d:&Observer) { assert!(d.iter().all(|v|v.get()==0)); }
fn finish(s:&mut Supervisor,d:&Observer) {
    for id in [CODE1,CODE2,FUNC1,FUNC2] {
        assert_eq!(s.release_calls[id],0);
        assert_eq!(d[id].get(),0);
    }
    assert!(!s.terminal_witness(0,42));
    assert!(!s.terminal_witness(1,43));
    assert!(s.terminal_witness(1,42));
    assert!(!s.terminal_witness(1,42));
    assert!(d.iter().all(|v|v.get()==1));
}

#[test]
fn old_split_is_detected_and_first_argument_failure_is_reclaimable() {
    // Reproduce the two old predicates on the identical pre-enqueue error.
    let hal_unknown=true; // set on entering HAL queue_execute
    let shim_pending=false; // first argument setter failed before launch_async
    let old_hal_can_close=!hal_unknown;
    let old_shim_can_close=!shim_pending;
    assert_ne!(old_hal_can_close,old_shim_can_close,"negative control lost sensitivity");
    println!("old split reproduced: HAL close={} shim close={}",old_hal_can_close,old_shim_can_close);
    let (mut s,d)=Supervisor::new();
    let error=s.run(Some(Fault::FirstArg)).unwrap_err();
    assert_eq!(s.disposition(),Decision::CanConsume);
    assert_eq!(s.close(None),Close::Consumed{primary:Some(error),release_error:None});
    assert_eq!(s.close(None),Close::AlreadyConsumed);
    assert!(d[..CODE1].iter().all(|v|v.get()==1));
    finish(&mut s,&d);
}

fn uncertain(at: Fault, ch:Channel, accepted:u8, ambiguous:bool) {
    let (mut s,d)=Supervisor::new();
    let error=s.run(Some(at)).unwrap_err();
    let Decision::Keep(p)=s.disposition() else { panic!("lost owner") };
    assert_eq!((p.key.channel,p.accepted,p.ambiguous),(ch,accepted,ambiguous));
    assert_eq!(s.close(None),Close::Busy(p));
    assert_eq!(s.close(Some(2)),Close::Busy(p));
    assert!(s.release_calls.iter().all(|&n|n==0));
    assert!(!s.terminal_witness(1,42));
    for wrong in [Key{pd:0,..p.key},Key{generation:43,..p.key},
                  Key{channel:Channel::Stream(4),..p.key},Key{serial:0,..p.key}] {
        assert!(!s.confirm(wrong));
    }
    untouched(&d);
    assert!(s.pins[INPUT_STAGING].is_some() && s.pins[OUTPUT_STAGING].is_some());
    assert!(s.confirm(p.key));
    assert!(!s.confirm(p.key));
    assert_eq!(s.close(None),Close::Consumed{primary:Some(error),release_error:None});
    finish(&mut s,&d);
}
#[test] fn first_launch_ambiguous() { uncertain(Fault::FirstLaunch,Channel::Stream(7),0,true); }
#[test] fn second_setup_preserves_first() { uncertain(Fault::SecondArg,Channel::Stream(7),1,false); }
#[test] fn second_launch_ambiguous() { uncertain(Fault::SecondLaunch,Channel::Stream(7),1,true); }
#[test] fn wait_failure_keeps_two() { uncertain(Fault::Wait,Channel::Stream(7),2,false); }
#[test] fn upload_failure_keeps_host_bytes() { uncertain(Fault::Upload,Channel::Upload,0,true); }
#[test] fn upload_wait_failure_keeps_host_bytes() { uncertain(Fault::UploadWait,Channel::Upload,0,false); }
#[test] fn download_failure_keeps_host_destination() { uncertain(Fault::Download,Channel::Download,0,true); }
#[test]
fn consumed_with_release_error_preserves_both_causes() {
    let (mut s,d)=Supervisor::new();
    let first=s.run(Some(Fault::FirstArg)).unwrap_err();
    assert_eq!(s.close(Some(2)),Close::Consumed{primary:Some(first),release_error:Some((2,-61))});
    assert_eq!(s.close(None),Close::AlreadyConsumed);
    assert_eq!(d[GRAPH].get(),1);
    assert_eq!(d[2].get(),0);
    assert_eq!(s.release_calls[2],1);
    assert!(s.pins[2].is_some());
    finish(&mut s,&d);
    assert_eq!(s.release_calls[2],1);
}
#[test]
fn success_releases_shared_intermediate_once() {
    let (mut s,d)=Supervisor::new();
    s.run(None).unwrap();
    assert_eq!(s.close(None),Close::Consumed{primary:None,release_error:None});
    assert_eq!(s.release_calls[2],1);
    finish(&mut s,&d);
}
#[test]
fn lost_supervisor_does_not_issue_implicit_releases() {
    let (mut s,d)=Supervisor::new();
    s.run(Some(Fault::SecondArg)).unwrap_err();
    drop(s);
    untouched(&d);
}
