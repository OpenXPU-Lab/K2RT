//! Host-side model for reviewing the lifetime contract, independent of a graph executor.
use std::{collections::BTreeMap, sync::Arc};
#[derive(Copy,Clone,Debug,Ord,PartialOrd,Eq,PartialEq)]
struct Key { pd:u32, epoch:u64, stream:u32, sequence:u64 }
#[derive(Debug,Copy,Clone,Eq,PartialEq)]
enum Phase { Prepared, Submitted, Unknown }
struct Record<T>{phase:Phase, _pins:Vec<Arc<T>>}
struct Ledger<T>{pd:u32,epoch:u64,sequence:u64,live:BTreeMap<Key,Record<T>>}
impl<T> Ledger<T>{
    fn new(pd:u32,epoch:u64)->Self{Self{pd,epoch,sequence:0,live:BTreeMap::new()}}
    fn prepare(&mut self,stream:u32,pins:Vec<Arc<T>>)->Option<Key>{
        self.sequence=self.sequence.checked_add(1)?;
        let key=Key{pd:self.pd,epoch:self.epoch,stream,sequence:self.sequence};
        self.live.insert(key,Record{phase:Phase::Prepared,_pins:pins});
        Some(key)
    }
    fn cancel_before_submit(&mut self,k:Key)->bool{
        if !matches!(self.live.get(&k).map(|r|r.phase),Some(Phase::Prepared)){return false;}
        self.live.remove(&k);true
    }
    // This transition precedes the first SDK call that might enqueue work.
    fn start(&mut self,k:Key)->bool{
        if let Some(r)=self.live.get_mut(&k){if r.phase==Phase::Prepared{r.phase=Phase::Submitted;return true;}}
        false
    }
    fn uncertain(&mut self,k:Key)->bool{
        if let Some(r)=self.live.get_mut(&k){if r.phase==Phase::Submitted{r.phase=Phase::Unknown;return true;}}
        false
    }
    // Internal operation; source of completion must match the PD, stream,
    // context generation and sequence. A timeout can never supply this witness.
    fn confirmed(&mut self,k:Key)->bool{
        if matches!(self.live.get(&k).map(|r|r.phase),Some(Phase::Submitted|Phase::Unknown)){
            self.live.remove(&k);return true;
        }
        false
    }
}
// A runtime must keep the ledger alive independently of clients and tickets.
// Closing with pending work must return the ledger for drain/quarantine.
fn try_close<T>(ledger:Ledger<T>)->Result<(),Ledger<T>>{
    if ledger.live.is_empty(){Ok(())}else{Err(ledger)}
}
#[test] fn unknown_after_partial_submit_retains_pins(){
    let b=Arc::new(7);let weak=Arc::downgrade(&b);let mut l=Ledger::new(1,9);
    let k=l.prepare(2,vec![b]).unwrap();
    assert!(l.start(k));assert!(l.uncertain(k));assert!(!l.cancel_before_submit(k));
    assert!(!l.confirmed(Key{stream:1,..k}));assert!(!l.confirmed(Key{epoch:10,..k}));
    assert!(!l.confirmed(Key{pd:0,..k}));
    let mut l=try_close(l).err().unwrap();assert!(weak.upgrade().is_some());
    assert!(l.confirmed(k));assert!(!l.confirmed(k));assert!(weak.upgrade().is_none());
    assert!(try_close(l).is_ok());
}
#[test] fn submission_order_and_shared_binding(){
    let b=Arc::new(7);let weak=Arc::downgrade(&b);let mut l=Ledger::new(1,9);
    let k=l.prepare(2,vec![b.clone()]).unwrap();let h=l.prepare(2,vec![b]).unwrap();
    assert!(l.start(k)&&l.start(h));assert!(l.confirmed(k));assert!(weak.upgrade().is_some());
    assert!(l.confirmed(h));assert!(weak.upgrade().is_none());
}
#[test] fn rejected_before_enqueue_and_no_sequence_wrap(){
    let mut l=Ledger::new(1,9);let k=l.prepare(2,vec![Arc::new(7)]).unwrap();
    assert!(!l.confirmed(k));assert!(l.cancel_before_submit(k));
    l.sequence=u64::MAX;assert!(l.prepare(2,vec![]).is_none());
}

