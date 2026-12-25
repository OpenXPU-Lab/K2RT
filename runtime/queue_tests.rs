use super::*;
use crate::queue::{submit,wait as finish,Command,Ticket};

#[test]
fn immutable_graph_profile_cannot_mix_legacy_and_queued_work() {
    let mut f = Mock::default();
    let api = &Q_API;
    let mut c = open(&mut f,api.open);
    let mut cmd = Command {owner:c,kind:1,reserved:0,operands:[0;5]};
    let mut ticket = Ticket::default();
    let mut addr = 0;
    let wrong_y = if GRAPH_SIZES[4] == 128 { 1024 } else { 128 };
    assert_eq!((api.alloc)(c,4,wrong_y,&mut addr),INVALID);
    for i in [5,6,0,1,2,3,4] {
        let n = if i<5 {GRAPH_SIZES[i]} else {512};
        assert_eq!((api.alloc)(c,i as u32,n,&mut addr),OK);
        if i<5 {cmd.operands[i]=addr;}
        let bytes = n + if i<5 {128} else {0};
        assert_eq!((api.upload)(c,i as u32,[0u8;4288].as_ptr().cast(),bytes),OK);
    }
    assert_eq!(submit(c,&cmd,1,&mut ticket),BUSY);
    assert_eq!((api.wait)(c),OK);
    let mut bad=cmd;
    bad.operands[4]+=64;
    assert_eq!(submit(c,[cmd,bad].as_ptr(),2,&mut ticket),INVALID);
    assert_eq!(f.launches,0);
    assert_eq!(submit(c,[cmd;2].as_ptr(),2,&mut ticket),OK);
    assert_eq!((api.wait)(c),BUSY);
    let [x,w,t,v,y] = cmd.operands;
    assert_eq!((api.launch)(c,0,x,w,t),BUSY);
    assert_eq!(finish(c,&ticket),OK);
    assert_eq!((f.waits,f.launches),(2,4));
    assert_eq!((api.launch)(c,0,x,w,t),OK);
    assert_eq!(submit(c,&cmd,1,&mut ticket),BUSY);
    assert_eq!((api.launch)(c,1,t,v,y),OK);
    assert_eq!((api.wait)(c),OK);
    assert_eq!(close(&mut c,&mut State::default()),OK);
}

fn registered(f: &mut Mock) -> (Ctx,Command) {
    let api = &BUFFER_API;
    let c = open(f,api.open);
    let mut operands = [0;5];
    for id in &mut operands[..4] {
        assert_eq!((api.alloc)(c,16,id),OK);
    }
    let [x,w,y,code,_] = operands;
    for id in [x,w,code] {
        assert_eq!((api.upload)(c,id,0,[5u8;16].as_ptr().cast(),16),OK);
    }
    let descriptor = dispatch::Descriptor { lengths:[16;4],code_address:4*8192 };
    assert_eq!(dispatch::bind(c,x,w,y,code,&descriptor),OK);
    (c,Command { owner:c, kind:2,reserved:0,operands })
}

#[test]
fn queue_prechecks_then_pins_and_waits_only_the_last_tail() {
    let (mut a,mut b) = (Mock::default(),Mock::default());
    let (mut c,cmd) = registered(&mut a);
    let (mut other,foreign) = registered(&mut b);
    let mut ticket = Ticket::default();
    let mut state = State::default();
    let mut id = cmd.operands[0];
    let mut address = 0;
    let mut stale = cmd;
    stale.operands[3] = foreign.operands[3];
    for bad in [foreign,stale,Command{reserved:1,..cmd},Command{kind:1,..cmd}] {
        assert_eq!(submit(c,[cmd,bad].as_ptr(),2,&mut ticket),INVALID);
    }
    assert_eq!(submit(c,&cmd,0,&mut ticket),INVALID);
    assert_eq!(submit(c,&cmd,129,&mut ticket),INVALID);
    assert_eq!(submit(c,std::ptr::null(),1,&mut ticket),INVALID);
    assert_eq!(submit(c,&cmd,1,null_mut()),INVALID);
    assert_eq!(a.launches,0);
    assert_eq!(submit(c,[cmd;2].as_ptr(),2,&mut ticket),OK);
    let first = ticket;
    assert_eq!(submit(c,&cmd,1,&mut ticket),OK);
    assert_eq!((first.serial,ticket.through,a.launches,a.waits),(ticket.serial,3,3,3));
    assert_eq!(submit(c,[cmd;126].as_ptr(),126,&mut ticket),INVALID);
    assert_eq!(finish(c,&first),INVALID);
    for wrong in [Ticket{generation:45,..ticket}, Ticket{stream:73,..ticket},
                  Ticket{pd:2,..ticket},Ticket{serial:0,..ticket},Ticket{owner_token:0,..ticket}] {
        assert_eq!(finish(c,&wrong),INVALID);
    }
    let mut peer = Ticket::default();
    assert_eq!(submit(other,[foreign;3].as_ptr(),3,&mut peer),OK);
    assert_eq!(finish(other,&ticket),INVALID);
    let token = c as usize;
    assert_eq!(std::thread::spawn(move || finish(token as Ctx,&ticket)).join().unwrap(),OWNER);
    assert_eq!((BUFFER_API.view)(c,id,0,1,&mut address),BUSY);
    assert_eq!((BUFFER_API.release)(c,&mut id),BUSY);
    assert_eq!((BUFFER_API.upload)(c,id,0,[1u8;16].as_ptr().cast(),16),INVALID);
    assert_eq!(close(&mut c,&mut state),BUSY);
    assert_eq!((a.frees,a.waits),(0,3));
    assert_eq!(finish(c,&ticket),OK);
    assert_eq!(finish(c,&ticket),INVALID);
    assert_eq!(submit(c,[cmd;128].as_ptr(),128,&mut ticket),OK);
    assert_ne!(ticket.serial,first.serial);
    assert_eq!(finish(c,&ticket),OK);
    assert_eq!((a.launches,a.waits),(131,5));
    assert_eq!(finish(other,&peer),OK);
    assert_eq!(close(&mut c,&mut state),OK);
    assert_eq!(close(&mut other,&mut state),OK);
    assert_eq!((a.frees,b.frees),(4,4));
}

#[test]
fn queue_failed_append_wait_and_wrong_device_retain_the_entire_prefix() {
    for fault in [3,4,7,12] {
        let mut f = Mock::default();
        let (mut c,cmd) = registered(&mut f);
        let mut ticket = Ticket::default();
        let mut state = State::default();
        assert_eq!(submit(c,[cmd;2].as_ptr(),2,&mut ticket),OK);
        let previous = ticket;
        f.fault = fault;
        f.bad_identity = fault == 12;
        let result = if fault == 7 { finish(c,&ticket) } else { submit(c,&cmd,1,&mut ticket) };
        assert_eq!(result,BACKEND);
        assert!(ticket == previous);
        assert_eq!(submit(c,&cmd,1,&mut ticket),FAILED);
        assert_eq!(close(&mut c,&mut state),BUSY);
        assert_eq!((state.channel,state.accepted,state.ambiguous),(STREAM,2,(fault==4) as u32));
        let primary = state.primary;
        assert_ne!(primary,0);
        f.bad_identity=true;
        assert_eq!(drain(c),BACKEND);
        f.bad_identity=false;
        f.blocked=true;
        assert_eq!(drain(c),BACKEND);
        assert_eq!((f.frees,f.destroys),(0,0));
        f.blocked=false;
        f.fault=0;
        assert_eq!(drain(c),OK);
        assert_eq!(submit(c,&cmd,1,&mut ticket),FAILED);
        assert_eq!(close(&mut c,&mut state),OK);
        assert_eq!((state.primary,state.drain_error,f.frees,f.destroys),(primary,-70,4,1));
    }
}

#[test]
fn queue_first_setup_and_first_ambiguous_launch_have_different_lifetimes() {
    for fault in [3,4] {
        let mut f = Mock::default();
        let (mut c,cmd) = registered(&mut f);
        let mut state = State::default();
        f.fault = fault;
        assert_eq!(submit(c,&cmd,1,&mut Ticket::default()),BACKEND);
        assert_eq!(query(c,&mut state),OK);
        assert_eq!((state.accepted,state.ambiguous),(0,(fault==4) as u32));
        if fault==4 {
            assert_eq!(close(&mut c,&mut state),BUSY);
            assert_eq!(drain(c),OK);
        }
        assert_eq!(close(&mut c,&mut state),OK);
        assert_eq!((f.frees,f.waits),(4,3+(fault==4) as u32));
    }
}
