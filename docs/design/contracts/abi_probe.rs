// CPU contract fixture. Function slots explicitly return unsupported.
use std::{ffi::c_void, mem::{offset_of,size_of}, ptr};
type Handle=*mut c_void;
type Status=i32;
#[repr(C)]
pub struct Request {major:u32,lo:u32,hi:u32,reserved:u32,capacity:u32}
#[repr(C)]
struct Table {major:u32,minor:u32,bytes:u32,reserved:u32,
    submit:extern "C" fn(Handle,Handle,*mut Handle)->Status,
    wait:extern "C" fn(Handle,u64)->Status,
    release:extern "C" fn(Handle),
    query:extern "C" fn(Handle,*mut u32)->Status}
extern "C" fn submit(_:Handle,_:Handle,_:*mut Handle)->Status{3}
extern "C" fn wait(_:Handle,_:u64)->Status{3}
extern "C" fn release(_:Handle){}
extern "C" fn query(_:Handle,_:*mut u32)->Status{3}
#[no_mangle]
pub unsafe extern "C" fn k2rt_get_api(req:*const Request,out:*mut c_void,written:*mut u32)->Status{
    if written.is_null(){return 1;}
    *written=0;
    if req.is_null() || out.is_null(){return 1;}
    let r=&*req;
    if r.reserved!=0 || r.lo>r.hi{return 1;}
    if r.major!=1 || r.lo>1{return 2;}
    let base=offset_of!(Table,query) as u32;
    let full=size_of::<Table>() as u32;
    let (minor,bytes)=if r.hi>=1 && r.capacity>=full {(1,full)} else if r.lo==0 && r.capacity>=base {(0,base)} else{return 2;};
    let t=Table{major:1,minor,bytes,reserved:0,submit,wait,release,query};
    ptr::copy_nonoverlapping((&t as *const Table).cast::<u8>(),out.cast::<u8>(),bytes as usize);
    *written=bytes;
    0
}

