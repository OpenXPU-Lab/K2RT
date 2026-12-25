//! The ABI directory owns discovery only. All tables borrow the same
//! runtime's owners, allocations and streams.
use super::{abi::{negotiate, Ptr, Request}, INVALID, UNSUPPORTED};
use std::mem::size_of;

#[repr(C)]
struct Core {
    major: u32,
    minor: u32,
    bytes: u32,
    reserved: u32,
    capabilities: u64,
    query: unsafe extern "C" fn(u32, *const Request, Ptr, *mut u32) -> i32,
}

// Keep legacy exports and discovery in the same list. No second set of
// implementations or separate capability flags to get out of sync.
macro_rules! directory {
    ($( $(#[$attr:meta])* $bit:literal $symbol:ident => $entry:path; )+) => {
        const CAPS: u64 = {
            let mut bits = 0u64;
            $( $(#[$attr])* { bits |= 1 << $bit; } )+
            bits
        };

        unsafe extern "C" fn query(
            table: u32, req: *const Request, out: Ptr, written: *mut u32,
        ) -> i32 {
            if written.is_null() { return INVALID; }
            unsafe { written.write(0); }
            if req.is_null() || out.is_null() || !table.is_power_of_two() {
                return INVALID;
            }
            match table.trailing_zeros() {
                $( $(#[$attr])* $bit => unsafe { $entry(req, out, written) }, )+
                _ => UNSUPPORTED,
            }
        }

        $(
            $(#[$attr])*
            #[no_mangle]
            pub unsafe extern "C" fn $symbol(
                req: *const Request, out: Ptr, written: *mut u32,
            ) -> i32 {
                unsafe { query(1 << $bit, req, out, written) }
            }
        )+
    };
}

directory! {
    0 k2rt_buffer_get_api => crate::abi::bind_buffer_table;
    1 k2rt_pool_get_api => crate::pool::bind_pool_table;
    2 k2rt_pool_compute_get_api => crate::pool::compute::bind_pool_compute_table;
    3 k2rt_pool_batch_get_api => crate::pool::compute::batch::bind_pool_batch_table;
    4 k2rt_tensor_pool_get_api => crate::pool::resident::bind_tensor_pool_table;
    5 k2rt_tensor_copy_get_api => crate::pool::resident::bind_tensor_copy_table;
    6 k2rt_exchange_get_api => crate::exchange::bind_exchange_table;
    7 k2rt_card_plan_get_api => crate::card::bind_card_plan_table;
    #[cfg(feature = "dispatch")]
    8 k2rt_dispatch_get_api => crate::dispatch::bind_dispatch_table;
    #[cfg(feature = "dispatch")]
    9 k2rt_queue_get_api => crate::queue::bind_queue_table;
    10 k2rt_q_get_api => crate::abi::bind_q_table;
}

/// # Safety
/// See include/k2rt_core.h for the size, lifetime and disjointness contract.
#[no_mangle]
pub unsafe extern "C" fn k2rt_core_get_api(
    req: *const Request, out: Ptr, written: *mut u32,
) -> i32 {
    negotiate(req, out, written, &Core {
        major: 1, minor: 0, bytes: size_of::<Core>() as u32, reserved: 0,
        capabilities: CAPS, query,
    })
}
