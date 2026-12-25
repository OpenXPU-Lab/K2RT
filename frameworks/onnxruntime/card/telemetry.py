"""Read a single instrumented operator's snapshots in the local process."""
import ctypes as c


def layout(name,*groups):
    fields=[(key,dtype) for dtype,names in groups for key in names.split()]
    return type(name,(c.Structure,),{"_fields_":fields})


u,s,bdf=c.c_uint32,c.c_uint64,c.c_char*13
Domain=layout("Domain",(bdf,"bdf"),(c.c_uint8*3,"reserved"),(u,"pd sku"),
              (s,"generation total_bytes free_bytes largest_free gmac_s h2d_mb_s d2h_mb_s launch_ns"))
Info=layout("Info",(u,"ordinal count card_count reserved"),(s,"free_bytes shardable_bytes largest_free"),
            (Domain*2,"pds"))
Shard=layout("Shard",(u,"pd m0 n0 m n reserved"),
             (s,"x_bytes w_bytes y_bytes arena_bytes cold_h2d_bytes hot_h2d_bytes d2h_bytes compute_ns"))
Plan=layout("Plan",(u,"m n k guard_bytes axis count ordinal sku"),
            (s,"generation workspace_bytes replicated_bytes gather_bytes cold_ns resident_ns compute_ns merge_ns"),
            (Shard*2,"shards"),(bdf,"bdf"),(c.c_uint8*3,"reserved"))
Owner=layout("Owner",(u,"pd pid"),(c.c_int32,"status sdk"),
             (s,"generation stream serial launches h2d_bytes d2h_bytes capacity peak_bytes pinned_bytes "
                "backing_allocs upload_begin upload_end compute_begin compute_end download_begin download_end guard_checks"))
Receipt=layout("Receipt",(Plan,"plan"),(Owner*2,"owners"),(u,"operation output_ready max_abs_x max_abs_w"),
               (s,"sequence begin_ns dispatch_ns gather_ns end_ns"))
Snapshot=layout("Snapshot",(s,"tid budget cap closed failed"),(c.c_int64,"release"),(Info,"info"),(Receipt,"load latest"))


def unpack(value):
    if isinstance(value,c.Structure):
        return {key:unpack(getattr(value,key)) for key,_ in value._fields_ if key!="reserved"}
    if isinstance(value,c.Array):
        return [unpack(item) for item in value]
    return value.decode("ascii") if isinstance(value,bytes) else value


def snapshot(lib,lane=None):
    snap=Snapshot()
    fn=lib.k2rt_ort_card_snapshot if lane is None else lib.k2rt_ort_card_lane
    fn.argtypes=[c.POINTER(Snapshot),c.c_size_t]+([] if lane is None else [c.c_uint])
    fn.restype=c.c_int
    if fn(c.byref(snap),c.sizeof(snap),*(() if lane is None else (lane,))):
        raise ValueError("missing owner telemetry or ABI mismatch")
    result=unpack(snap)
    for item in (result["load"],result["latest"]):
        plan=item["plan"]
        del item["owners"][plan["count"]:]
        del plan["shards"][plan["count"]:]
    return result


def current(lib):
    receipt=Receipt()
    fn=lib.k2rt_ort_card_caller
    fn.argtypes=[c.POINTER(Receipt),c.c_size_t]
    fn.restype=c.c_int
    if fn(c.byref(receipt),c.sizeof(receipt)):
        raise ValueError("caller did not observe an FC")
    return receipt


def event(receipt):
    result=unpack(receipt)
    count=result["plan"]["count"]
    del result["owners"][count:]
    del result["plan"]["shards"][count:]
    return result


def growth(lib):
    state=layout("Growth",(s,"episodes trigger_ns begin_ns end_ns status"))()
    fn=lib.k2rt_ort_card_growth
    fn.argtypes=[c.POINTER(type(state)),c.c_size_t]
    fn.restype=c.c_int
    if fn(c.byref(state),c.sizeof(state)):
        raise ValueError("growth ABI")
    return unpack(state)
