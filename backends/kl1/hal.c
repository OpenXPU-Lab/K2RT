// Private, fixed-graph IREE 3.12 HAL backend. Only the embedded VMFB is accepted.
// All SDK resources and HAL refs are thread-confined to the runner owner.
#include "internal.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/module.h"
#include "iree/vm/bytecode/module.h"
#include "iree/async/frontier_tracker.h"
#include "graph.inc"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define OK() iree_ok_status()
#define TRY(expr) IREE_RETURN_IF_ERROR(expr)
#define NEED(expr) do { if (!(expr)) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "KL1 check failed: " #expr); } while (0)
#define HOST iree_allocator_system()
static const uint64_t lengths[5] = {64,4160,KL1_T_BYTES,2048,KL1_Y_BYTES};
typedef struct Device Device;
typedef struct {
  iree_hal_resource_t res;
  Device *dev;
  unsigned next;
} Alloc;
typedef struct {
  iree_hal_buffer_t base;
  Device *dev;
  uint32_t slot;
  uint64_t addr;
} Buffer;
typedef struct {
  iree_hal_resource_t res;
  unsigned stage;
} Executable;
typedef struct {
  iree_hal_command_buffer_t base;
  Device *dev;
  unsigned state; // 0 new, 1 recording, 2 first, 3 RAW barrier, 4 second, 5 ready.
  struct {
    Executable *exec;
    Buffer *binding[3];
  } cmd[2];
} Commands;
struct Device {
  iree_hal_resource_t res;
  iree_hal_allocator_t *allocator;
  iree_hal_device_topology_info_t topology;
  int error;
  kl1_graph *bindings;
  unsigned alloc_count, free_count, loads, records, barriers;
  uint64_t submits, launches, waits;
};
typedef struct {
  pthread_t owner;
  Device *dev;
  iree_vm_instance_t *instance;
  iree_async_frontier_tracker_t *tracker;
  iree_hal_device_group_t *group;
  iree_vm_module_t *modules[2];
  iree_vm_context_t *vm;
  iree_vm_list_t *inputs, *commands;
  iree_vm_function_t submit;
} Graph;

static void buffer_destroy(iree_hal_buffer_t *b) {
  Buffer *buf=(Buffer*)b;
  // Release only the borrowed view. The Rust context owns physical memory.
  ++buf->dev->free_count;
  free(buf);
}
static const iree_hal_buffer_vtable_t buffer_vt={
  .recycle=iree_hal_buffer_recycle,.destroy=buffer_destroy
};
static iree_hal_buffer_compatibility_t compatible(iree_hal_allocator_t *a,
    iree_hal_buffer_params_t *p, iree_device_size_t *size) {
  if (!*size || (p->type & IREE_HAL_MEMORY_TYPE_HOST_VISIBLE)) return 0;
  return IREE_HAL_BUFFER_COMPATIBILITY_ALLOCATABLE |
         IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_DISPATCH;
}
static iree_status_t allocate(iree_hal_allocator_t *base,
    const iree_hal_buffer_params_t *p,iree_device_size_t size,iree_hal_buffer_t **out) {
  Alloc *a=(Alloc*)base;
  NEED(a->next<5 && size==lengths[a->next] && p->queue_affinity==1);
  NEED(p->type==IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL && p->usage==IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE);
  Buffer *b=calloc(1,sizeof(*b)); NEED(b);
  b->dev=a->dev; b->slot=a->next;
  kl1_graph *g=a->dev->bindings;
  int rc=g->api.alloc(g->owner,b->slot,size,&b->addr);
  if(rc) {free(b); a->dev->error=rc; return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,"owner allocation %d",rc);}
  ++a->next; ++a->dev->alloc_count;
  iree_hal_buffer_placement_t place={.device=(iree_hal_device_t*)a->dev,.queue_affinity=1};
  iree_hal_buffer_initialize(place,&b->base,size,0,size,p->type,p->access,p->usage,&buffer_vt,&b->base);
  *out=&b->base;
  return OK();
}
static void allocator_destroy(iree_hal_allocator_t *a) {free(a);}
static iree_allocator_t alloc_host(const iree_hal_allocator_t *a) {return HOST;}
static const iree_hal_allocator_vtable_t alloc_vt={
  .destroy=allocator_destroy,.host_allocator=alloc_host,
  .query_buffer_compatibility=compatible,.allocate_buffer=allocate
};

typedef struct { iree_hal_resource_t res; Device *dev; } Cache;
static void exe_destroy(iree_hal_executable_t *e) {free(e);}
static iree_host_size_t function_count(iree_hal_executable_t *e) {return 1;}
static const iree_hal_executable_vtable_t exe_vt={
  .destroy=exe_destroy,.function_count=function_count
};
static int stage_id(iree_string_view_t format) {
#ifdef K2RT_ROWS16
  if (iree_string_view_equal(format,iree_make_cstring_view("kl1-pd1-rows16-q1-v1"))) return 0;
  if (iree_string_view_equal(format,iree_make_cstring_view("kl1-pd1-rows16-q2-v1"))) return 1;
#else
  if (iree_string_view_equal(format,iree_make_cstring_view("kl1-pd1-q1-v1"))) return 0;
  if (iree_string_view_equal(format,iree_make_cstring_view("kl1-pd1-q2-v1"))) return 1;
#endif
  return -1;
}
static bool can_prepare(iree_hal_executable_cache_t *cache,
    iree_hal_executable_caching_mode_t mode,iree_string_view_t format) {
  return stage_id(format)>=0;
}
static iree_status_t prepare(iree_hal_executable_cache_t *cache,
    const iree_hal_executable_params_t *p,iree_hal_executable_t **out) {
  int stage=stage_id(p->executable_format);
  NEED(stage>=0 && p->queue_affinity==1 && !p->constant_count);
  // Only bind the exact images subsequently uploaded by the Rust owner.
  const uint8_t *data=NULL; uint64_t n=0;
  NEED(!kl1_image(stage,&data,&n) && n && data && p->executable_data.data_length==n);
  NEED(!memcmp(p->executable_data.data,data,n));
  Executable *e=calloc(1,sizeof(*e)); NEED(e);
  iree_hal_resource_initialize(&exe_vt,&e->res);
  e->stage=stage; ++((Cache*)cache)->dev->loads;
  *out=(iree_hal_executable_t*)e; return OK();
}
static void cache_destroy(iree_hal_executable_cache_t *c) {free(c);}
static const iree_hal_executable_cache_vtable_t cache_vt={
  .destroy=cache_destroy,.can_prepare_format=can_prepare,.prepare_executable=prepare
};
static iree_status_t make_cache(iree_hal_device_t *dev,iree_string_view_t id,
    iree_hal_executable_cache_t **out) {
  Cache *c=calloc(1,sizeof(*c)); NEED(c);
  c->dev=(Device*)dev; iree_hal_resource_initialize(&cache_vt,&c->res);
  *out=(iree_hal_executable_cache_t*)c; return OK();
}

static void commands_destroy(iree_hal_command_buffer_t *base) {
  Commands *c=(Commands*)base;
  for(unsigned s=0;s<2;s++) {
    iree_hal_executable_release((iree_hal_executable_t*)c->cmd[s].exec);
    for(unsigned i=0;i<3;i++) iree_hal_buffer_release((iree_hal_buffer_t*)c->cmd[s].binding[i]);
  }
  free(c);
}
static iree_status_t begin(iree_hal_command_buffer_t *base) {
  Commands *c=(Commands*)base; NEED(!c->state); c->state=1; return OK();
}
static iree_status_t end(iree_hal_command_buffer_t *base) {
  Commands *c=(Commands*)base;
  NEED(c->state==4 && c->cmd[0].binding[2]==c->cmd[1].binding[0]);
  c->state=5; return OK();
}
static iree_status_t barrier(iree_hal_command_buffer_t *base,
    iree_hal_execution_stage_t src,iree_hal_execution_stage_t dst,iree_hal_execution_barrier_flags_t flags,
    iree_host_size_t nm,const iree_hal_memory_barrier_t *m,
    iree_host_size_t nb,const iree_hal_buffer_barrier_t *b) {
  Commands *c=(Commands*)base;
  NEED(c->state==2 && src==IREE_HAL_EXECUTION_STAGE_DISPATCH && dst==src);
  NEED(!flags && nm==1 && !nb && m->source_scope==IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE &&
       m->target_scope==IREE_HAL_ACCESS_SCOPE_DISPATCH_READ);
  ++c->dev->barriers; c->state=3; return OK();
}
static iree_status_t dispatch(iree_hal_command_buffer_t *base,iree_hal_executable_t *exe,
    iree_hal_executable_function_t fn,const iree_hal_dispatch_config_t cfg,
    iree_const_byte_span_t constants,iree_hal_buffer_ref_list_t refs,iree_hal_dispatch_flags_t flags) {
  Commands *c=(Commands*)base;
  NEED(iree_hal_resource_is(exe,&exe_vt) && !fn.value && refs.count==3 && !flags && !constants.data_length);
  Executable *e=(Executable*)exe; unsigned s=e->stage;
  NEED(s<2 && c->state==1+2*s);
  for(unsigned i=0;i<3;i++) {
    iree_hal_buffer_ref_t r=refs.values[i];
    NEED(cfg.workgroup_count[i]==1 && !cfg.workgroup_size[i]);
    NEED(iree_hal_resource_is(r.buffer,&buffer_vt) && !r.offset && r.length==lengths[s*2+i]);
    Buffer *b=(Buffer*)r.buffer;
    NEED(b->dev==c->dev && b->slot==s*2+i && b->addr && !(b->addr&3u));
  }
  c->cmd[s].exec=e; iree_hal_executable_retain(exe);
  for(unsigned i=0;i<3;i++) {
    iree_hal_buffer_retain(refs.values[i].buffer);
    c->cmd[s].binding[i]=(Buffer*)refs.values[i].buffer;
  }
  ++c->state; ++c->dev->records; return OK();
}
static const iree_hal_command_buffer_vtable_t cmd_vt={
  .destroy=commands_destroy,.begin=begin,.end=end,.execution_barrier=barrier,.dispatch=dispatch
};
static iree_status_t make_commands(iree_hal_device_t *dev,iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t categories,iree_hal_queue_affinity_t affinity,
    iree_host_size_t capacity,iree_hal_command_buffer_t **out) {
  NEED(!mode && categories==IREE_HAL_COMMAND_CATEGORY_DISPATCH && affinity==1 && !capacity);
  Commands *c=calloc(1,sizeof(*c)+iree_hal_command_buffer_validation_state_size(mode,capacity)); NEED(c);
  c->dev=(Device*)dev;
  iree_hal_command_buffer_initialize(c->dev->allocator,mode,categories,affinity,capacity,c+1,&cmd_vt,&c->base);
  *out=&c->base; return OK();
}
static iree_status_t execute(iree_hal_device_t *dev,iree_hal_queue_affinity_t affinity,
    const iree_hal_semaphore_list_t wait,const iree_hal_semaphore_list_t signal,
    iree_hal_command_buffer_t *base,iree_hal_buffer_binding_table_t table,iree_hal_execute_flags_t flags) {
  Device *d=(Device*)dev;
  NEED(affinity==1 && !wait.count && !signal.count && !table.count && !flags && !d->error);
  NEED(iree_hal_resource_is(base,&cmd_vt));
  Commands *c=(Commands*)base; NEED(c->dev==d && c->state==5);
  ++d->submits;
  kl1_graph *g=d->bindings;
  // One explicit, in-order XRE stream implements the recorded RAW dependency.
  for(unsigned s=0;s<2;s++) {
    Buffer **b=c->cmd[s].binding;
    int rc=g->api.launch(g->owner,c->cmd[s].exec->stage,b[0]->addr,b[1]->addr,b[2]->addr);
    if(rc) { d->error=rc; return iree_make_status(IREE_STATUS_ABORTED,"launch %u: %d",s,rc); }
    ++d->launches;
  }
  int rc=g->api.wait(g->owner);
  if(rc) { d->error=rc; return iree_make_status(IREE_STATUS_ABORTED,"wait: %d",rc); }
  ++d->waits; return OK();
}
static void dev_destroy(iree_hal_device_t *dev) {
  iree_hal_allocator_release(((Device*)dev)->allocator); free(dev);
}
static iree_string_view_t dev_id(iree_hal_device_t *dev) {return iree_make_cstring_view("kl1-pd1");}
static iree_allocator_t dev_host(iree_hal_device_t *dev) {return HOST;}
static iree_hal_allocator_t *dev_alloc(iree_hal_device_t *dev) {return ((Device*)dev)->allocator;}
static iree_status_t caps(iree_hal_device_t *dev,iree_hal_device_capabilities_t *out) {
  memset(out,0,sizeof(*out)); return OK();
}
static iree_status_t refine(iree_hal_device_t *a,iree_hal_device_t *b,iree_hal_topology_edge_t *edge) {
  NEED(a==b); return OK();
}
static iree_status_t assign(iree_hal_device_t *dev,const iree_hal_device_topology_info_t *info) {
  Device *d=(Device*)dev;
  if(info) d->topology=*info; else memset(&d->topology,0,sizeof(d->topology));
  return OK();
}
static const iree_hal_device_topology_info_t *info(iree_hal_device_t *dev) {return &((Device*)dev)->topology;}
static const iree_hal_device_vtable_t dev_vt={
  .destroy=dev_destroy,.id=dev_id,.host_allocator=dev_host,.device_allocator=dev_alloc,
  .query_capabilities=caps,.refine_topology_edge=refine,.assign_topology_info=assign,.topology_info=info,
  .create_executable_cache=make_cache,.create_command_buffer=make_commands,.queue_execute=execute
};

static iree_status_t setup(Graph *g,kl1_graph *bindings) {
  uint64_t *addresses=bindings->data;
  Device *d=g->dev=calloc(1,sizeof(*d)); NEED(d);
  d->bindings=bindings;
  iree_hal_resource_initialize(&dev_vt,&d->res);
  Alloc *a=calloc(1,sizeof(*a)); NEED(a);
  iree_hal_resource_initialize(&alloc_vt,&a->res); a->dev=d; d->allocator=(iree_hal_allocator_t*)a;
  TRY(iree_vm_instance_create(IREE_VM_TYPE_CAPACITY_DEFAULT,HOST,&g->instance));
  TRY(iree_hal_module_register_all_types(g->instance));
  TRY(iree_async_frontier_tracker_create(iree_async_frontier_tracker_options_default(),HOST,&g->tracker));
  TRY(iree_hal_device_group_create_from_device((iree_hal_device_t*)d,g->tracker,HOST,&g->group));
  TRY(iree_hal_module_create(g->instance,iree_hal_module_device_policy_default(),g->group,
      IREE_HAL_MODULE_FLAG_SYNCHRONOUS,iree_hal_module_debug_sink_null(),HOST,&g->modules[0]));
  TRY(iree_vm_bytecode_module_create(g->instance,0,iree_make_const_byte_span(graph,sizeof(graph)),
      iree_allocator_null(),HOST,&g->modules[1]));
  TRY(iree_vm_context_create_with_modules(g->instance,0,2,g->modules,HOST,&g->vm));
  iree_vm_function_t record;
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view("qgraph.record"),&record));
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view("qgraph.submit"),&g->submit));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),5,HOST,&g->inputs));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),1,HOST,&g->commands));
  iree_hal_buffer_params_t p={.type=IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage=IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE,.queue_affinity=1,.access=IREE_HAL_MEMORY_ACCESS_ALL};
  for(unsigned i=0;i<5;i++) {
    iree_hal_buffer_t *b=NULL;
    TRY(iree_hal_allocator_allocate_buffer(d->allocator,p,lengths[i],&b));
    addresses[i]=((Buffer*)b)->addr;
    iree_vm_ref_t ref=iree_hal_buffer_move_ref(b);
    iree_status_t status=iree_vm_list_push_ref_move(g->inputs,&ref);
    iree_vm_ref_release(&ref); TRY(status);
    NEED(addresses[i] && addresses[i]<=UINT64_MAX-lengths[i]);
    for(unsigned j=0;j<i;j++) NEED(addresses[j]+lengths[j]<=addresses[i] || addresses[i]+lengths[i]<=addresses[j]);
  }
  TRY(iree_vm_invoke(g->vm,record,0,NULL,g->inputs,g->commands,HOST));
  NEED(d->loads==2 && d->records==2 && d->barriers==1 && !d->submits && iree_vm_list_size(g->commands)==1);
  // Drop all five input references. The recorded commands retain all views.
  iree_vm_list_release(g->inputs); g->inputs=NULL;
  NEED(d->alloc_count==5 && !d->free_count);
  return OK();
}
static int consume(iree_status_t status,Device *d) {
  if(iree_status_is_ok(status)) return 0;
  iree_status_fprint(stderr,status); iree_status_ignore(status);
  return d && d->error ? d->error : -101;
}
int kl1_hal_close(void *ctx) {
  Graph *g=ctx; if(!g || !pthread_equal(g->owner,pthread_self())) return -102;
  Device *d=g->dev;
  iree_vm_list_release(g->commands); iree_vm_list_release(g->inputs);
  iree_vm_context_release(g->vm);
  iree_vm_module_release(g->modules[1]); iree_vm_module_release(g->modules[0]);
  iree_hal_device_group_release(g->group); iree_async_frontier_tracker_release(g->tracker);
  iree_vm_instance_release(g->instance);
  int rc=0;
  if(d) {
    d->bindings->queues=d->submits; d->bindings->views_released=d->free_count;
    fprintf(stderr,"KL1_HAL allocations=%u releases=%u matched=%u dispatch_records=%u barriers=%u queues=%llu launches=%llu waits=%llu sdk_error=%d\n",
      d->alloc_count,d->free_count,d->loads,d->records,d->barriers,
      (unsigned long long)d->submits,(unsigned long long)d->launches,(unsigned long long)d->waits,d->error);
    if(!rc && d->free_count!=d->alloc_count) rc=-104;
    iree_hal_device_release((iree_hal_device_t*)d);
  }
  free(g); return rc;
}
int kl1_hal_open(void **ctx,kl1_graph *bindings) {
  if(!ctx || !bindings || !bindings->owner) return -105;
  *ctx=NULL;
  Graph *g=calloc(1,sizeof(*g)); if(!g) return -107;
  g->owner=pthread_self();
  iree_status_t status=setup(g,bindings);
  int rc=consume(status,g->dev);
  if(rc) { kl1_hal_close(g); return rc; }
  *ctx=g; return 0;
}
int kl1_hal_run(void *ctx) {
  Graph *g=ctx;
  if(!g || !pthread_equal(g->owner,pthread_self()) || g->dev->error) return -108;
  return consume(iree_vm_invoke(g->vm,g->submit,0,NULL,g->commands,NULL,HOST),g->dev);
}
