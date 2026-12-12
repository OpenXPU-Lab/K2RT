// Private, fixed-graph IREE 3.12 HAL backend. Only the embedded VMFB is accepted.
// All SDK resources and HAL refs are thread-confined to the runner owner.
#include "fleet.h"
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
static const uint64_t lengths[3] = {5120,35840,1024};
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
  uint64_t addr, id;
} Buffer;
typedef struct {
  iree_hal_resource_t res;
  Device *dev;
} Executable;
typedef struct {
  iree_hal_command_buffer_t base;
  Device *dev;
  unsigned state; // 0 new, 1 recording, 2 dispatch, 3 ready.
  struct {
    Executable *exec;
    Buffer *binding[3];
  } cmd;
} Commands;
struct Device {
  iree_hal_resource_t res;
  iree_hal_allocator_t *allocator;
  iree_hal_device_topology_info_t topology;
  int error;
  fleet_bindings *bindings;
  unsigned alloc_count, free_count, loads, records;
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
  NEED(a->next<3 && size==lengths[a->next] && p->queue_affinity==1);
  NEED(p->type==IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL && p->usage==IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE);
  Buffer *b=calloc(1,sizeof(*b)); NEED(b);
  b->dev=a->dev; b->slot=a->next;
  fleet_bindings *g=a->dev->bindings;
  b->addr=g->addr[b->slot]; b->id=g->id[b->slot];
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
static bool is_gate(iree_string_view_t format) {
  return iree_string_view_equal(format,iree_make_cstring_view("kl1-pd1-ptq32-v1"));
}
static bool can_prepare(iree_hal_executable_cache_t *cache,
    iree_hal_executable_caching_mode_t mode,iree_string_view_t format) {
  return is_gate(format);
}
static iree_status_t prepare(iree_hal_executable_cache_t *cache,
    const iree_hal_executable_params_t *p,iree_hal_executable_t **out) {
  Device *d=((Cache*)cache)->dev;
  NEED(is_gate(p->executable_format) && p->queue_affinity==1 && !p->constant_count && !d->loads);
  NEED(p->executable_data.data_length==1660 && d->bindings->image &&
       !memcmp(p->executable_data.data,d->bindings->image,1660));
  Executable *e=calloc(1,sizeof(*e)); NEED(e);
  iree_hal_resource_initialize(&exe_vt,&e->res);
  e->dev=d; ++d->loads;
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
  iree_hal_executable_release((iree_hal_executable_t*)c->cmd.exec);
  for(unsigned i=0;i<3;i++) iree_hal_buffer_release((iree_hal_buffer_t*)c->cmd.binding[i]);
  free(c);
}
static iree_status_t begin(iree_hal_command_buffer_t *base) {
  Commands *c=(Commands*)base; NEED(!c->state); c->state=1; return OK();
}
static iree_status_t end(iree_hal_command_buffer_t *base) {
  Commands *c=(Commands*)base;
  NEED(c->state==2); c->state=3; return OK();
}
static iree_status_t dispatch(iree_hal_command_buffer_t *base,iree_hal_executable_t *exe,
    iree_hal_executable_function_t fn,const iree_hal_dispatch_config_t cfg,
    iree_const_byte_span_t constants,iree_hal_buffer_ref_list_t refs,iree_hal_dispatch_flags_t flags) {
  Commands *c=(Commands*)base;
  NEED(iree_hal_resource_is(exe,&exe_vt) && !fn.value && refs.count==3 && !flags && !constants.data_length);
  Executable *e=(Executable*)exe;
  NEED(e->dev==c->dev && c->state==1 && !c->dev->records);
  for(unsigned i=0;i<3;i++) {
    iree_hal_buffer_ref_t r=refs.values[i];
    NEED(cfg.workgroup_count[i]==1 && !cfg.workgroup_size[i]);
    NEED(iree_hal_resource_is(r.buffer,&buffer_vt) && !r.offset && r.length==lengths[i]);
    Buffer *b=(Buffer*)r.buffer;
    NEED(b->dev==c->dev && b->slot==i && b->addr && !(b->addr&63u));
  }
  c->cmd.exec=e; iree_hal_executable_retain(exe);
  for(unsigned i=0;i<3;i++) {
    iree_hal_buffer_retain(refs.values[i].buffer);
    c->cmd.binding[i]=(Buffer*)refs.values[i].buffer;
  }
  ++c->state; ++c->dev->records; return OK();
}
static const iree_hal_command_buffer_vtable_t cmd_vt={
  .destroy=commands_destroy,.begin=begin,.end=end,.dispatch=dispatch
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
  Commands *c=(Commands*)base;
  NEED(c->dev==d && c->state==3 && c->cmd.exec->dev==d && !d->free_count);
  fleet_bindings *g=d->bindings;
  NEED(d->submits<g->count && d->waits==d->submits);
  Buffer **b=c->cmd.binding;
  for(unsigned i=0;i<3;i++) {
    NEED(b[i]->id==g->id[i] && b[i]->addr==g->addr[i] && b[i]->dev==d);
  }
  unsigned tile=(unsigned)d->submits++;
  // The Rust dispatch pins all four buffers, launches once and waits on the
  // owner's explicit stream. No next tile can overwrite a live lease.
  int rc=g->step(tile,b[0]->id,b[1]->id,b[2]->id);
  if(rc) { d->error=rc; return iree_make_status(IREE_STATUS_ABORTED,"tile %u: %d",tile,rc); }
  ++d->launches; ++d->waits; return OK();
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

static iree_status_t setup(Graph *g,fleet_bindings *bindings) {
  const uint64_t *addresses=bindings->addr;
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
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view("bonsai.record"),&record));
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view(bindings->count==544?"bonsai.full":bindings->count==8?"bonsai.eight":"bonsai.single"),&g->submit));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),3,HOST,&g->inputs));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),1,HOST,&g->commands));
  iree_hal_buffer_params_t p={.type=IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage=IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE,.queue_affinity=1,.access=IREE_HAL_MEMORY_ACCESS_ALL};
  for(unsigned i=0;i<3;i++) {
    iree_hal_buffer_t *b=NULL;
    TRY(iree_hal_allocator_allocate_buffer(d->allocator,p,lengths[i],&b));
    iree_vm_ref_t ref=iree_hal_buffer_move_ref(b);
    iree_status_t status=iree_vm_list_push_ref_move(g->inputs,&ref);
    iree_vm_ref_release(&ref); TRY(status);
    NEED(bindings->id[i] && addresses[i]>=128 && !(addresses[i]&63) && addresses[i]<=UINT64_MAX-lengths[i]-64);
    NEED((addresses[i]-64)>>32==(addresses[i]+lengths[i]+63)>>32);
    for(unsigned j=0;j<i;j++) NEED(bindings->id[i]!=bindings->id[j] &&
      (addresses[j]+lengths[j]+128<=addresses[i] || addresses[i]+lengths[i]+128<=addresses[j]));
  }
  TRY(iree_vm_invoke(g->vm,record,0,NULL,g->inputs,g->commands,HOST));
  NEED(d->loads==1 && d->records==1 && !d->submits && iree_vm_list_size(g->commands)==1);
  // Drop all three input references. The recorded commands retain all views.
  iree_vm_list_release(g->inputs); g->inputs=NULL;
  NEED(d->alloc_count==3 && !d->free_count);
  return OK();
}
static int consume(iree_status_t status,Device *d) {
  if(iree_status_is_ok(status)) return 0;
  iree_status_fprint(stderr,status); iree_status_ignore(status);
  return d && d->error ? d->error : -101;
}
int fleet_hal_close(void *ctx) {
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
    d->bindings->matched=d->loads; d->bindings->records=d->records;
    d->bindings->completed=d->waits;
    if(!rc && d->free_count!=d->alloc_count) rc=-104;
    iree_hal_device_release((iree_hal_device_t*)d);
  }
  free(g); return rc;
}
int fleet_hal_open(void **ctx,fleet_bindings *bindings) {
  if(!ctx || !bindings || !bindings->step || (bindings->count!=0 && bindings->count!=1 && bindings->count!=8 && bindings->count!=544)) return -105;
  *ctx=NULL;
  Graph *g=calloc(1,sizeof(*g)); if(!g) return -107;
  g->owner=pthread_self();
  iree_status_t status=setup(g,bindings);
  int rc=consume(status,g->dev);
  if(rc) { fleet_hal_close(g); return rc; }
  *ctx=g; return 0;
}
int fleet_hal_run(void *ctx) {
  Graph *g=ctx;
  if(!g || !pthread_equal(g->owner,pthread_self()) || g->dev->error || g->dev->submits || !g->dev->bindings->count) return -108;
  return consume(iree_vm_invoke(g->vm,g->submit,0,NULL,g->commands,NULL,HOST),g->dev);
}
