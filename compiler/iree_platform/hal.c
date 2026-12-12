// Adapted from backends/kl1/hal.c. Fixed IREE 3.12 HAL for the exported FFN.
// All imported tensors are borrowed from the caller's single synchronous owner.
#include "k2rt_tensor.h"
#include <unistd.h>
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

enum { SLOTS=8, STAGES=5 };
typedef struct { uint8_t op,x,w,y; } Function;
typedef struct {
  uint8_t magic[4];
  uint16_t slots, stages;
  uint32_t shapes[SLOTS][2];
  Function functions[STAGES];
} Program;
_Static_assert(sizeof(Program)==sizeof(table),"descriptor size");
typedef struct {
  uint64_t views, releases, loaded, dispatches, barriers, queues, completed;
} Report;
typedef struct {
  k2rt_tensor_context *owner;
  k2rt_tensor_api_v1 api;
  k2rt_tensor ids[SLOTS];
  Program program;
} Bindings;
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

  k2rt_tensor id;
} Buffer;
typedef struct {
  iree_hal_resource_t res;
  Device *dev;
  Program program;
} Executable;
typedef struct {
  iree_hal_command_buffer_t base;
  Device *dev;
  unsigned state;
  struct {
    Executable *exec;
    unsigned ordinal;
    Buffer *binding[3];
  } cmd[STAGES];
} Commands;
struct Device {
  iree_hal_resource_t res;
  iree_hal_allocator_t *allocator;
  iree_hal_device_topology_info_t topology;
  int error;

  Bindings *bindings;
  unsigned alloc_count, free_count, loads, records, barriers;
  uint64_t submits, launches, waits;
};
typedef struct {

  Bindings bindings;
  pid_t pid;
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

static bool valid(Bindings *g,unsigned slot,k2rt_tensor id) {
  if(slot>=SLOTS || !id || id!=g->ids[slot]) return false;
  k2rt_tensor_info_v1 info={0};
  if(g->api.info(g->owner,id,&info)) return false;
  const uint32_t *s=g->program.shapes[slot];
  return info.storage==id && info.rows==s[0] && info.cols==s[1] &&
         info.row_stride==info.cols && info.col_stride==1 && !info.offset &&
         info.refs==1 && !info.is_view && info.placement==K2RT_TENSOR_PD0 &&
         info.local_rows[0]==info.rows && !info.local_rows[1] && (slot>=4 || info.initialized);
}
static iree_status_t allocate(iree_hal_allocator_t *base,
    const iree_hal_buffer_params_t *p,iree_device_size_t size,iree_hal_buffer_t **out) {
  Alloc *a=(Alloc*)base;
  NEED(a->next<SLOTS && size==lengths[a->next] && p->queue_affinity==1);
  NEED(p->type==IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL && p->usage==IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE);
  Buffer *b=calloc(1,sizeof(*b)); NEED(b);
  b->dev=a->dev; b->slot=a->next;

  b->id=a->dev->bindings->ids[b->slot];
  if(!valid(a->dev->bindings,b->slot,b->id)) {
    free(b);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,"invalid resident import");
  }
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
static iree_host_size_t function_count(iree_hal_executable_t *e) {return STAGES;}
static const iree_hal_executable_vtable_t exe_vt={
  .destroy=exe_destroy,.function_count=function_count
};

static bool supported(iree_string_view_t format) {
  return iree_string_view_equal(format,iree_make_cstring_view("k2rt-kl1-xdnn-graph-v1"));
}
static bool can_prepare(iree_hal_executable_cache_t *cache,
    iree_hal_executable_caching_mode_t mode,iree_string_view_t format) {
  return supported(format);
}
static iree_status_t prepare(iree_hal_executable_cache_t *cache,
    const iree_hal_executable_params_t *p,iree_hal_executable_t **out) {
  Device *d=((Cache*)cache)->dev;
  NEED(!d->loads && supported(p->executable_format) && p->queue_affinity==1 && !p->constant_count);
  NEED(p->executable_data.data_length==sizeof(table) && !memcmp(p->executable_data.data,table,sizeof(table)));
  Executable *e=calloc(1,sizeof(*e)); NEED(e);
  iree_hal_resource_initialize(&exe_vt,&e->res);
  e->dev=d;
  memcpy(&e->program,p->executable_data.data,sizeof(e->program));
  ++d->loads;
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
  for(unsigned s=0;s<STAGES;s++) {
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

  NEED(c->state==2*STAGES && c->dev->records==STAGES && c->dev->barriers==STAGES-1);
  ++c->state; return OK();
}
static iree_status_t barrier(iree_hal_command_buffer_t *base,
    iree_hal_execution_stage_t src,iree_hal_execution_stage_t dst,iree_hal_execution_barrier_flags_t flags,
    iree_host_size_t nm,const iree_hal_memory_barrier_t *m,
    iree_host_size_t nb,const iree_hal_buffer_barrier_t *b) {
  Commands *c=(Commands*)base;

  NEED(c->state && !(c->state&1) && c->state<2*STAGES && src==IREE_HAL_EXECUTION_STAGE_DISPATCH && dst==src);
  NEED(!flags && nm==1 && !nb && m->source_scope==IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE &&
       m->target_scope==IREE_HAL_ACCESS_SCOPE_DISPATCH_READ);

  ++c->dev->barriers; ++c->state; return OK();
}
static iree_status_t dispatch(iree_hal_command_buffer_t *base,iree_hal_executable_t *exe,
    iree_hal_executable_function_t fn,const iree_hal_dispatch_config_t cfg,
    iree_const_byte_span_t constants,iree_hal_buffer_ref_list_t refs,iree_hal_dispatch_flags_t flags) {
  Commands *c=(Commands*)base;

  NEED(iree_hal_resource_is(exe,&exe_vt) && fn.value<STAGES && !flags && !constants.data_length);
  Executable *e=(Executable*)exe;
  unsigned s=fn.value;
  NEED(e->dev==c->dev && c->state==1+2*s && c->dev->records==s);
  Function op=e->program.functions[s];
  bool unary=op.w==255;
  NEED(refs.count==(unary?2:3));
  unsigned slots[3]={op.x,unary?op.y:op.w,op.y};
  for(unsigned i=0;i<3;i++) NEED(cfg.workgroup_count[i]==1 && !cfg.workgroup_size[i]);
  for(unsigned i=0;i<refs.count;i++) {
    iree_hal_buffer_ref_t r=refs.values[i];
    NEED(slots[i]<SLOTS && iree_hal_resource_is(r.buffer,&buffer_vt));
    Buffer *b=(Buffer*)r.buffer;
    NEED(!r.offset && r.length==lengths[slots[i]] && b->slot==slots[i] && b->dev==c->dev);
  }
  c->cmd[s].exec=e;
  c->cmd[s].ordinal=s;
  iree_hal_executable_retain(exe);
  for(unsigned i=0;i<refs.count;i++) {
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

  Commands *c=(Commands*)base;
  NEED(c->dev==d && c->state==2*STAGES+1 && !d->free_count);
  Bindings *g=d->bindings;
  k2rt_tensor_node_v1 nodes[STAGES]={0};
  for(unsigned s=0;s<STAGES;++s) {
    NEED(c->cmd[s].ordinal==s && c->cmd[s].exec->dev==d);
    Function op=c->cmd[s].exec->program.functions[c->cmd[s].ordinal];
    Buffer **b=c->cmd[s].binding;
    bool unary=op.w==255;
    NEED(valid(g,op.x,b[0]->id) && valid(g,op.y,b[unary?1:2]->id));
    if(!unary) NEED(valid(g,op.w,b[1]->id));
    nodes[s]=(k2rt_tensor_node_v1){.op=op.op,.x=b[0]->id,.w=unary?0:b[1]->id,.y=b[unary?1:2]->id};
  }
  ++d->submits;
  // One ordered stream enforces the recorded dependencies including slot reuse.
  int rc=g->api.graph(g->owner,nodes,STAGES);
  if(rc) { d->error=rc; return iree_make_status(IREE_STATUS_ABORTED,"resident graph: %d",rc); }
  d->launches+=STAGES; ++d->waits; return OK();
}
static void dev_destroy(iree_hal_device_t *dev) {
  iree_hal_allocator_release(((Device*)dev)->allocator); free(dev);
}
static iree_string_view_t dev_id(iree_hal_device_t *dev) {return iree_make_cstring_view("kl1-resident-pd0");}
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


static iree_status_t setup(Graph *g,Bindings *bindings) {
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
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view("ffn.record"),&record));
  TRY(iree_vm_context_resolve_function(g->vm,iree_make_cstring_view("ffn.submit"),&g->submit));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),SLOTS,HOST,&g->inputs));
  TRY(iree_vm_list_create(iree_vm_make_undefined_type_def(),1,HOST,&g->commands));
  iree_hal_buffer_params_t p={.type=IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage=IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE,.queue_affinity=1,.access=IREE_HAL_MEMORY_ACCESS_ALL};
  for(unsigned i=0;i<SLOTS;i++) {
    iree_hal_buffer_t *b=NULL;
    TRY(iree_hal_allocator_allocate_buffer(d->allocator,p,lengths[i],&b));
    iree_vm_ref_t ref=iree_hal_buffer_move_ref(b);
    iree_status_t status=iree_vm_list_push_ref_move(g->inputs,&ref);
    iree_vm_ref_release(&ref); TRY(status);

  }
  TRY(iree_vm_invoke(g->vm,record,0,NULL,g->inputs,g->commands,HOST));
  NEED(d->loads==1 && d->records==STAGES && d->barriers==STAGES-1 && !d->submits && iree_vm_list_size(g->commands)==1);
  iree_vm_list_release(g->inputs); g->inputs=NULL;
  NEED(d->alloc_count==SLOTS && !d->free_count);
  return OK();
}
static int consume(iree_status_t status,Device *d) {
  if(iree_status_is_ok(status)) return 0;
  iree_status_fprint(stderr,status); iree_status_ignore(status);
  return d && d->error ? d->error : -101;
}

#define EXPORT __attribute__((visibility("default")))
static bool owned(Graph *g) {
  return g && g->pid==getpid() && pthread_equal(g->owner,pthread_self());
}
EXPORT int ffn_close(void **ptr,Report *out) {
  if(!ptr || !out || !owned(*ptr)) return -102;
  Graph *g=*ptr;
  *ptr=NULL;
  Device *d=g->dev;
  iree_vm_list_release(g->commands); iree_vm_list_release(g->inputs);
  iree_vm_context_release(g->vm);
  iree_vm_module_release(g->modules[1]); iree_vm_module_release(g->modules[0]);
  iree_hal_device_group_release(g->group); iree_async_frontier_tracker_release(g->tracker);
  iree_vm_instance_release(g->instance);
  int rc=0;
  if(d) {

    *out=(Report){d->alloc_count,d->free_count,d->loads,d->records,d->barriers,d->submits,d->waits};
    if(!rc && d->free_count!=d->alloc_count) rc=-104;
    iree_hal_device_release((iree_hal_device_t*)d);
  }
  free(g); return rc;
}

EXPORT int ffn_open(k2rt_tensor_context *owner, const uint64_t *ids, void **out) {
  if(!owner || !ids || !out || *out) return -105;
  Graph *g=calloc(1,sizeof(*g)); if(!g) return -107;
  g->owner=pthread_self(); g->pid=getpid();
  Bindings *b=&g->bindings;
  b->owner=owner;
  memcpy(b->ids,ids,sizeof(b->ids));
  memcpy(&b->program,table,sizeof(table));
  k2rt_request q={1,0,0,0,sizeof(b->api)};
  uint32_t len=0;
  if(k2rt_tensor_get_api(&q,&b->api,&len) || len!=sizeof(b->api)) {free(g);return -106;}
  for(unsigned i=0;i<SLOTS;i++) {
    for(unsigned j=0;j<i;j++) if(ids[j]==ids[i]) {free(g);return -105;}
    if(!valid(b,i,ids[i])) {free(g);return -105;}
  }
  iree_status_t status=setup(g,b);
  int rc=consume(status,g->dev);
  if(rc) {void *tmp=g;Report report;ffn_close(&tmp,&report);return rc;}
  *out=g;return 0;
}
EXPORT int ffn_submit(void *ctx) {
  Graph *g=ctx;
  if(!owned(g) || g->dev->error) return -108;
  int rc=consume(iree_vm_invoke(g->vm,g->submit,0,NULL,g->commands,NULL,HOST),g->dev);
  if(rc) g->dev->error=rc;
  return rc;
}
