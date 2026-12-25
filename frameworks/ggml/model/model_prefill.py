# SPDX-License-Identifier: Apache-2.0
"""Bind cold all-row Stack calls to their plans and original stream readers."""
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import decode, need, read, sha
from model_geometry import ROW, geometry
from compiler.kl1_flash59_native import REQUIRED_ENV, ABSENT_ENV


# The native owner still checks the process, library identities and image set.
LIBRARIES = {
    'libk2rt_dense_q4.so':'DENSE55_NATIVE_REALPATH',
    'libk2rt.so':'DENSE55_K2RT_REALPATH',
    'libkunlunk200.so.0':'DENSE54_LIBRARY_REALPATH',
    'libxpurt.so.1':'DENSE54_XRE_REALPATH',
    'libxpuapi.so':'DENSE54_XDNN_REALPATH',
    'libggml-base.so.0':'STEP73_GGML_REALPATH',
    'libggml-cpu.so.0':'GRAPH73_CPU_REALPATH',
}
FIXED = dict(REQUIRED_ENV, KUNLUN_W8_PP='1', KUNLUN_W8_PT='1', KUNLUN_W8_QUANT_SDNN='1',
             KUNLUN_V7_GEMV='1', KUNLUN_V7_WAVE102='1', KUNLUN_FLASH_KV='1',
             KUNLUN_XDNN_SWIGLU='1', GGML_KUNLUN_SWIGLU='1', KUNLUN_BROADCAST_VECTOR='1',
             KUNLUN_W8_SCRATCH_HBM='0', KUNLUN_W8_PERROW='all', KUNLUN_W8_SCRATCH_MB='8')
ABSENT = ABSENT_ENV | {'LD_PRELOAD','LD_AUDIT','KUNLUN_RMS_NORM','KUNLUN_FLASH_HBM',
                       'KUNLUN_HPC54','KUNLUN_HPC54_AUTO','KUNLUN_HPC54_WIDE','KUNLUN_HPC55_EVO',
                       'KUNLUN_PP_W4','KUNLUN_PP_W8','KUNLUN_HPC55_TRACE'}


def verify_environment(env, paths, kernels):
    """Check static requirements against parent-supplied resolved Linux paths."""
    need(set(paths)==set(LIBRARIES) and not ABSENT.intersection(env),'unexpected runtime binding')
    values = {key:paths[lib] for lib,key in LIBRARIES.items()}
    values['KUNLUN_KERNEL_DIR'] = kernels
    for path in values.values():
        need(type(path) is str and path.startswith('/') and not path.startswith('//')
             and path!='/' and '\0' not in path and '..' not in PurePosixPath(path).parts
             and str(PurePosixPath(path))==path, 'absolute real path')
    need(len(set(values.values()))==len(values) and (FIXED|values).items()<=env.items(),
         'prefill process policy')


def budget(job, observed):
    """Logical sizes only. An arena is neither a workspace nor an HBM peak."""
    need(job.route in ('stack-short','stack-long','stack-corpus'),'all-row prefill only')
    p=job.verify_inspection(observed)
    s=p['source']
    tokens,layers,m=p['prefix'],s['layers'],s['m']
    count=len(job.calls)
    if m==64:
        slices=layers*count
        kernels=7*slices
        pad=512
        request=m*s['h']*(4*pad+8*s['d']+32)
    else:
        g=geometry(s,tokens)
        slices=sum(w['slices'] for w in g['waves'])
        kernels=sum(w['row_kernels_expected'] for w in g['waves'])
        request=g['max_request']
        if job.route=='stack-corpus':
            tokens*=p['blocks']
            slices*=p['blocks']
            kernels*=p['blocks']
    calls=count*layers
    return dict(commits=count, head_calls=count, output_rows=tokens, weight_uploads=7*layers,
                dense_calls=7*calls, flash_calls=calls, common_slices=slices,
                row_kernels_expected=kernels, kv_writes_bytes=1024*layers*tokens,
                activation_bytes_each_way=ROW*tokens, archive_bytes=(ROW+4*job.vocab)*tokens,
                arena_bytes=s['arena'], reserved_bytes=s['reserved'], packed_bytes=s['packed'],
                scratch_bytes=s['scratch'], private_bytes=s['private'],
                max_flash_request=request, head_context_bytes=(48 if m==64 else 80)<<20,
                physical_launches=None, price=None)


def completion(job, observed, folder, pin, *, identity, contract, take=()):
    """Verify the controller's sealed inventory against the same invocation."""
    need(job.route!='stack-corpus','use independent corpus stream verification')
    expected=budget(job,observed)
    folder=Path(folder)
    pins=decode(read(folder/'positions.json',pin))
    required=dict(identity=identity, contract=contract, model=job.model_sha256,
                  input=job.input_sha256, plan=sha(job.wire.encode('ascii')))
    need(required.items()<=pins.items(),'different execution or request')
    if job.args[0]=='wide':
        from review_wide import capture
    else:
        from review75 import capture
    report,selected=capture(folder,pin,take=take)
    stats=report['stats']
    need(stats['dense_calls']==expected['dense_calls'] and
         stats['flash_calls']==expected['flash_calls'],'logical calls')
    if job.args[0]=='full':
        need(not any(any(e['paths']) for e in stats['samples']['log']),'unexpected Dense path')
    else:
        need(stats['common_slices']==expected['common_slices'],'Flash slices')
    return report,selected
