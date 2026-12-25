# SPDX-License-Identifier: Apache-2.0
"""Only materialize the private device test header in a disposable build."""
import hashlib,sys
from pathlib import Path
images={
    'scan':('kunlun-kv-max-visible57',1944,'c92645e03d0c0c6d024153b24edb3d99b094a56c3908ab8f028fa4cddccaddb8','b78156d9033843780ef797c3e6e0e28fd3171dbe292b3be7c35528582627d610'),
    'reduce':('kunlun-kv-max-reduce',2256,'0a04c7b2e6e129ddcf3d8127b63e359321fae4088490671333e122b74a360e89','af66d3a202f0e6c86081acb0e7a258b13b2670f357f5891cdc572716798e9276')}
if len(sys.argv)!=3:raise ValueError('scan and original kernel directories required')
for root,(name,(file,n,sha,sym)) in zip(sys.argv[1:],images.items()):
    b=(Path(root)/(file+'.bin')).read_bytes()
    e=(Path(root)/(file+'.entry')).read_bytes()
    if len(b)!=n or hashlib.sha256(b).hexdigest()!=sha or hashlib.sha256(e).hexdigest()!=sym:raise ValueError(file)
    print('static constexpr unsigned char '+name+'_bin[]={'+','.join(map(str,b))+'};')
    print('static constexpr char '+name+'_sym[]="'+e.decode().strip()+'";')
