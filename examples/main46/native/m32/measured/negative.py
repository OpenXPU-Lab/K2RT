# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json
from pathlib import Path
import re
from verify import check

d=json.loads(Path(__file__).with_name('records.json').read_text(encoding='utf8'))
check(d)
def reject(name, change):
    x=deepcopy(d)
    change(x['data']['hybrid'])
    try:
        check(x)
    except ValueError as error:
        print(name, error)
    else:
        raise RuntimeError('accepted mutation '+name)

def edit(x, pattern, replacement):
    x['trace']=re.sub(pattern,replacement,x['trace'],count=1)

reject('cached prompt',lambda x:x['response']['timings'].update(cache_n=1))
reject('H domain violation',lambda x:edit(x,r'invalid_h_rows=0','invalid_h_rows=1'))
reject('inverse order corruption',lambda x:edit(x,r'(ids_order=[0-9a-f]+ )0001',r'\g<1>0000'))
reject('lost physical submission',lambda x:edit(x,r'launches=72 waits=4','launches=71 waits=4'))
reject('queue corruption',lambda x:x['queues']['exit'][0].__setitem__(1,x['queues']['exit'][0][1].replace('NORMAL','FAILED')))
reject('unreleased',lambda x:x['exit'].update(exclusive=True))
