# SPDX-License-Identifier: Apache-2.0
"""Official Mini WikiText-2 blocks for the existing short Stack frontend."""
from pathlib import Path

from .frontend import prepare_many


def prepare_blocks(model, corpus, sequence, new_dir, chunks, *, widths=(64,128)):
    """Return {(zero-based chunk, width): Invocation} in request order.

    Each block has one private ID file. A failed group yields no plans and
    the caller must not reuse its directory. No tokenization or execution.
    """
    from quality.k2rt_quality import wikitext
    from quality.k2rt_quality.contracts import CONTEXT
    from quality.k2rt_quality.integrity import require

    chunks, widths = tuple(chunks), tuple(widths)
    index = wikitext.geometry('m')
    require(chunks and all(type(c) is int and 0<=c<index['blocks'] for c in chunks)
            and len(set(chunks))==len(chunks), 'distinct complete blocks')
    require(widths and all(type(w) is int and w in (64,128) for w in widths)
            and len(set(widths))==len(widths), 'distinct supported widths')
    data = _verified_bytes(corpus,sequence,index)
    root = Path(new_dir).absolute()
    root.mkdir(mode=0o700)
    requests = {}
    for c in chunks:
        folder = root/str(c)
        ids,pin = _write(folder,data,c,1)
        for width in widths:
            requests[c,width] = dict(ids=ids, input_sha256=pin, route='stack-short',
                                     width=width, prefix=CONTEXT, output='all',
                                     capacity=CONTEXT, batch=CONTEXT)
    jobs = prepare_many(model,requests.values(),model_sha256=index['model'])
    return dict(zip(requests,jobs,strict=True))


def _verified_bytes(corpus,sequence,index):
    from quality.k2rt_quality import wikitext
    from quality.k2rt_quality.contracts import MINI
    from quality.k2rt_quality.integrity import blob, require
    require(index['add_bos']==0 and index['model']==MINI['q4']
            and index['sequence']==MINI['sequence'] and index['vocab']==MINI['vocab'],
            'Mini source or BOS policy')
    path = Path(sequence)
    wikitext.verify_corpus('m',Path(corpus),path)
    # Re-pin the actual slicing buffer, rather than trusting another open
    # after verify_corpus checked the file and its unscored tail.
    return blob(path,index['sequence'],4*index['tokens'])


def _write(folder,data,start,count):
    from quality.k2rt_quality.contracts import CONTEXT
    from quality.k2rt_quality.integrity import require, sha
    stride = 4*CONTEXT
    raw = data[stride*start:stride*(start+count)]
    require(len(raw)==stride*count, 'incomplete blocks')
    folder.mkdir(mode=0o700)
    ids = folder/'ids.i32'
    with ids.open('xb') as f:
        require(f.write(raw)==len(raw), 'incomplete ID write')
    return ids,sha(raw)


def prepare_corpus(model,corpus,sequence,new_dir,start,count):
    """Plan one guarded process with count consecutive Mini blocks. Start is zero-based."""
    from quality.k2rt_quality import wikitext
    from quality.k2rt_quality.contracts import CONTEXT
    from quality.k2rt_quality.integrity import require
    index = wikitext.geometry('m')
    require(type(start) is int and type(count) is int and 1<=count<=12
            and start>=0 and start+count<=index['blocks'] and CONTEXT==512,
            'contiguous complete blocks')
    data = _verified_bytes(corpus,sequence,index)
    ids,pin = _write(Path(new_dir).absolute(),data,start,count)
    request = dict(ids=ids,input_sha256=pin,route='stack-corpus',width=128,
                   prefix=CONTEXT,output='all',capacity=CONTEXT,batch=CONTEXT)
    job, = prepare_many(model,(request,),model_sha256=index['model'])
    return job
