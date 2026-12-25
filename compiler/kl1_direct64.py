# SPDX-License-Identifier: Apache-2.0
"""Single-pass CPU handoff. The original Stack owner performs the call."""
from copy import deepcopy
import os
import threading

from .kl1_block61 import scratch_spans, stages
from .kl1_model63 import Bound, Cursor, Recorder, _check_cursor, _f32_sha, _live
from .kl1_stack62 import LAST, NONE, ROW_BYTES, bind_inputs, bind_run
from .portfolio import check, digest


VERSION = 'kl1-direct64-v1'


class DirectRun:
    """Expose native request fields once, then witness and check the actual result."""

    def __init__(self, bound, position, rows, selection, x, scratch, y, *,
                 cursor, committed_ids, resolve_root, read_x, read_y, resolve_upload):
        check(type(bound) is Bound and callable(resolve_root) and callable(read_x) and callable(resolve_upload)
              and (callable(read_y) or (selection==NONE and read_y is None)), 'CPU Stack handoff arguments')
        self._bound = bound
        self._position = position
        self._rows = rows
        self._selection = selection
        self._x,self._scratch,self._y = x,scratch,y
        self._cursor = cursor
        self._prefix = committed_ids
        self._resolve_root = resolve_root
        self._read_x = read_x
        self._read_y = read_y
        self._resolve_upload = resolve_upload
        self._state = 'new'
        self._recorder = None
        self._preflight = None
        self._layers = []

    def abort(self):
        """Seal observations after a native or callback failure; no native action."""
        if self._state in ('failed','finished'):
            return
        self._state = 'failed'
        self._prefix = None
        self._preflight = None
        self._layers.clear()
        if self._recorder is not None:
            self._recorder.abort()
            self._recorder = None

    def _expect(self, state):
        c = self._bound.stack.block.attention.context
        if self._state!=state or c.process!=os.getpid() or c.thread!=threading.get_native_id():
            self.abort()
            raise ValueError('invalid direct Stack phase or owner thread')

    def _check_uploads(self):
        bound = self._bound
        block = bound.stack.block
        weights = tuple(w for a,b in zip(block.attention.layers,block.tail,strict=True) for w in a.weight+b.matrices)
        check(len(bound.uploads)==len(weights)==7*len(block.tail) and
              len({u.generation for u in bound.uploads})==len({(u.owned,u.token) for u in bound.uploads})==len(weights),
              'complete unique CPU uploads required')
        for u,w in zip(bound.uploads,weights,strict=True):
            check((u.owned,u.token,u.generation,u.raw_sha256)==(w.owned,w.token,w.generation,w.weight_sha256),
                  'CPU upload binding differs from Stack layer')
            _live(u,self._resolve_upload)

    def pre(self):
        """Check the live scope and return one native request, without a numerical plan."""
        self._expect('new')
        self._state = 'checking'
        try:
            bound = self._bound
            s = bound.stack
            check(bound.execution.stack_artifact==s.block.attention.context.artifact and
                  len(bound.program.layers)==len(s.block.tail),'CPU execution differs from bound Stack')
            self._preflight = bind_inputs(s,self._position,self._rows,self._selection,
                                          self._x,self._scratch,self._y,self._resolve_root)
            _check_cursor(self._cursor,s.block.attention.context.generation,len(s.block.tail),self._position)
            for i,tail in enumerate(s.block.tail):
                n = 1 if self._selection==LAST and i==len(s.block.tail)-1 else self._rows
                order = stages(tail.attn_scale_bits is not None,tail.ffn_scale_bits is not None)
                scratch_spans(s.scratch,order,self._rows,n,tail.ffn_width)
            self._check_uploads()
            self._expect('checking')
            data = self._read_x(self._x,self._rows*ROW_BYTES)
            self._expect('checking')
            rec = Recorder.for_execution(bound,self._position,self._rows,self._selection,
                                         data,self._prefix,cursor=self._cursor)
            self._expect('checking')
            self._recorder = rec
            self._prefix = None
            self._state = 'recording'
            return deepcopy(self._preflight['fields'])
        except BaseException:
            self.abort()
            raise

    def push(self, capture):
        """Witness a completed layer from this CPU Stack invocation."""
        self._expect('recording')
        self._state = 'witnessing'
        try:
            result = self._recorder.push(capture)
            self._expect('witnessing')
            self._layers.append(result)
            self._state = 'recording'
            return result
        except BaseException:
            self.abort()
            raise

    def commit(self, cursor, normalized_f32, *, observe_plan=None):
        """Validate the successful native commit and return a publication receipt."""
        self._expect('recording')
        self._state = 'sealing'
        try:
            check(observe_plan is None or callable(observe_plan),'invalid completed plan observer')
            first = self._cursor
            check(type(cursor) is Cursor and cursor.generation==first.generation and cursor.session==first.session and
                  cursor.committed==first.committed+self._rows and cursor.pending==cursor.next_layer==cursor.reserved==0
                  and cursor.revision==first.revision+len(self._bound.stack.block.tail)+2,
                  'native Stack did not commit this complete request')
            recorded = self._recorder.finish()
            post = bind_run(recorded.plan,self._x,self._scratch,self._y,self._resolve_root)
            self._expect('sealing')
            check(recorded.source=='execution' and recorded.source_signature==self._bound.execution_signature and
                  post['fields']==self._preflight['fields'] and
                  post['region_signature']==self._preflight['region_signature'], 'Stack request or live root drift')
            self._check_uploads()
            self._expect('sealing')
            count = recorded.plan.rows*ROW_BYTES
            check(_f32_sha(self._read_x(self._x,count),count)==recorded.input_sha256,'Dense X changed during execution')
            size = recorded.plan.output_rows*ROW_BYTES
            output_sha = None
            if size:
                output_sha = _f32_sha(normalized_f32,size)
                check(output_sha==_f32_sha(self._read_y(self._y,size),size),'normalized output differs from native Y')
            else:
                check(normalized_f32 is None,'NONE has no normalized output')
            layers = tuple(dict(layer=i,activation_sha256=a,projection_sha256=o,post_rope_sha256=p)
                           for i,(a,o,p) in enumerate(self._layers))
            receipt = dict(version=VERSION,scope='host-cpu-execution',
                           execution_signature=self._bound.execution_signature,position=self._position,
                           rows=self._rows,selection=self._selection,output_rows=recorded.plan.output_rows,
                           input_sha256=recorded.input_sha256,prefix_sha256=recorded.prefix_sha256,
                           normalized_sha256=output_sha,layers=layers,layers_sha256=digest(layers),
                           plan_signature=recorded.plan.signature,binding_signature=post['signature'])
            receipt['signature'] = digest((receipt,recorded.signature,cursor))
            self._expect('sealing')
            if observe_plan is not None:
                observe_plan(recorded.plan,deepcopy(receipt))
                self._expect('sealing')
            self._state = 'finished'
            self._layers.clear()
            self._recorder = None
            self._preflight = None
            return receipt
        except BaseException:
            self.abort()
            raise
