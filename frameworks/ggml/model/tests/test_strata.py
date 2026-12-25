# SPDX-License-Identifier: Apache-2.0
"""Tiny synthetic GGUF files. Never invokes a runner or a device."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend import strata_inputs, prepare
from compiler.gguf.index import TYPES, extent


def text(s):
    b = s.encode('ascii')
    return pack('<Q', len(b)) + b


def fixture(path, number, fields, tensors, count):
    meta = {**fields, 'split.no':number, 'split.count':2, 'split.tensors.count':count}
    head = bytearray(pack('<4sIQQ', b'GGUF', 3, len(tensors), len(meta)))
    for key, value in meta.items():
        head += text(key)
        head += pack('<II', 4, value) if type(value) is int else pack('<I', 8) + text(value)
    size = 0
    for name, (tag, *dims) in tensors.items():
        head += text(name+'.weight') + pack('<I', len(dims))
        head += pack('<'+'Q'*len(dims)+'IQ', *dims, tag, size)
        size += extent(TYPES[tag][0], dims)
        size += -size % 32
    assert size < 2 << 20
    data = head + bytes((-len(head)) % 32 + size)
    path.write_bytes(data)
    st = path.stat()
    return dict(path=str(path), name=path.name, device=st.st_dev, inode=st.st_ino,
                mtime_ns=st.st_mtime_ns, sha256=sha256(data).hexdigest(), bytes=len(data))


def pair(folder, *, add=None, replace=None, ple_key='per_layer_token_embd', mtp=1):
    fields = {'general.architecture':'qwen4exp'}
    for key, val in [('block_count',2+mtp),('embedding_length',256),('expert_count',2),
                     ('expert_used_count',1),('expert_feed_forward_length',256),
                     ('ssm.state_size',2),('ssm.group_count',2),('ssm.time_step_rank',1),
                     ('ssm.inner_size',32), ('embedding_length_per_layer_input',4),
                     ('attention.indexer.head_count',2),('attention.indexer.key_length',8)]:
        fields['qwen4exp.' + key] = val
    main = {'output':(14,256,3), 'token_embd':(30,256,3), 'blk.0.attn_qkv_gate':(30,256,72),
            'blk.0.ssm_beta_alpha':(30,256,2), 'blk.0.ssm_out':(30,32,256),
            'blk.1.indexer.q_proj':(30,256,16), 'blk.1.indexer.k_proj':(30,256,8)}
    if mtp:
        fields['qwen4exp.nextn_predict_layers'] = mtp
        main['blk.2.nextn.eh_proj'] = (12,512,256)
    for layer in range(2):
        for op in ('gate','up','down'):
            kind = 21 if layer or op == 'down' else 29
            main[f'blk.{layer}.ffn_{op}_exps'] = (kind,256,256,2)
    main.update(add or {})
    fields.update(replace or {})
    n = len(main)+1
    files = [fixture(folder/'main', 0, fields, main, n),
             fixture(folder/'aux', 1, {}, {ple_key:(30,4,7)}, n)]
    declaration = dict(full_files_verified=True,
                       files=[{k:f[k] for k in ('name','sha256','bytes')} for f in files[::-1]])
    raw = json.dumps(declaration).encode()
    (folder/'receipt.json').write_bytes(raw)
    return dict(receipt_sha256=sha256(raw).hexdigest(), full_hash_checked_this_run=True, files=files)


class Strata(unittest.TestCase):
    def test_pair_uses_bounded_reads(self):
        import io
        from unittest.mock import patch
        calls = []

        class Counted(io.FileIO):
            def readinto(self, buf):
                calls.append(len(buf))
                return super().readinto(buf)

            def read(self, n=-1):
                calls.append(n)
                return super().read(n)

        def opened(path, mode, buffering=-1):
            self.assertEqual(mode, 'rb')
            f = Counted(path, mode)
            return f if not buffering else io.BufferedReader(f, buffering if buffering > 0 else 8192)

        with TemporaryDirectory() as tmp:
            live = pair(Path(tmp))
            reference = strata_inputs(live)
            with patch.object(Path, 'open', opened):
                self.assertEqual(strata_inputs(live), reference)
            self.assertGreaterEqual(len(calls), 2)
            self.assertLessEqual(len(calls), 4)
            self.assertTrue(all(0 < size <= 1 << 20 for size in calls))

    def test_live_validator(self):
        try:
            from runtime.strata.local41 import validate_weight_receipt
        except ModuleNotFoundError as exc:
            if exc.name != 'runtime.strata':
                raise
            self.skipTest('Strata owner not in this build')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mock = pair(folder)
            paths = folder/'receipt.json', folder/'main', folder/'aux'
            live = validate_weight_receipt(*paths, True)
            self.assertEqual(live, mock)
            self.assertEqual(strata_inputs(live)['receipt_sha256'], mock['receipt_sha256'])
            self.assertRaises(ValueError, strata_inputs, validate_weight_receipt(*paths, False))
            paths[2].write_bytes(bytes(paths[2].stat().st_size))
            self.assertRaises(ValueError, validate_weight_receipt, *paths, True)

    def test_roles(self):
        with TemporaryDirectory() as tmp:
            for mtp in (0,1):
                receipt = pair(Path(tmp),mtp=mtp)
                result = strata_inputs(receipt)
                self.assertEqual([x['role'] for x in result['files']], ['model','ple'])
                for i, f in enumerate(receipt['files']):
                    self.assertEqual(f,{k:result['files'][i][k] for k in f})
                self.assertEqual([x['role'] for x in result['layers']], ['gdn','qsa'])
                self.assertEqual(result['layers'][0]['experts'],
                                 dict(gate='IQ1_M',up='IQ1_M',down='IQ3_S'))
                self.assertEqual(result['mtp'], [2] if mtp else [])
                self.assertEqual(extent('IQ1_M',(256,)),56)
            ids = Path(tmp)/'ids'
            ids.write_bytes(bytes(4))
            with self.assertRaisesRegex(ValueError, 'split'):
                prepare(Path(tmp)/'main', ids, model_sha256=receipt['files'][0]['sha256'],
                        input_sha256=sha256(bytes(4)).hexdigest(), route='cpu',prefix=1,width=1)

    def test_identity(self):
        with TemporaryDirectory() as tmp:
            original = pair(Path(tmp))
            for k in ('bytes', 'device', 'inode', 'mtime_ns', 'name', 'path', 'sha256'):
                bad = deepcopy(original)
                row = bad['files'][1]
                row[k] = row[k]+1 if type(row[k]) is int else 'unverified'
                self.assertRaises(ValueError, strata_inputs, bad)
            for changes in (dict(full_hash_checked_this_run=False),dict(receipt_sha256=''),
                            dict(files=original['files'][::-1]),dict(files=original['files'][:1]),
                            dict(files=original['files'][:1]*2)):
                self.assertRaises(ValueError, strata_inputs, original|changes)

    def test_geometry(self):
        with TemporaryDirectory() as tmp:
            for change in (dict(add={'blk.0.attn_gate':(30,256,32)}),
                           dict(add={'blk.0.indexer.q_proj':(30,256,16)}),
                           dict(add={'blk.0.ssm_out':(30,16,256)}),
                           dict(add={'blk.1.ffn_down_exps':(21,256,256,1)}),
                           dict(replace={'qwen4exp.nextn_predict_layers':0}),
                           dict(replace={'qwen4exp.expert_used_count':3}),
                           dict(replace={'general.architecture':'llama'}),
                           dict(ple_key='other')):
                self.assertRaises(ValueError, strata_inputs, pair(Path(tmp),**change))


if __name__ == '__main__':
    unittest.main()
