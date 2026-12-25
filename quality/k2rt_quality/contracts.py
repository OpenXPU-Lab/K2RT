# SPDX-License-Identifier: Apache-2.0
"""Frozen WikiText-2 raw test tokenization contracts. IDs are little-endian int32."""
CORPUS_BYTES = 1290590
CONTEXT = 512
SCORE_START = 256
SCORE_STOP = 511
MODELS = {'m': ('MiniCPM5-2B Q4_0',
       '52829c7474aef65d0aa4e6580e383849fe2e30b5f61f725aca2202a8d759a762',
       'ecda7259c8bc147fc36df19625b8b8453c297d86161fabbb3c91a073977c742e',
       286583,
       130560,
       0,
       42,
       '56d'),
 't': ('TinyLlama-1.1B Q4_0',
       'da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556',
       '33b53530da414eb12387213c448bc5c843906772bffc8f180b796ab5d0a110b9',
       338294,
       32000,
       1,
       22,
       '56d'),
 'l': ('Llama 2-7B Q4_0',
       '78b8f9777dd620ad29cd2cffb6653b17fa8a5b1fddc1b8821180d60eedd24d48',
       'f5dd3e72f588912bf7bb78efac746591df0d8577ebb4d03facca0a09765c83a8',
       335687,
       32000,
       1,
       32,
       '56b')}
MINI = {'chunk': 510,
 'logit': 400,
 'global_target': 261521,
 'shard_row': 1419,
 'vocab': 130560,
 'sequence': 'ecda7259c8bc147fc36df19625b8b8453c297d86161fabbb3c91a073977c742e',
 'corpus': '173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08',
 'q4': '52829c7474aef65d0aa4e6580e383849fe2e30b5f61f725aca2202a8d759a762',
 'protocol': 'f68cd9ff-ordinary-no-escape-c512-b512-ub512-nseq1-f16kv-faon-t4-tb4-no-warmup'}
F16 = "0ffba3682a853295566b98bc38c0ab755d6b2d91b994bc031ed727a08cfcdf25"
