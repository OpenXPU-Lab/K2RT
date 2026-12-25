# SPDX-License-Identifier: Apache-2.0
"""Header-only fixtures, never allocate weights or page data."""
from unittest import TestCase

from .capacity import cut_sizes
from .gguf_plan import align, plan
from .paged_deploy import describe


def fixture(layers=4,interval=2):
    fields = {"general.architecture":"qwen35","general.name":"sample"}
    fields.update({"qwen35."+k:v for k,v in {
        "block_count":layers,"context_length":262144,"full_attention_interval":interval,
        "ssm.state_size":128,"ssm.inner_size":6144,"ssm.group_count":16,
        "ssm.time_step_rank":48,"ssm.conv_kernel":4,"embedding_length":5120,
        "feed_forward_length":6144,"attention.head_count":24,"attention.head_count_kv":4,
        "attention.key_length":256,"attention.value_length":256}.items()})
    rows = []
    offset = 0
    def add(key,shape,kind=0):
        nonlocal offset
        rows.append(dict(name=key,shape=shape,type_id=kind,offset=offset))
        offset += (shape[0]//128*28 if kind==143 else shape[0]*4)*(shape[1] if len(shape)==2 else 1)
        offset = align(offset,32)
    add("token_embd.weight",[5120,128],143)
    for i in range(layers):
        key = f"blk.{i}."
        if (i+1)%interval:
            add(key+"ssm_conv1d.weight",[4,10240])
            add(key+"ssm_norm.weight",[128])
        else:
            for role in ("k","v"):
                add(key+"attn_"+role+".weight",[5120,1024],143)
    add("output_norm.weight",[5120])
    add("output.weight",[5120,128],143)
    return dict(version=3,header_sha256="f"*64,fields=fields,directory=rows,
                alignment=32,tensors=len(rows),data_offset=4096,size=4096+offset)


BUDGET = (1<<30,1<<30)
RESERVE = (64,128)


class Capacity(TestCase):
    def test_all_endpoints_against_direct_sums(self):
        for costs in ((1,2),(0,11,0,9),tuple(i*i for i in range(64))):
            expected = [(i,(19+sum(costs[:i]),23+sum(costs[i:])))
                        for i in range(1,len(costs))]
            self.assertEqual(list(cut_sizes(costs,19,23)),expected)

    def test_partition_is_independent_of_label(self):
        c = fixture()
        p = plan(c,257,BUDGET,RESERVE)
        self.assertEqual(p["kv_layers"],[1,3])
        self.assertEqual(p["storage_bytes"]["kv_q8_0"],4*512*32*34)
        self.assertEqual(p["storage_bytes"]["gdn_f32"],2*4*(3*10240+6144*128))
        self.assertTrue(p["fits"])
        c["fields"]["general.name"] = "unrelated"
        self.assertEqual(plan(c,257,BUDGET,RESERVE),dict(p,model="unrelated"))
        self.assertFalse(plan(c,257,(512,512),RESERVE)["fits"])

    def test_origin_and_replication(self):
        c = fixture()
        p = describe(c,(257,64),BUDGET,RESERVE,32)
        offsets = {t["name"]:4096+t["offset"] for t in c["directory"]}
        weights = {r["name"]:r["source"] for r in p["regions"] if r["kind"]=="weight"}
        self.assertEqual(weights,offsets)
        self.assertEqual(len(p["pages"]),4)
        self.assertEqual(sum(r["kind"]=="gdn_rollback" for r in p["regions"]),8)
        c["fields"]["qwen35.attention.head_count"] = 16
        with self.assertRaises(ValueError):
            describe(c,(257,),BUDGET,RESERVE,32)

    def test_wrong_metadata_is_not_a_generic_fallback(self):
        for patch in ({"general.architecture":"other"},{"qwen35.attention.recurrent_layers":[]},
                      {"qwen35.full_attention_interval":3},{"qwen35.ssm.group_count":15},
                      {"qwen35.attention.key_length":240},{"qwen35.context_length":256},
                      {"qwen35.block_count":1000000}):
            c = fixture()
            c["fields"].update(patch)
            with self.subTest(fields=patch),self.assertRaises(ValueError):
                plan(c,257,BUDGET,RESERVE)
        for patch in (dict(offset=0),dict(type_id=3),dict(name="other")):
            c = fixture()
            c["directory"][1].update(patch)
            with self.assertRaises(ValueError):
                plan(c,257,BUDGET,RESERVE)
