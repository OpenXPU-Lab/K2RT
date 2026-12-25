# SPDX-License-Identifier: Apache-2.0
"""Validate the prepared attention graph before importing Torch or uploading data."""
from compiler.portfolio import check
from compiler.v04 import attention20 as attn
from tensor.kl1_paged13.contract import PAGE


def torch_forward(resident, prepared, q, k, v, metadata):
    """Eager PyTorch inference adapter for the reviewed public page format."""
    request = resident.request
    shape = request.shape
    check(isinstance(prepared, attn.Prepared) and prepared.request == request, "prepared PyTorch attention request or contract differs")
    pd = resident.body[0].owner
    expected_chain = attn.lower(pd, request, prepared.arm, resident.body, resident.native.extents)

    def abi(command):
        kernel = command.kernel
        return (command.owner, command.arguments, kernel.symbol, kernel.signature, kernel.kinds, kernel.cluster_count,
                kernel.core_count, kernel.capabilities, kernel.pointer_alignment)

    check(len(prepared.commands) == len(expected_chain) and prepared.commands[-1] == expected_chain[-1]
          and all(abi(got) == abi(want) for got, want in zip(prepared.commands[:-1], expected_chain[:-1], strict=True)),
          "attention prepared graph differs from the PyTorch buffer ABI")
    import torch
    expected = ((shape.queries, attn.SLOTS, request.width),
                (shape.kv_heads, shape.pool, PAGE, request.width),
                (shape.kv_heads, shape.pool, PAGE, request.width), (shape.spans[3] // 4,))
    args = (q, k, v, metadata)
    for tensor, dims, dtype in zip(args, expected, (torch.float32,) * 3 + (torch.int32,), strict=True):
        check(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and tensor.layout == torch.strided
              and tensor.dtype == dtype and tuple(tensor.shape) == dims and tensor.is_contiguous()
              and not tensor.requires_grad, "attention needs contiguous CPU inference tensors in the page ABI")
    resident.upload(tuple(tensor.numpy().tobytes() for tensor in args))
    raw = resident.output(prepared)
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(expected[0])
