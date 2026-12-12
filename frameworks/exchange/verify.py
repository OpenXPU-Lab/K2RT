"""Exercise one Rust owner and two actual CPU frameworks in a mock-only container."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .frontends import to_ort_cpu, to_torch_cpu
from .sdk import Exchange, Layout, SdkError

_COUNTERS = ("allocations", "releases", "destroys", "uploads", "downloads", "launches", "waits",
             "live_views", "peak_views", "published_views", "retired_views", "capabilities")


def _failed(fn, *, status=None, message=None):
    try:
        fn()
    except (SdkError, ValueError) as exc:
        if status is not None and getattr(exc, "status", None) != status:
            raise
        if message is not None and message not in str(exc):
            raise
        return str(exc)
    raise AssertionError("negative control unexpectedly succeeded")


def _link(fixture):
    ptr, u64, i32 = C.c_void_p, C.c_uint64, C.c_int32
    for name, args, result in (
        ("fixture_open", [C.c_uint32], ptr), ("fixture_owner", [ptr], ptr),
        ("fixture_buffer", [ptr], u64), ("fixture_drop_producer", [ptr], i32),
        ("fixture_try_write", [ptr], i32),
        ("fixture_close_owner", [ptr], i32), ("fixture_counts", [ptr, C.POINTER(u64)], None),
        ("fixture_free", [ptr], None),
    ):
        fn = getattr(fixture, name)
        fn.argtypes, fn.restype = args, result

    def counts(handle):
        raw = (u64 * len(_COUNTERS))()
        fixture.fixture_counts(handle, raw)
        return dict(zip(_COUNTERS, raw, strict=True))

    return counts


def _ort_graph(ort, value, expected):
    import numpy as np
    from onnx import TensorProto, checker, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    graph = helper.make_graph([helper.make_node("Neg", ["x"], ["y"])], "exchange", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    session.disable_fallback()
    assert session.get_providers() == ["CPUExecutionProvider"]
    result, = session.run_with_ort_values(["y"], {"x": value})
    np.testing.assert_array_equal(result.numpy(), -expected)
    return result.numpy().tolist()


def verify(core_path, mock_path, fixture_path):
    import numpy as np
    import onnxruntime as ort
    import torch

    torch.set_num_threads(1)
    assert torch.__version__ == "2.11.0+cpu" and torch.version.cuda is None
    assert ort.__version__ == "1.23.2"
    core = C.CDLL(str(core_path.resolve(strict=True)))
    fixture = C.CDLL(str(fixture_path.resolve(strict=True)))
    counts = _link(fixture)
    owner_zero, owner_one = fixture.fixture_open(0), fixture.fixture_open(1)
    exchange = Exchange(core, fixture.fixture_owner(owner_zero))
    other = Exchange(core, fixture.fixture_owner(owner_one))
    buffer_id = fixture.fixture_buffer(owner_zero)
    layout = Layout.of(5, (2, 3), offset=8)
    expected = np.array([[1.25, -2.5, 3.75], [4.0, -6.0, 8.5]], dtype=np.float32)
    rejection = {}
    with exchange.borrow(buffer_id, layout) as producer, producer.retain() as a, producer.retain() as b:
        rejection["no_implicit_torch_copy"] = _failed(lambda: to_torch_cpu(a), message="copy_to_host")
        rejection["no_implicit_ort_copy"] = _failed(lambda: to_ort_cpu(b), message="copy_to_host")
        rejection["foreign_owner"] = _failed(lambda: other.borrow(buffer_id, layout), status=-1)
        with ThreadPoolExecutor(1) as threads:
            rejection["wrong_thread"] = threads.submit(_failed, a.metadata, status=-4).result()

        with exchange.borrow(buffer_id, Layout.of(5, (2, 3), (-12, 4), offset=20)) as backwards:
            assert backwards.metadata().strides == (-12, 4)
            rejection["strided_cpu"] = _failed(lambda: to_torch_cpu(backwards, copy_to_host=True),
                                               message="C-contiguous")
        with exchange.borrow(buffer_id, Layout.of(4, (2, 3), offset=8)) as bf16:
            rejection["bf16_cpu"] = _failed(lambda: to_ort_cpu(bf16, copy_to_host=True), message="dtype")
        with exchange.borrow(buffer_id, Layout.of(5, (0, 3), offset=64)) as empty:
            result = to_torch_cpu(empty, copy_to_host=True)
            assert result.d2h_bytes == 0 and tuple(result.tensor.shape) == (0, 3)
            result = to_ort_cpu(empty, copy_to_host=True)
            assert result.d2h_bytes == 0 and result.tensor.shape() == [0, 3]
        assert counts(owner_zero)["downloads"] == 0
        blocked_write_status = fixture.fixture_try_write(owner_zero)
        assert blocked_write_status == -3

        assert a.metadata() == b.metadata() == producer.metadata()
        metadata = asdict(a.metadata())
        tokens = [int(view._token.value) for view in (producer, a, b)]
        assert len(set(tokens)) == 3
        assert fixture.fixture_drop_producer(owner_zero) == 0
        producer.close()
        assert counts(owner_zero)["live_views"] == 2
        assert fixture.fixture_close_owner(owner_zero) == -3

        torch_import = to_torch_cpu(a, copy_to_host=True)
        ort_import = to_ort_cpu(b, copy_to_host=True)
        assert torch_import.d2h_bytes == ort_import.d2h_bytes == expected.nbytes
        assert torch_import.shares_host_snapshot and ort_import.shares_host_snapshot
        assert ort_import.tensor.device_name() == "cpu" and torch_import.tensor.device.type == "cpu"
        np.testing.assert_array_equal(torch_import.tensor.numpy(), expected)
        np.testing.assert_array_equal(ort_import.tensor.numpy(), expected)
        torch_result = torch.neg(torch_import.tensor).tolist()
        ort_result = _ort_graph(ort, ort_import.tensor, expected)
        np.testing.assert_array_equal(torch_result, -expected)
        assert torch_result == ort_result
        torch_import.tensor[0, 0] = 99
        np.testing.assert_array_equal(ort_import.tensor.numpy(), expected)
        a.close()
        assert counts(owner_zero)["releases"] == 0
        assert b.metadata().dtype == 5
    open_counts = counts(owner_zero)
    assert open_counts["published_views"] == open_counts["retired_views"] == 6
    assert open_counts["live_views"] == 0 and open_counts["peak_views"] == 4
    assert open_counts["allocations"] == open_counts["releases"] == 1
    assert open_counts["uploads"] == 1 and open_counts["downloads"] == 2 and open_counts["launches"] == 0
    assert fixture.fixture_close_owner(owner_zero) == 0
    closed_counts = counts(owner_zero)
    assert closed_counts["destroys"] == 1
    assert fixture.fixture_drop_producer(owner_one) == 0
    assert fixture.fixture_close_owner(owner_one) == 0
    peer_counts = counts(owner_one)
    assert peer_counts["allocations"] == peer_counts["releases"] == peer_counts["destroys"] == 1
    assert peer_counts["downloads"] == peer_counts["launches"] == 0
    for handle in (owner_zero, owner_one):
        fixture.fixture_free(handle)
    assert torch_import.tensor[0, 0].item() == 99
    np.testing.assert_array_equal(ort_import.tensor.numpy(), expected)
    metadata.pop("owner")
    return dict(
        backend="Rust K2RT ABI 1.0 with CPU-only SDK mock",
        hardware_executed=False, same_owner_and_buffer=True, distinct_consumer_tokens=True,
        metadata=metadata, upstream=dict(torch=torch.__version__, onnxruntime=ort.__version__),
        peer_after_close=peer_counts, owner_before_close=open_counts, owner_after_close=closed_counts,
        torch=dict(d2h_bytes=torch_import.d2h_bytes, device="cpu",
                   shares_host_snapshot=torch_import.shares_host_snapshot, output=torch_result),
        onnxruntime=dict(d2h_bytes=ort_import.d2h_bytes, provider="CPUExecutionProvider",
                         shares_host_snapshot=ort_import.shares_host_snapshot, output=ort_result),
        transfers_total_bytes=torch_import.d2h_bytes + ort_import.d2h_bytes,
        device_zero_copy=False, copyless_consumer_borrow=True,
        blocked_write_status=blocked_write_status, rejected=rejection,
        libraries={p.name: sha256(p.read_bytes()).hexdigest() for p in (core_path, mock_path, fixture_path)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("mock", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = verify(args.core, args.mock, args.fixture)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
