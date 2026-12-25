"""Offline positive and mutation controls for partition.py. No XRE calls."""
import copy
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH
from partition import partition


def init(g, name):
    return next(t for t in g.initializer if t.name == name)


def main(model_path, library):
    model = onnx.load(model_path, load_external_data=False)
    mutations = {}

    def change(name):
        v = copy.deepcopy(model)
        mutations[name] = v
        return v.graph

    change('overload').node[0].overload = 'custom'
    change('local_function')
    mutations['local_function'].functions.append(
        H.make_function('custom', 'Identity', ['X'], ['Y'],
                        [H.make_node('Identity', ['X'], ['Y'])], [H.make_opsetid('',21)]))
    change('training')
    mutations['training'].training_info.add()
    change('ir')
    mutations['ir'].ir_version = 11
    change('opset')
    mutations['opset'].opset_import[0].version = 20
    change('duplicate_input').input.append(copy.deepcopy(model.graph.input[0]))
    change('hidden_result').output.append(H.make_tensor_value_info('hidden', T.INT8, [1,64]))
    change('acc_shape').value_info.append(H.make_tensor_value_info('acc', T.INT8, [1,3]))
    change('input_shape').input[0].type.tensor_type.shape.dim[1].dim_param = 'unknown'
    change('output_type').output[0].type.tensor_type.elem_type = T.FLOAT
    change('overridable').input.append(H.make_tensor_value_info('packed', T.INT4, [64,64]))
    change('input_constant').initializer.append(NH.from_array(np.zeros((1,64),np.int8),'pixels'))
    change('unused_initializer').initializer.append(H.make_tensor('unused', T.FLOAT, [], [1.]))
    change('identity_transpose').node[2].attribute[0].ints[:] = [0,1]
    change('wrong_rounding').node[7].op_type = 'Abs'
    change('unsupported_axis').node[0].attribute.append(H.make_attribute('axis',0))
    change('zero_in_matmul').node[3].input.append('zero')
    init(change('external'), 'packed').external_data.add(key='location',value='not-a-file')
    init(change('segment'), 'packed').segment.begin = 0
    init(change('short'), 'packed').raw_data = bytes(2047)
    init(change('flat'), 'packed').dims[:] = [4096]
    init(change('head_layout'), 'b').dims[:] = [64,32]
    init(change('zero_type'), 'zero').data_type = T.UINT4
    init(change('zero_padding'), 'zero').raw_data = bytes([0xf0])
    init(change('zero_length'), 'zero').raw_data = bytes(2)
    init(change('scalar_as_vector'), 'zero').dims[:] = [1]
    for factor in (0, -1, 38.5, 160, float('inf'), float('nan')):
        init(change(f'scale_{factor}'),'scale').CopyFrom(NH.from_array(np.array(factor,np.float32),'scale'))
    for name, mutated in mutations.items():
        try:
            partition(mutated,'native',library)
        except (ValueError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError):
            print('rejected', name)
            continue
        raise AssertionError('mutation accepted: '+name)
    # Test both signed and unsigned nibbles with a nonzero zero point.
    # Alternate extrema across rows and byte boundaries to expose sign,
    # nibble-order or layout mistakes that a same-sign matrix would hide.
    for dtype,zero in ((T.INT4,-1),(T.UINT4,8)):
        v=copy.deepcopy(model)
        g=v.graph
        codes=(np.arange(4096,dtype=np.int32)*7+3)%16
        values=np.where(codes>=8,codes-16,codes) if dtype==T.INT4 else codes
        expected=((values-zero)*15).astype(np.int8).reshape(64,64)
        packed=(codes[::2] | (codes[1::2]<<4)).astype(np.uint8).tobytes()
        init(g,'packed').CopyFrom(H.make_tensor('packed',dtype,[64,64],packed,raw=True))
        init(g,'zero').CopyFrom(H.make_tensor('zero',dtype,[],bytes([zero & 15]),raw=True))
        init(g,'scale').CopyFrom(NH.from_array(np.array(15,np.float32),'scale'))
        for route in ('native','hal'):
            p=partition(v,route,library)
            np.testing.assert_array_equal(NH.to_array(p.graph.initializer[0]),expected)
            assert len(p.graph.node)==1 and p.graph.node[0].attribute[0].i==int(route=='hal')
    print('PASS',len(mutations),'mutations, INT4/UINT4 nonzero zero points, two routes')


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(*map(Path,sys.argv[1:]))
