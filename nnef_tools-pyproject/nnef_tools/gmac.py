# Copyright (c) 2017-2025 The Khronos Group Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from functools import reduce
from collections.abc import Sequence


def _volume(shape):
    return reduce(lambda x, y: x * y, shape, 1)


def _is_dynamic(size):
    if isinstance(size, Sequence):
        return any(not isinstance(item, int) for item in size)
    else:
        return not isinstance(size, int)


def _count_macs_nnef(op, args):
    if len(op.inputs) == 0 or len(op.outputs) == 0:
        return 0
    
    input_volume = _volume(op.inputs[0].shape)
    output_volume = _volume(op.outputs[0].shape)

    if op.type in ['conv', 'deconv']:
        volume = input_volume if op.type == 'deconv' else output_volume
        filter_shape = op.inputs[1].shape
        return volume * _volume(filter_shape[1:])
    elif op.type in ['separable_conv', 'separable_deconv']:
        volume = input_volume if op.type == 'separable_deconv' else output_volume
        filter_shape = op.inputs[1].shape
        inter_channels = filter_shape[0]
        inter_volume = output_volume / op.outputs[0].shape[1] * inter_channels if op.type == 'separable_deconv' else \
                        input_volume / op.inputs[0].shape[1] * inter_channels
        return inter_volume * _volume(filter_shape[2:]) + volume * inter_channels
    elif op.type == 'linear':
        filter_shape = op.inputs[1].shape
        return output_volume * filter_shape[-1]
    elif op.type == 'matmul':
        filter_shape = op.inputs[1].shape
        return output_volume * (filter_shape[-1] if op.attribs['transposeB'] else filter_shape[-2])
    elif args.include_pooling:
        if op.type in ['max_pool', 'avg_pool', 'rms_pool', 'max_pool_with_index', 'box', 'debox']:
            volume = input_volume if op.type == 'debox' else output_volume
            kernel_size = op.attribs['size']
            return volume * _volume(kernel_size)
    elif args.include_upsampling:
        if op.type == 'multilinear_upsample':
            factor = op.attribs['factor']
            method = op.attribs['method']
            if method == 'symmetric':
                kernel_size = [2 * f - f % 2 for f in factor]
            elif method == 'asymmetric':
                kernel_size = [2 * f - 1 for f in factor]
            else:
                kernel_size = factor
            return input_volume * _volume(kernel_size)
    elif args.include_normalization:
        if op.type in ['local_response_normalization', 'local_mean_normalization',
                       'local_variance_normalization', 'local_contrast_normalization']:
            kernel_size = op.attribs['size']
            return output_volume * _volume(kernel_size)
        elif op.type in ['l1_normalization', 'l2_normalization', 'batch_normalization']:
            return output_volume
    elif args.include_reduction:
        if op.type in ['sum_reduce', 'max_reduce', 'min_reduce',
                       'mean_reduce', 'all_reduce', 'any_reduce']:
            return input_volume

    return 0


def _count_macs_sknd(op, args):
    if len(op.inputs) == 0 or len(op.outputs) == 0:
        return 0

    input_shape = op.inputs[0].shape
    output_shape = op.outputs[0].shape

    if op.type == 'nn.conv':
        filter_shape = op.inputs[1].shape
        return _volume(output_shape) * _volume(filter_shape[1:])
    elif op.type == 'nn.deconv':
        filter_shape = op.inputs[1].shape
        return _volume(input_shape) * _volume(filter_shape[1:])
    elif op.type == 'nn.linear':
        filter_shape = op.inputs[1].shape
        return _volume(output_shape) * filter_shape[-1]
    elif op.type == 'linalg.matmul':
        filter_shape = op.inputs[1].shape
        return _volume(output_shape) * (filter_shape[-1] if op.attribs['transB'] else filter_shape[-2])
    elif args.include_pooling:
        if op.type in ['nn.max_pool', 'nn.sum_pool', 'nn.avg_pool', 'nn.rms_pool', 'nn.lp_pool']:
            kernel_size = op.attribs['size']
            return _volume(input_shape) * _volume(kernel_size)
    elif args.include_upsampling:
        if op.type == 'image.linear_upsample':
            factor = op.attribs['factor']
            symmetric = op.attribs['symmetric']
            kernel_size = [2 * f - f % 2 for f in factor] if symmetric else [2 * f - 1 for f in factor]
            return _volume(input_shape) * _volume(kernel_size)
    elif args.include_resizing:
        if op.type in ['image.resize', 'image.rescale'] and op.attribs['mode'] == 'LINEAR':
            factor = op.attribs['factor']
            dims = len(factor)
            return _volume(input_shape) * (2 ** dims)
    elif args.include_normalization:
        if op.type in ['nn.local_response_norm']:
            kernel_size = op.attribs['size']
            return _volume(output_shape) * _volume(kernel_size)
        elif op.type in ['nn.l1_norm', 'nn.l2_norm', 'nn.batch_norm', 'nn.mean_variance_norm']:
            return _volume(output_shape)
    elif args.include_reduction:
        if op.type in ['math.sum_reduce', 'math.max_reduce', 'math.min_reduce',
                       'math.mean_reduce', 'math.all_reduce', 'math.any_reduce']:
            return _volume(output_shape)

    return 0


def get_custom_shapes(module_names):
    import importlib

    CUSTOM_SHAPES = "CUSTOM_SHAPES"

    shapes = {}
    for module_name in module_names:
        module = importlib.import_module(module_name)
        if hasattr(module, CUSTOM_SHAPES):
            shapes.update(getattr(module, CUSTOM_SHAPES))

    return shapes


def main(args):
    model = None
    if args.format == 'nnef':
        from .io.nnef import Reader
        custom_shapes = get_custom_shapes(args.custom_shapes) if args.custom_shapes is not None else None
        reader = Reader(infer_shapes=True, custom_shapes=custom_shapes)
        try:
            model = reader(args.model)
        except IOError as e:
            print("Failed to read model: " + str(e))
            return -1
    elif args.format == 'sknd':
        from .io.sknd import Reader
        reader = Reader()
        try:
            attribs = eval(args.input_shapes) if args.input_shapes else None
        except Exception as e:
            print("Error evaluating 'input-shapes' argument: " + str(e))
            return -1
        try:
            model = reader(args.model, attribs=attribs)
        except IOError as e:
            print("Failed to read model: " + str(e))
            return -1

    if any(_is_dynamic(s) for graph in model.graphs for tensor in graph.tensors for s in tensor.shape):
        print("Model contains dynamic shapes therefore GMACs cannot be calculated")
        return -1

    macs = 0
    for graph in model.graphs:
        for op in graph.operations:
            if args.format == 'nnef':
                macs += _count_macs_nnef(op, args)
            elif args.format == 'sknd':
                macs += _count_macs_sknd(op, args)

    volume = 0
    for graph in model.graphs:
        for tensor in graph.tensors:
            if tensor.size is None:
                volume += _volume(tensor.shape)

    gmacs = macs / 1000 / 1000 / 1000
    mbytes = volume * 4 / 1000 / 1000
    print('GMACs = {}'.format(gmacs))
    print('Total memory in Mbytes (supposing float32) = {}'.format(mbytes))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str,
                        help='The model to visualize')
    parser.add_argument('--format', type=str, required=True, choices=['nnef', 'nnef2', 'sknd'],
                        help='The format of the model')
    parser.add_argument('--include-pooling', action='store_true',
                        help='Whether to include pooling operations in the calculation')
    parser.add_argument('--include-upsampling', action='store_true',
                        help='Whether to include (linear) upsampling operations in the calculation')
    parser.add_argument('--include-resizing', action='store_true',
                        help='Whether to include (linear) resizing operations in the calculation')
    parser.add_argument('--include-normalization', action='store_true',
                        help='Whether to include normalization operations in the calculation')
    parser.add_argument('--include-reduction', action='store_true',
                        help='Whether to include reduction operations in the calculation')
    parser.add_argument('--custom-shapes', type=str, nargs='+',
                        help='Module(s) containing custom shape inference code (when converting to NNEF)')
    parser.add_argument('--input-shapes', type=str,
                        help='Dictionary of dynamic input-shapes to be fixed to static values')
    args = parser.parse_args()

    if args.format == 'nnef2':
        args.format = 'sknd'

    exit(main(args))
