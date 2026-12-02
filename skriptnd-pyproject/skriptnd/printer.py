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

import _skriptnd as _sknd
import numpy as np
import re


def local_name(name):
    return name[name.rfind('.', 1) + 1:]


def split_scope(name):
    pos = name.rfind('.', 1)
    return name[:pos], name[pos+1:]


def valid_id(name):
    id = re.sub('[^~_0-9a-zA-Z]+', '_', name)
    if len(id) > 0 and id[0].isdigit():
        id = "__" + id
    return id


class Printer:

    def __init__(self, block_scopes=None):
        self._block_scopes = block_scopes

    def __call__(self, model, file=None):
        self._used_ids = {self._make_id(tensor.name) for tensor in model.tensors}
        self._next_shape_id = 0

        for graph in model.graphs:
            if not graph.parent:
                self._print_graph(graph, file=file)

    def _make_id(self, name):
        return valid_id(local_name(name))

    def _can_inline(self, tensor):
        return tensor.shape is not None and len(tensor.shape) == 0 and \
               tensor.value is not None and not isinstance(tensor.value, (np.ndarray, list))

    def _is_trivial_graph(self, graph):
        return len(graph.operations) == 1 and graph.operations[0].name == '='

    def _format_value(self, value):
        if value is None:
            return "~"  # null tensor or null shape
        elif isinstance(value, _sknd.Tensor):
            if self._can_inline(value):
                if isinstance(value.value, bool):
                    return "true" if value.value else "false"
                else:
                    return str(value.value)
            else:
                return self._make_id(value.name)
        elif isinstance(value, _sknd.TensorPack):
            if not value.name.startswith('.'):
                return self._make_id(value.name)
            else:
                return "[" + ", ".join(self._format_value(v) for v in value) + "]"
        elif isinstance(value, _sknd.Graph):
            return value.name
        elif isinstance(value, np.ndarray):
            return "[" + ", ".join(self._format_value(v.item()) for v in value.flat) + "]"
        elif isinstance(value, (list, tuple)):
            return "[" + ", ".join(self._format_value(v) for v in value) + "]"
        elif isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, str):
            return '"' + value + '"'
        else:
            return str(value)

    def _format_placeholder(self, x):
        text = x.id if x.id and not x.id.startswith('.') else '~'
        if x.max_value is not None:
            text += '|' + str(x.max_value)
        return text

    def _format_shape(self, shape):
        return "[" + ",".join(self._format_placeholder(s) if isinstance(s, _sknd.PlaceholderExpr) else
                              self._format_value(s)
                              for s in shape) + "]"

    def _format_param(self, name, dtype, shape, default=None, optional=False, packed=False, repeats=None):
        text = self._make_id(name) + ": "
        if optional:
            text += "optional "
        text += dtype.name.lower()
        if shape is not None:
            text += self._format_shape(shape)
        if packed:
            text += ".."
        if repeats is not None:
            text += "(" + str(repeats) + ")"
        if default is not None:
            text += " = " + self._format_value(default)
        return text

    def _format_result(self, result, repeats):
        if result is None:
            return "~"
        elif isinstance(result, _sknd.Tensor):
            return self._make_id(result.name)
        elif isinstance(result, _sknd.TensorPack):
            if not result.name.startswith('.'):
                id = self._make_id(result.name)
                return f"{id}..({repeats})" if repeats is not None else id
            else:
                return "[" + ", ".join(self._format_result(r, None) for r in result) + "]"
        elif isinstance(result, tuple):
            return ", ".join(self._format_result(r, repeats) for r in result)
        elif isinstance(result, list):
            return "[" + ", ".join(self._format_result(r, None) for r in result) + "]"
        else:
            assert False

    def _format_block(self, target):
        if len(target.operations) == 0:
            if len(target.inputs) == 1:
                return self._format_value(target.inputs[0])
            else:
                return '{ yield ' + ', '.join(self._format_value(input)
                                              for input in target.inputs) + '; }'
        elif self._is_trivial_graph(target):
            return self._format_value(target.inputs[0])
        else:
            if self._block_scopes is None:
                text = '{'
            elif self._block_scopes:
                label = self._make_id(target.name)
                text = label + ': {'
            else:
                text = 'public {'

            text += '\n'
            for op in target.operations:
                text += "\t\t\t"
                text += self._format_operation(op.outputs, op.name, op.dtypes.values(),
                                               op.attribs, op.inputs, op.internals, op.subgraphs) + ";\n"
            text += '\t\t\tyield ' + ', '.join(self._make_id(output.name) for output in target.outputs) + ';\n'
            text += '\t\t}'
            return text

    def _format_invocation(self, name, args=None, dtypes=None, attribs=None, alias=None, label=None):
        text = ""
        if label:
            text += label + ": "
        text += name
        if dtypes:
            text += "<" + ",".join(dtype.name.lower() for dtype in dtypes) + ">"
        if attribs and any(v is not None for k, v in attribs.items()):
            text += "{" + ", ".join(k + "=" + self._format_value(v) for k, v in attribs.items() if v is not None) + "}"
        if args is not None:
            text += "(" + ", ".join(self._format_value(a) for a in args) + ")"
        if alias:
            text += " as " + alias
        return text

    def _format_operation(self, results, name, dtypes, attribs, args, locals, subgraphs, alias=None):
        repeats = None
        if name == 'do':
            nvars = attribs['nvars']
            nscans = attribs['nscans']
            tensor_iters = args[nvars + nscans]
            expr_iters = attribs.get('iters')
            if expr_iters is not None and tensor_iters is not None:
                repeats = self._format_value(expr_iters)

        text = self._format_result(results, repeats)
        text += " = "

        if name == 'if':
            condition = args[0] or attribs.get('cond')
            then_branch = subgraphs[0]
            else_branch = subgraphs[1]
            text += (f"if {self._format_value(condition)} "
                     f"then {self._format_block(then_branch)} "
                     f"else {self._format_block(else_branch)}")
        elif name == 'do':
            body = subgraphs[0]
            nvars = attribs['nvars']
            nscans = attribs['nscans']
            cond = attribs.get('cond')
            iters = args[nvars + nscans] or attribs.get('iters')
            index = locals[nvars + nscans] if len(locals) > nvars + nscans else None
            condition = locals[cond] if cond is not None else None

            if nvars > 0:
                ids = [self._make_id(tensor.name) for tensor in locals[:nvars]]
                inits = args[:nvars]
                shapes = [f": {res.dtype.name.lower()}{self._format_shape(res.shape)}"
                          if res.shape is not None and init.shape is not None and
                             len(res.shape) != 0 and len(init.shape) == 0 else ''
                          for init, res in zip(args[:nvars], results[:nvars])]
                text += 'with '
                text += ', '.join(f'{id}{shape} = {self._format_value(value)}'
                                  for id, shape, value in zip(ids, shapes, inits))

            if nscans > 0:
                if nvars > 0:
                    text += ' '
                ids = [self._make_id(tensor.name) for tensor in locals[nvars:nvars+nscans]]
                scans = args[nvars:nvars+nscans]
                text += 'for '
                text += ', '.join(f'{id} : {self._format_value(value)}' for id, value in zip(ids, scans))

            if condition:
                if nvars > 0 or nscans > 0:
                    text += ' '
                text += 'while ' + self._format_value(condition)

            if nvars > 0 or nscans > 0 or condition:
                text += ' '
            text += 'do'

            if index is not None or iters is not None:
                text += '..('
                if index is not None:
                    text += self._make_id(index.name) + ' -> '
                if iters is not None:
                    text += self._format_value(iters)
                text += ')'

            text += ' ' + self._format_block(body)

        elif name == '=':    # assignment
            text += self._format_value(args[0])
        else:
            text += self._format_invocation(name, args, dtypes, attribs, alias)

        return text

    def _print_graph(self, graph, file):
        print("graph " + self._make_id(graph.name) + " {", file=file)

        print("\t@input {", file=file)
        for input in graph.inputs:
            packed = isinstance(input, _sknd.TensorPack)
            repeats = len(input) if packed else None
            param = self._format_param(input.name, input.dtype, input.shape, packed=packed, repeats=repeats)
            print("\t\t" + param + ";", file=file)
        print("\t}", file=file)

        print("\t@output {", file=file)
        for output in graph.outputs:
            packed = isinstance(output, _sknd.TensorPack)
            repeats = len(output) if packed else None
            shape = [None if isinstance(s, _sknd.Expr) and self._references_outside(s, graph.inputs) else s
                     for s in output.shape]
            param = self._format_param(output.name, output.dtype, shape, packed=packed, repeats=repeats)
            print("\t\t" + param + ";", file=file)
        print("\t}", file=file)

        variables = list(graph.variables)
        constants = list(tensor for tensor in graph.constants if not self._can_inline(tensor))

        if len(constants) > 0:
            print("\t@constant {", file=file)
            for tensor in constants:
                print("\t\t" + self._format_param(tensor.name, tensor.dtype, tensor.shape,
                                                  default=tensor.value) + ";", file=file)
            print("\t}", file=file)

        if len(variables) > 0:
            print("\t@variable {", file=file)
            for tensor in variables:
                print("\t\t" + self._format_param(tensor.name, tensor.dtype, tensor.shape) + ";", file=file)
            print("\t}", file=file)

        print("\t@compose {", file=file)
        for op in graph.operations:
            print("\t\t" + self._format_operation(op.outputs, op.name, op.dtypes.values(), op.attribs, op.inputs, op.internals, op.subgraphs)
                  + ";", file=file)
        print("\t}", file=file)

        internals = {tensor for op in graph.operations for tensor in op.internals}
        if any(tensor.quant for tensor in graph.tensors):
            print("\t@quantize {", file=file)
            for tensor in graph.tensors:
                if tensor.quant and not (tensor.is_constant and self._can_inline(tensor)) and not tensor in internals:
                    op_name = tensor.quant['op-name']
                    attribs = {key: value for key, value in tensor.quant.items() if key != 'op-name'}
                    invocation = self._format_invocation(name=op_name, attribs=attribs)
                    print(f"\t\t{self._make_id(tensor.name)}: {invocation};", file=file)
            print("\t}", file=file)

        print("}\n", file=file)

    def _references_outside(self, expr, tensors):
        from . import recursive_enumerate_expr
        for x in recursive_enumerate_expr(expr, follow_references=True):
            if isinstance(x, _sknd.ShapeAccess) and x.tensor not in tensors:
                return True
            elif isinstance(x, _sknd.SizeAccess) and x.pack not in tensors:
                return True
        return False


def print_model(model, file=None, block_scopes=None):
    printer = Printer(block_scopes=block_scopes)
    printer(model, file)
