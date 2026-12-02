"""Translate a pure Python expression kernel into a typed SSA tile program."""
import ast
from dataclasses import dataclass
import inspect
from . import language
import textwrap


@dataclass(frozen=True)
class Value:
    op: str
    args: tuple
    shape: tuple[int, ...]
    dtype: str


@dataclass
class Program:
    name: str
    values: list[Value]
    result: int

    def used_values(self):
        live = {self.result}
        for i in reversed(range(len(self.values))):
            value = self.values[i]
            if i in live and value.op not in ('input', 'const'):
                live.update(value.args)
        return live

    def dump(self):
        return '\n'.join(f'%{i} = {v.op}{v.args} : {v.shape} {v.dtype}'
                         for i, v in enumerate(self.values)) + f'\nreturn %{self.result}\n'


def trace(function, specs):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    params = list(inspect.signature(function).parameters)
    if len(specs) != len(params):
        raise TypeError(f'expected {len(params)} inputs, got {len(specs)}')
    values = [Value('input', (i,), shape, dtype) for i, (shape, dtype) in enumerate(specs)]
    names = {name: i for i, name in enumerate(params)}

    def emit(op, args, shape, dtype='f32'):
        values.append(Value(op, tuple(args), shape, dtype))
        return len(values) - 1

    def expr(node):
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return emit('const', (float(node.value),), ())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            op = node.func.id
            if op == 'unpack_w4' and len(node.args) == 2 and function.__globals__.get(op) is language.unpack_w4:
                args = tuple(expr(n) for n in node.args)
                q, scales = (values[i] for i in args)
                if not (q.op == scales.op == 'input' and q.dtype == 'i32' and scales.dtype == 'f16'
                        and len(q.shape) == len(scales.shape) == 2 and q.shape[1] == scales.shape[1]):
                    raise ValueError('unpack_w4 expects packed i32 and f16 scales in [rows,N]')
                k = 8 * q.shape[0]
                if k not in (64*scales.shape[0], 128*scales.shape[0]):
                    raise ValueError('expected complete K-groups of 64 or 128')
                return emit(op, args, (k, q.shape[1]), 'f16')
            if op == 'dot' and len(node.args) == 2 and function.__globals__.get(op) is language.dot:
                args = tuple(expr(n) for n in node.args)
                a, b = (values[i] for i in args)
                if not (a.op == 'input' and b.op in ('input', 'unpack_w4') and a.dtype == b.dtype == 'f16'
                        and len(a.shape) == len(b.shape) == 2 and a.shape[1] == b.shape[0]):
                    raise ValueError('dot expects two FP16 matrices with matching K')
                return emit(op, args, (a.shape[0], b.shape[1]))
            if op in ('width', 'sum_row', 'max_row', 'rsqrt', 'exp') and len(node.args) == 1:
                if function.__globals__.get(op) is not getattr(language, op):
                    raise ValueError(f'unbound DSL primitive {op}')
                arg = expr(node.args[0])
                shape = values[arg].shape
                if op == 'width' and shape:
                    return emit('const', (float(shape[-1]),), ())
                if op in ('sum_row', 'max_row'):
                    if len(shape) != 2:
                        raise ValueError('row reduction expects a matrix')
                    return emit(op, [arg], (shape[0], 1))
                if op in ('exp', 'rsqrt'):
                    return emit(op, [arg], shape)
        if isinstance(node, ast.BinOp):
            op = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div'}.get(type(node.op))
            if op:
                args = [expr(node.left), expr(node.right)]
                a, b = [values[i].shape for i in args]
                dims = max(len(a), len(b))
                pairs = list(zip((1,) * (dims-len(a)) + a, (1,) * (dims-len(b)) + b))
                if any(x != y and x != 1 and y != 1 for x, y in pairs):
                    raise ValueError(f'incompatible tile shapes {a} and {b}')
                return emit(op, args, tuple(max(x, y) for x, y in pairs))
        raise ValueError(f'unsupported DSL expression at line {node.lineno}: {ast.unparse(node)}')

    for index, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            names[stmt.targets[0].id] = expr(stmt.value)
        elif isinstance(stmt, ast.Return) and index == len(tree.body) - 1:
            return Program(function.__name__, values, expr(stmt.value))
        else:
            raise ValueError(f'expected an assignment or final return at line {stmt.lineno}')
    raise ValueError('kernel requires a return value')
