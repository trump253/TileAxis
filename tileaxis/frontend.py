"""Translate a pure Python expression kernel into a typed SSA tile program."""
import ast
from dataclasses import dataclass
import inspect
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
        if isinstance(node, ast.BinOp):
            op = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div'}.get(type(node.op))
            if op:
                args = [expr(node.left), expr(node.right)]
                a, b = [values[i].shape for i in args]
                # Scalars and row vectors broadcast along the leading dimension.
                if a and b and a != b and not (len(a) != len(b) and a[-1] == b[-1]):
                    raise ValueError(f'incompatible tile shapes {a} and {b}')
                return emit(op, args, max((a, b), key=len))
        raise ValueError(f'unsupported DSL expression at line {node.lineno}: {ast.unparse(node)}')

    for index, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            names[stmt.targets[0].id] = expr(stmt.value)
        elif isinstance(stmt, ast.Return) and index == len(tree.body) - 1:
            return Program(function.__name__, values, expr(stmt.value))
        else:
            raise ValueError(f'expected an assignment or final return at line {stmt.lineno}')
    raise ValueError('kernel requires a return value')
