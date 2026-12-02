"""Map contiguous tiles to GPU blocks and lanes, emitting upstream MLIR."""
from math import prod


class Builder:
    def __init__(self):
        self.lines = []
        self.serial = 0

    def value(self, expression):
        name = f'%v{self.serial}'
        self.serial += 1
        self.lines.append(f'{name} = {expression}')
        return name

    def index(self, value):
        return self.value(f'arith.constant {value} : index')

    def gpu_module(self, name, types, threads):
        args = ', '.join(f'%p{i}: {t}' for i, t in enumerate(types))
        block = f'array<i32: {threads}, 1, 1>'
        body = '\n'.join('      ' + line for line in self.lines)
        return (f'module {{\n  gpu.module @device {{\n    gpu.func @{name}({args}) kernel '
                f'attributes {{known_block_size = {block}}} {{\n{body}\n      gpu.return\n    }}\n  }}\n}}\n')


def memref(shape, dtype):
    return f'memref<{prod(shape)}x{dtype}>'


def lower(program):
    inputs = [v for v in program.values if v.op == 'input']
    result = program.values[program.result]
    shape = result.shape
    if not shape:
        raise ValueError('a kernel must return a tile')
    types = [memref(v.shape, v.dtype) for v in inputs] + [memref(shape, result.dtype)]
    b = Builder()
    block = b.value('gpu.block_id x')
    lane = b.value('gpu.thread_id x')
    threads = 128
    base = b.value(f'arith.muli {block}, {b.index(threads)} : index')
    pos = b.value(f'arith.addi {base}, {lane} : index')
    limit = b.index(prod(shape))
    valid = b.value(f'arith.cmpi ult, {pos}, {limit} : index')
    b.lines.append(f'scf.if {valid} {{')
    regs = []
    for v in program.values:
        if v.op == 'input':
            i, = v.args
            idx = pos if v.shape == shape else b.value(f'arith.remui {pos}, {b.index(v.shape[-1])} : index')
            reg = b.value(f'memref.load %p{i}[{idx}] : {types[i]}')
        elif v.op == 'const':
            reg = b.value(f'arith.constant {v.args[0]:.12e} : f32')
        else:
            left, right = (regs[i] for i in v.args)
            reg = b.value(f'arith.{v.op}f {left}, {right} : f32')
        regs.append(reg)
    b.lines += [f'memref.store {regs[program.result]}, %p{len(inputs)}[{pos}] : {types[-1]}', '}']
    return b.gpu_module(program.name, types, threads), ((prod(shape)+threads-1)//threads, 1, 1), threads
