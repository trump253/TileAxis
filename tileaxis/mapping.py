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

    def gpu_module(self, name, types, threads, scratch=""):
        args = ', '.join(f'%p{i}: {t}' for i, t in enumerate(types))
        block = f'array<i32: {threads}, 1, 1>'
        body = '\n'.join('      ' + line for line in self.lines)
        return (f'module {{\n  gpu.module @device {{\n    gpu.func @{name}({args}) {scratch}kernel '
                f'attributes {{known_block_size = {block}}} {{\n{body}\n      gpu.return\n    }}\n  }}\n}}\n')


def memref(shape, dtype):
    return f'memref<{prod(shape)}x{dtype}>'


def arithmetic(b, op, args):
    if op == 'exp':
        scale = b.value('arith.constant 1.4426950408889634 : f32')
        power = b.value(f'arith.mulf {args[0]}, {scale} : f32')
        return b.value(f'nvvm.inline_ptx "ex2.approx.ftz.f32 $0, $1;" ro({power} : f32) -> f32')
    if op == 'rsqrt':
        return b.value(f'nvvm.inline_ptx "rsqrt.approx.f32 $0, $1;" ro({args[0]} : f32) -> f32')
    return b.value(f'arith.{op}f {args[0]}, {args[1]} : f32')


def vector_body(b, program, types, live, idx, mask=None):
    """Emit one FP32x4 elementwise tile at an index supplied by the schedule."""
    regs = {}
    vector = 'vector<4xf32>'
    for i in sorted(live):
        v = program.values[i]
        if v.op == 'input':
            arg, = v.args
            if mask is not None:
                zero = b.value(f'arith.constant dense<0.0> : {vector}')
                reg = b.value(f'vector.maskedload %p{arg}[{idx}], {mask}, {zero} : '
                              f'{types[arg]}, vector<4xi1>, {vector} into {vector}')
            else:
                reg = b.value(f'vector.load %p{arg}[{idx}] {{alignment = 16 : i64}} : {types[arg]}, {vector}')
        elif v.op == 'const':
            reg = b.value(f'arith.constant dense<{v.args[0]:.12e}> : {vector}')
        else:
            left, right = (regs[j] for j in v.args)
            reg = b.value(f'arith.{v.op}f {left}, {right} : {vector}')
        regs[i] = reg
    out = f'%p{len(types)-1}[{idx}]'
    if mask is None:
        b.lines.append(f'vector.store {regs[program.result]}, {out} '
                       f'{{alignment = 16 : i64}} : {types[-1]}, {vector}')
    else:
        b.lines.append(f'vector.maskedstore {out}, {mask}, {regs[program.result]} : '
                       f'{types[-1]}, vector<4xi1>, {vector}')


def lower_vectors(program, types, live):
    b = Builder()
    count = prod(program.values[program.result].shape)
    block = b.value('gpu.block_id x')
    lane = b.value('gpu.thread_id x')
    base = b.value(f'arith.muli {block}, {b.index(128)} : index')
    thread = b.value(f'arith.addi {base}, {lane} : index')
    idx = b.value(f'arith.muli {thread}, {b.index(4)} : index')
    valid = b.value(f'arith.cmpi ult, {idx}, {b.index(count)} : index')
    b.lines.append(f'scf.if {valid} {{')
    vector_body(b, program, types, live, idx)
    b.lines.append('}')
    return b.gpu_module(program.name, types, 128), ((count+511)//512, 1, 1), 128, 16


def lower(program, vectorize=False):
    inputs = [v for v in program.values if v.op == 'input']
    live = program.used_values()
    used = [program.values[i] for i in sorted(live)]
    sources = [v for v in used if v.op == 'input']
    if any(v.dtype != 'f32' or v.op == 'dot' for v in used):
        raise ValueError('FP16 inputs require a terminal dot operation')
    result = program.values[program.result]
    if not result.shape:
        raise ValueError('a kernel must return a tile')
    types = [memref(v.shape, v.dtype) for v in inputs] + [memref(result.shape, result.dtype)]
    if (vectorize and prod(result.shape) % 4 == 0
            and all(v.shape == result.shape for v in sources)
            and all(v.op in ('input', 'const', 'add', 'sub', 'mul', 'div') for v in used)):
        return lower_vectors(program, types, live)
    b = Builder()
    row = b.value('gpu.block_id x')
    lane = b.value('gpu.thread_id x')
    rowwise = any(v.op in ('sum_row', 'max_row') for v in used)
    rowwise |= any(v.shape != result.shape for v in sources)
    threads = 32 if rowwise else 128
    width = max(v.shape[-1] for v in sources) if rowwise else prod(result.shape)
    rows = max((v.shape[0] if len(v.shape) == 2 else 1) for v in sources)
    blocks = rows if rowwise else (width + threads-1)//threads
    items = (width + threads-1)//threads if rowwise else 1
    if items > 256:
        raise ValueError('row kernel supports up to 8192 columns')
    base = b.value(f'arith.muli {row}, {b.index(width if rowwise else threads)} : index')
    cols, indices, masks = [], [], []
    zero = b.value('arith.constant 0.0 : f32')
    for slot in range(items):
        col = b.value(f'arith.addi {lane}, {b.index(slot*threads)} : index')
        idx = b.value(f'arith.addi {base}, {col} : index')
        cols.append(col)
        indices.append(idx)
        actual = col if rowwise else idx
        masks.append(b.value(f'arith.cmpi ult, {actual}, {b.index(width)} : index'))

    regs = []
    for value_id, v in enumerate(program.values):
        if value_id not in live:
            regs.append([])
            continue
        if v.op == 'input':
            i, = v.args
            values = []
            for col, idx, mask in zip(cols, indices, masks):
                if rowwise:
                    if v.shape[-1] == 1:
                        idx = row if len(v.shape) == 2 and v.shape[0] > 1 else b.index(0)
                    else:
                        if v.shape[-1] != width:
                            mask = b.value(f'arith.cmpi ult, {col}, {b.index(v.shape[-1])} : index')
                            start = b.value(f'arith.muli {row}, {b.index(v.shape[-1])} : index')
                            idx = b.value(f'arith.addi {start}, {col} : index')
                        if len(v.shape) == 1 or v.shape[0] == 1:
                            idx = col
                value = b.value(f'scf.if {mask} -> (f32) {{')
                load = b.value(f'memref.load %p{i}[{idx}] : {types[i]}')
                b.lines += [f'scf.yield {load} : f32', '} else {', f'scf.yield {zero} : f32', '}']
                values.append(value)
        elif v.op == 'const':
            values = [b.value(f'arith.constant {v.args[0]:.12e} : f32')] * items
        elif v.op in ('sum_row', 'max_row'):
            neutral = zero if v.op == 'sum_row' else b.value('arith.constant 0xFF800000 : f32')
            combine = 'addf' if v.op == 'sum_row' else 'maximumf'
            acc = neutral
            for slot, source in enumerate(regs[v.args[0]]):
                # A second reduction over an already reduced row has width one.
                bound = program.values[v.args[0]].shape[-1]
                valid = b.value(f'arith.cmpi ult, {cols[slot]}, {b.index(bound)} : index')
                masked = b.value(f'arith.select {valid}, {source}, {neutral} : f32')
                acc = b.value(f'arith.{combine} {acc}, {masked} : f32')
            operation = 'add' if v.op == 'sum_row' else 'maximumf'
            values = [b.value(f'gpu.all_reduce {operation} {acc} uniform {{}} : (f32) -> (f32)')] * items
        else:
            values = [arithmetic(b, v.op, operands) for operands in zip(*(regs[i] for i in v.args))]
        regs.append(values)

    for slot, reg in enumerate(regs[program.result]):
        idx, valid = indices[slot], masks[slot]
        if rowwise and result.shape[-1] == 1:
            if slot:
                break
            idx = row
            valid = b.value(f'arith.cmpi eq, {lane}, {b.index(0)} : index')
        elif rowwise and result.shape[-1] != width:
            stride = b.index(result.shape[-1])
            start = b.value(f'arith.muli {row}, {stride} : index')
            idx = b.value(f'arith.addi {start}, {cols[slot]} : index')
            valid = b.value(f'arith.cmpi ult, {cols[slot]}, {stride} : index')
        b.lines += [f'scf.if {valid} {{', f'memref.store {reg}, %p{len(inputs)}[{idx}] : {types[-1]}', '}']
    return b.gpu_module(program.name, types, threads), (blocks, 1, 1), threads, 1
