"""Two schedules for a typed dot primitive, selected before target lowering."""
from .mapping import Builder


def lower_dot(program, tensor_cores):
    values = program.values
    dot = values[program.result]
    a, b = dot.args
    m, k = values[a].shape
    _, n = values[b].shape
    inputs = [v for v in values if v.op == 'input']
    types = ['memref<' + 'x'.join((*map(str, v.shape), v.dtype)) + '>' for v in inputs]
    types.append(f'memref<{m}x{n}xf32>')
    if tensor_cores and all(dim % 16 == 0 for dim in (m,k,n)):
        return wmma(program.name, a, b, types, m, k, n)
    return simt(program.name, a, b, types, m, k, n)


def wmma(name, a, b, types, m, k, n):
    ir = Builder()
    step = ir.index(16)
    i = ir.value(f'arith.muli {ir.value("gpu.block_id y")}, {step} : index')
    j = ir.value(f'arith.muli {ir.value("gpu.block_id x")}, {step} : index')
    at, bt = (f'!gpu.mma_matrix<16x16xf16, "{role}Op">' for role in ('A','B'))
    ct = '!gpu.mma_matrix<16x16xf32, "COp">'
    zero = ir.value('arith.constant 0.0 : f32')
    init = ir.value(f'gpu.subgroup_mma_constant_matrix {zero} : {ct}')
    acc = ir.value(f'scf.for %k = {ir.index(0)} to {ir.index(k)} step {step} '
                   f'iter_args(%acc = {init}) -> ({ct}) {{')
    left = ir.value(f'gpu.subgroup_mma_load_matrix %p{a}[{i}, %k] '
                    f'{{leadDimension = {k} : index}} : {types[a]} -> {at}')
    right = ir.value(f'gpu.subgroup_mma_load_matrix %p{b}[%k, {j}] '
                     f'{{leadDimension = {n} : index}} : {types[b]} -> {bt}')
    update = ir.value(f'gpu.subgroup_mma_compute {left}, {right}, %acc : {at}, {bt} -> {ct}')
    ir.lines += [f'scf.yield {update} : {ct}', '}',
                 f'gpu.subgroup_mma_store_matrix {acc}, %p{len(types)-1}[{i}, {j}] '
                 f'{{leadDimension = {n} : index}} : {ct}, {types[-1]}']
    return ir.gpu_module(name, types, 32), (n//16,m//16,1), 32, 32


def simt(name, a, b, types, m, k, n):
    ir = Builder()
    block = ir.value('gpu.block_id x')
    lane = ir.value('gpu.thread_id x')
    base = ir.value(f'arith.muli {block}, {ir.index(128)} : index')
    flat = ir.value(f'arith.addi {base}, {lane} : index')
    valid = ir.value(f'arith.cmpi ult, {flat}, {ir.index(m*n)} : index')
    ir.lines.append(f'scf.if {valid} {{')
    i = ir.value(f'arith.divui {flat}, {ir.index(n)} : index')
    j = ir.value(f'arith.remui {flat}, {ir.index(n)} : index')
    zero = ir.value('arith.constant 0.0 : f32')
    result = ir.value(f'scf.for %k = {ir.index(0)} to {ir.index(k)} step {ir.index(1)} '
                      f'iter_args(%acc = {zero}) -> (f32) {{')
    left = ir.value(f'memref.load %p{a}[{i}, %k] : {types[a]}')
    right = ir.value(f'memref.load %p{b}[%k, {j}] : {types[b]}')
    left = ir.value(f'arith.extf {left} : f16 to f32')
    right = ir.value(f'arith.extf {right} : f16 to f32')
    product = ir.value(f'arith.mulf {left}, {right} : f32')
    add = ir.value(f'arith.addf {product}, %acc : f32')
    ir.lines += [f'scf.yield {add} : f32', '}',
                 f'memref.store {result}, %p{len(types)-1}[{i}, {j}] : {types[-1]}', '}']
    return ir.gpu_module(name, types, 128), ((m*n+127)//128,1,1), 128, 1
