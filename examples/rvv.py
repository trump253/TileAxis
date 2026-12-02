"""Cross-compile the vector-add DSL example and check its ELF under QEMU RVV."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess

from examples.kernels import vector_add
from tileaxis.compiler import DEFAULT_SDK, run
from tileaxis.frontend import trace
from tileaxis.mapping import Builder, memref, vector_body


def cpu_module(n):
    spec = ((n,), 'f32')
    program = trace(vector_add.function, (spec, spec))
    types = [memref(*spec)] * 3
    b = Builder()
    zero, end, step = b.index(0), b.index(n - n % 4), b.index(4)
    b.lines.append(f'scf.for %i = {zero} to {end} step {step} {{')
    vector_body(b, program, types, program.used_values(), '%i')
    b.lines.append('}')
    if n % 4:
        mask = b.value(f'vector.create_mask {b.index(n % 4)} : vector<4xi1>')
        vector_body(b, program, types, program.used_values(), end, mask)
    args = ', '.join(f'%p{i}: {t}' for i, t in enumerate(types))
    body = '\n'.join('    ' + line for line in b.lines)
    return program.dump(), f'func.func @vector_add({args}) {{\n{body}\n    return\n}}\n'


def check_program(n):
    # Compare the output bitwise, including the trailing canary.
    return f"""
.text
.globl _start
_start:
    la a0, x
    la a1, y
    la a2, out
    call vector_add
    la t0, out
    la t1, expected
    li t2, {n + 1}
loop:
    lw t3, 0(t0)
    lw t4, 0(t1)
    bne t3, t4, fail
    addi t0, t0, 4
    addi t1, t1, 4
    addi t2, t2, -1
    bnez t2, loop
    li a0, 0
    j exit
fail:
    li a0, 1
exit:
    li a7, 93
    ecall
.data
.balign 16
x: .incbin "x.bin"
.balign 16
y: .incbin "y.bin"
.balign 16
out: .zero {n * 4}
.word 0xa15ecafe
expected: .incbin "expected.bin"
.word 0xa15ecafe
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=1031)
    parser.add_argument('--out', type=Path, default=Path('artifacts/rvv'))
    args = parser.parse_args()
    n = args.size
    if n < 1:
        parser.error('size must be positive')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = Path(os.environ.get('TILEAXIS_SDK', DEFAULT_SDK)) / 'bin'
    qemu = os.environ.get('QEMU_RISCV64') or shutil.which('qemu-riscv64-static') or shutil.which('qemu-riscv64')
    if not qemu:
        parser.error('set QEMU_RISCV64 to a RISC-V Linux user-mode emulator')
    tile_ir, mlir = cpu_module(n)
    (out/'tile.ir').write_text(tile_ir)
    (out/'vector.mlir').write_text(mlir)
    pipeline = ('builtin.module(convert-scf-to-cf,convert-vector-to-llvm,expand-strided-metadata,'
                'finalize-memref-to-llvm,convert-arith-to-llvm,convert-cf-to-llvm,'
                'convert-func-to-llvm{use-bare-ptr-memref-call-conv=true},reconcile-unrealized-casts)')
    run([tools/'mlir-opt', f'--pass-pipeline={pipeline}', out/'vector.mlir', '-o', out/'llvm.mlir'])
    run([tools/'mlir-translate', '--mlir-to-llvmir', out/'llvm.mlir', '-o', out/'kernel.ll'])
    triple = 'riscv64-unknown-linux-gnu'
    target = [f'-mtriple={triple}', '-mattr=+m,+a,+f,+d,+v']
    run([tools/'llc', *target, '-O3', out/'kernel.ll', '-o', out/'kernel.s'])
    asm = (out/'kernel.s').read_text()
    if n >= 4 and any(op not in asm for op in ('vle32.v', 'vfadd.vv', 'vse32.v')):
        raise RuntimeError('expected RVV load, add and store in generated assembly')
    run([tools/'llc', *target, '-O3', '-filetype=obj', out/'kernel.ll', '-o', out/'kernel.o'])
    x = [(i % 71 - 35) / 4 for i in range(n)]
    y = [((i * 23) % 53 - 26) / 8 for i in range(n)]
    for name, data in [('x', x), ('y', y), ('expected', [a+b for a, b in zip(x, y)])]:
        (out/f'{name}.bin').write_bytes(struct.pack(f'<{n}f', *data))
    (out/'check.s').write_text(check_program(n))
    subprocess.run([tools/'llvm-mc', f'-triple={triple}', '-mattr=+m,+a,+f,+d,+v', '-target-abi=lp64d', '-filetype=obj', 'check.s', '-o', 'check.o'],
                   cwd=out, check=True)
    run([tools/'ld.lld', '-m', 'elf64lriscv', out/'check.o', out/'kernel.o', '-o', out/'verify.elf'])
    for vlen in (128, 256):
        run([qemu, '-cpu', f'rv64,v=true,vlen={vlen},vext_spec=v1.0', out/'verify.elf'])
        print(f'RVV VLEN={vlen}: {n} FP32 values and output canary exact | {out}')


if __name__ == '__main__':
    main()
