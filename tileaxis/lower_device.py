"""Device-only lowering worker, run by the Python paired with the MLIR SDK."""
# Device extraction and lowering order adapted from MoonshotAI/minitriton (Apache-2.0).
# TileAxis uses static bare pointers and an isolated SDK process.
import sys
from pathlib import Path
from mlir import ir
from mlir.passmanager import PassManager

PIPELINE = ('builtin.module(gpu.module(canonicalize,cse,convert-scf-to-cf,convert-nvgpu-to-nvvm,'
            'convert-gpu-to-nvvm{use-bare-ptr-memref-call-conv=true},convert-nvvm-to-llvm,'
            'convert-vector-to-llvm,convert-ub-to-llvm,convert-math-to-llvm,'
            'convert-arith-to-llvm,reconcile-unrealized-casts))')


def main(source, output):
    with ir.Context() as ctx, ir.Location.unknown():
        mod = ir.Module.parse(Path(source).read_text())
        PassManager.parse(PIPELINE, ctx).run(mod.operation)
        device = ir.Module.create()
        for op in list(mod.body.operations[0].regions[0].blocks[0].operations):
            device.body.append(op)
        device.operation.verify()
        Path(output).write_text(str(device))


if __name__ == '__main__':
    main(*sys.argv[1:])
