"""Compile a tile program and publish its reproducible artifacts atomically."""
from functools import lru_cache, update_wrapper
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import torch
from .frontend import trace
from .mapping import lower
from .runtime import Executable, tensor_specs

ROOT = Path(__file__).resolve().parent
DEFAULT_SDK = Path.home() / '.cache/tileaxis-tools/mlir22'


def run(command):
    process = subprocess.run([str(arg) for arg in command], capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f'{command[0]} failed:\n{process.stderr}')


@lru_cache
def tools_key(sdk, ptxas):
    return (subprocess.check_output([sdk/'bin/llc', '--version']).splitlines()[0:2],
            subprocess.check_output([ptxas, '--version']).splitlines()[-2:])


def build(program, device, specs, optimize, aligned):
    sdk = Path(os.environ.get('TILEAXIS_SDK', DEFAULT_SDK))
    ptxas = shutil.which('ptxas')
    if not ptxas or not (sdk/'bin/mlir-translate').is_file():
        raise RuntimeError('set TILEAXIS_SDK to the MLIR/LLVM prefix and put ptxas on PATH')
    major, minor = torch.cuda.get_device_capability(device)
    chip = f'sm_{major}{minor}'
    result = program.values[program.result]
    alignment = 1
    if result.op == 'dot':
        from .dot import lower_dot
        text, grid, threads, alignment = lower_dot(program, optimize and aligned)
    else:
        text, grid, threads = lower(program)
    worker = ROOT / 'lower_device.py'
    plugin = ROOT.parent/'build/libTileAxisPass.so'
    if optimize and not plugin.is_file():
        raise RuntimeError('build the C++ Pass with CMake or pass optimize=False')
    pass_hash = sha256(plugin.read_bytes()).hexdigest() if optimize else None
    inputs = (program.dump(), text, chip, pass_hash, worker.read_text(), tools_key(sdk, ptxas))
    key = sha256(repr(inputs).encode()).hexdigest()
    cache = Path(os.environ.get('TILEAXIS_CACHE', Path.home()/'.cache/tileaxis'))
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / key
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            stage = Path(temp)/'build'
            stage.mkdir()
            (stage/'tile.ir').write_text(program.dump())
            (stage/'gpu.mlir').write_text(text)
            source = stage/'gpu.mlir'
            if optimize:
                run([sdk/'bin/mlir-opt', f'--load-pass-plugin={plugin}',
                     '--pass-pipeline=builtin.module(tileaxis-warp-reduce)', source,
                     '-o', stage/'optimized.mlir'])
                source = stage/'optimized.mlir'
            run([sdk/'bin/python', worker, source, stage/'device.mlir'])
            run([sdk/'bin/mlir-translate', '--mlir-to-llvmir', stage/'device.mlir', '-o', stage/'kernel.ll'])
            run([sdk/'bin/llc', '-O3', '-mtriple=nvptx64-nvidia-cuda', f'-mcpu={chip}',
                 stage/'kernel.ll', '-o', stage/'kernel.ptx'])
            run([ptxas, f'-arch={chip}', stage/'kernel.ptx', '-o', stage/'kernel.cubin'])
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    return Executable(dest, program.name, device, grid, threads, specs, result, alignment)


class kernel:
    def __init__(self, function):
        self.function = function
        update_wrapper(self, function)

    @lru_cache(maxsize=64)
    def _compile(self, specs, device, optimize, aligned):
        return build(trace(self.function, specs), device, specs, optimize, aligned)

    def compile(self, *inputs, optimize=True):
        specs = tensor_specs(inputs)
        return self._compile(specs, inputs[0].device, optimize, all(x.data_ptr() % 32 == 0 for x in inputs))

    def __call__(self, *inputs):
        return self.compile(*inputs)(*inputs)
