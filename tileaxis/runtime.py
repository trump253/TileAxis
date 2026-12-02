"""CUDA driver launcher for statically shaped bare-pointer kernels."""
import ctypes
from cuda.bindings import driver
import torch


def checked(result):
    err, *values = result
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'CUDA Driver returned {err}')
    return values[0] if values else None


class Executable:
    def __init__(self, directory, name, device, grid, threads, specs, result, alignment):
        self.directory = directory
        self.device = device
        self.grid = grid
        self.threads = threads
        self.alignment = alignment
        self.specs = specs
        self.shape = result.shape
        self.dtype = {'f32': torch.float32, 'f16': torch.float16}[result.dtype]
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            self.module = checked(driver.cuModuleLoadData((directory / 'kernel.cubin').read_bytes()))
            self.function = checked(driver.cuModuleGetFunction(self.module, name.encode()))

    def __call__(self, *inputs):
        if tensor_specs(inputs) != self.specs or inputs[0].device != self.device:
            raise ValueError('arguments differ from compiled signature')
        if any(x.data_ptr() % self.alignment for x in inputs):
            raise ValueError('input pointer alignment differs from compiled schedule')
        with torch.cuda.device(self.device):
            out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
            stream = torch.cuda.current_stream(self.device)
            tensors = (*inputs, out)
            pointers = [ctypes.c_void_p(x.data_ptr()) for x in tensors]
            args = (ctypes.c_void_p * len(pointers))(*(ctypes.addressof(p) for p in pointers))
            checked(driver.cuLaunchKernel(self.function, *self.grid, self.threads, 1, 1, 0,
                                          driver.CUstream(stream.cuda_stream), ctypes.addressof(args), 0))
            for x in inputs:
                x.record_stream(stream)
            return out

    def __del__(self):
        if getattr(self, 'module', None) is not None:
            with torch.cuda.device(self.device):
                driver.cuModuleUnload(self.module)


def tensor_specs(inputs):
    if not inputs:
        raise ValueError('expected at least one input')
    specs = []
    for x in inputs:
        if not (x.is_cuda and x.device == inputs[0].device and x.is_contiguous()
                and x.dtype in (torch.float16, torch.float32, torch.int32) and x.ndim in (1, 2) and x.numel()):
            raise ValueError('expected nonempty contiguous FP16/FP32/INT32 CUDA vectors or matrices on one device')
        specs.append((tuple(x.shape), {torch.float16:'f16', torch.float32:'f32', torch.int32:'i32'}[x.dtype]))
    return tuple(specs)
