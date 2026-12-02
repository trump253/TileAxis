"""Compare device execution in identical CUDA graph replays."""
import argparse
import json
from functools import partial
import triton
from bench.triton_baseline import launch
import statistics
import time
import torch
from examples.kernels import rmsnorm, softmax, vector_add, gemm


def samples(fn, args):
    for _ in range(8):
        fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):
            fn(*args)
    for _ in range(8):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    durations = []
    for _ in range(9):
        start.record()
        for _ in range(8):
            graph.replay()
        end.record()
        end.synchronize()
        durations.append(start.elapsed_time(end) * 1000 / 256)
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--cols', type=int, default=128)
    parser.add_argument('--matrix', type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(args.rows, args.cols, device='cuda')
    w = torch.randn(args.cols, device='cuda')
    a,b = torch.randn(2,args.matrix,args.matrix,device='cuda',dtype=torch.float16)
    y = torch.randn_like(x)
    workloads = ((vector_add,(x,y),torch.add), (rmsnorm,(x,w),lambda v,weight:
                 torch.nn.functional.rms_norm(v,(v.shape[-1],),weight,1e-6)),
                 (softmax,(x,),lambda v: torch.softmax(v,-1)), (gemm,(a,b),gemm.function))
    for op, inputs, native in workloads:
        expected = native(*inputs)
        for name in ('baseline', 'optimized', 'triton', 'torch'):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name == 'torch':
                fn = native
            elif name == 'triton':
                fn = partial(launch, op.__name__)
            else:
                fn = op.compile(*inputs, optimize=name=='optimized')
            y = fn(*inputs)
            torch.cuda.synchronize()
            first = time.perf_counter() - start
            ref = expected
            atol, rtol = (.001, .001) if op is gemm else (2e-6,2e-5)
            torch.testing.assert_close(y, ref, atol=atol, rtol=rtol)
            timings = samples(fn, inputs)
            print(json.dumps(dict(op=op.__name__, mode=name, shape=[list(v.shape) for v in inputs],
                                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
                                  first_ms=first*1000, us=statistics.median(timings),
                                  samples_us=timings, max_abs=(y-ref).abs().max().item(),
                                  artifacts=str(getattr(fn,'directory','')))), flush=True)


if __name__ == '__main__':
    main()
