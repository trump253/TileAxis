"""Compare device execution in identical CUDA graph replays."""
import argparse
import json
import statistics
import time
import torch
from examples.kernels import rmsnorm, softmax, vector_add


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
    args = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(args.rows, args.cols, device='cuda')
    w = torch.randn(args.cols, device='cuda')
    for op, inputs in ((vector_add, (x,x)), (rmsnorm,(x,w)), (softmax,(x,))):
        for name in ('baseline', 'optimized', 'torch'):
            start = time.perf_counter()
            fn = op.function if name == 'torch' else op.compile(*inputs, optimize=name=='optimized')
            y = fn(*inputs)
            torch.cuda.synchronize()
            first = time.perf_counter() - start
            ref = op.function(*inputs)
            torch.testing.assert_close(y, ref, atol=2e-6, rtol=2e-5)
            timings = samples(fn, inputs)
            print(json.dumps(dict(op=op.__name__, mode=name, shape=list(x.shape),
                                  first_ms=first*1000, us=statistics.median(timings),
                                  samples_us=timings, max_abs=(y-ref).abs().max().item(),
                                  artifacts=str(getattr(fn,'directory','')))), flush=True)


if __name__ == '__main__':
    main()
