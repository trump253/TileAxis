"""End-to-end checks using the normal front end, driver and current stream."""
import torch
from examples.kernels import vector_add, rmsnorm, softmax, gemm


def main():
    torch.manual_seed(0)
    for n in (1, 1024, 1031):
        a, b = torch.randn(2, n, device='cuda')
        executable = vector_add.compile(a, b)
        torch.testing.assert_close(executable(a, b), a+b, rtol=0, atol=0)
        print(f'vector_add n={n}: exact | {executable.directory}')

    for cols in (1, 127, 1024):
        x = torch.randn(43, cols, device='cuda') * 3 - 7
        w = torch.randn(cols, device='cuda')
        for op, args in ((rmsnorm, (x,w)), (softmax, (x,))):
            expected = op.function(*args)
            actual = op(*args)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            print(op.__name__, cols, (actual-expected).abs().max().item())

    for m, k, n in ((35,33,17), (64,96,128), (128,128,128)):
        a = torch.randn(m,k,device='cuda',dtype=torch.float16)
        b = torch.randn(k,n,device='cuda',dtype=torch.float16)
        reference = a.float() @ b.float()
        for optimize in (False, True):
            executable = gemm.compile(a,b,optimize=optimize)
            actual = executable(a,b)
            torch.testing.assert_close(actual,reference,rtol=.001,atol=.001)
            print('dot', (m,k,n), optimize, (actual-reference).abs().max().item(), executable.directory)


if __name__ == '__main__':
    main()
