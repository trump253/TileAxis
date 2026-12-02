"""End-to-end checks using the normal front end, driver and current stream."""
import torch
from examples.kernels import vector_add


def main():
    torch.manual_seed(0)
    for n in (1, 1024, 1031):
        a, b = torch.randn(2, n, device='cuda')
        executable = vector_add.compile(a, b)
        torch.testing.assert_close(executable(a, b), a+b, rtol=0, atol=0)
        print(f'vector_add n={n}: exact | {executable.directory}')


if __name__ == '__main__':
    main()
