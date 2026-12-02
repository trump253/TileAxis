"""Last-axis primitives. These eager definitions also specify the DSL semantics."""
import torch


def sum_row(x):
    return x.sum(-1, keepdim=True)


def max_row(x):
    return x.amax(-1, keepdim=True)


def width(x):
    return x.shape[-1]


exp = torch.exp
rsqrt = torch.rsqrt


def dot(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


def unpack_w4(packed, scales):
    """Lazy K-grouped FP16 matrix in NibbleLinear's interleaved INT4 layout."""
    n = packed.shape[1]
    lanes = [(packed >> s) & 15 for s in (0,16,4,20,8,24,12,28)]
    groups = torch.stack(lanes,1).view(scales.shape[0],-1,n).half() - 8
    return (groups * scales[:,None,:]).view(-1,n)
