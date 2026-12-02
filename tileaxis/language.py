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
