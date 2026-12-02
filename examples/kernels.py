from tileaxis import kernel
from tileaxis.language import dot, exp, max_row, rsqrt, sum_row, width


@kernel
def vector_add(x, y):
    return x + y


@kernel
def rmsnorm(x, weight):
    scale = rsqrt(sum_row(x * x) / width(x) + 1e-6)
    return x * scale * weight


@kernel
def softmax(x):
    numerator = exp(x - max_row(x))
    return numerator / sum_row(numerator)


@kernel
def gemm(a, b):
    return dot(a, b)
